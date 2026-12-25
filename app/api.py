"""The HTTP API: uv run uvicorn app.api:create_app --factory

It checks who asks and what they may do, and puts questions into the queue. It runs no model and no
tools: app.worker does.
"""

import json
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

import redis.asyncio
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from redis import Redis
from rq import Worker

from app.accounts import AccountError, Accounts, Busy, User
from app.config import Settings, get_settings
from app.folders import result_store, safe_name, upload_folder
from app.jobs import (
    FINAL,
    KEEP_S,
    JobChannel,
    connect,
    events_key,
    is_active,
    open_queue,
    settle,
)
from app.report import build_pdf, build_zip, to_csv
from tools.envelope import ToolError
from tools.file_reader import MAX_FILE_BYTES
from tools.registry import FILES
from tools.validation import preview_rows

MAX_ROWS_SHOWN = 200
WAIT_MS = 5_000
LOGINS_PER_MINUTE = 5
EVENT_ID = re.compile(r"\d{1,20}-\d{1,20}")


class Login(BaseModel):
    username: str = Field(max_length=100)
    password: str = Field(max_length=200)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4_000)
    session_id: str | None = None


class Decision(BaseModel):
    review_id: str
    approved: bool


class Feedback(BaseModel):
    rating: Literal[-1, 1]
    comment: str | None = Field(None, max_length=2_000)


def _limit(redis: Redis, name: str, most: int, period_s: int) -> None:
    """Count this request. Refuses it once there were too many within the period."""
    key = f"limit:{name}"
    with redis.pipeline() as pipe:
        # The key and its end are set together, so a crash cannot leave a counter for ever.
        pipe.set(key, 0, ex=period_s, nx=True).incr(key).ttl(key)
        _, count, wait_s = pipe.execute()
    if count > most:
        raise HTTPException(
            429,
            f"Too many requests. Try again in {max(wait_s, 1)} seconds.",
            headers={"Retry-After": str(max(wait_s, 1))},
        )


_bearer = HTTPBearer(auto_error=False)


def _user(
    request: Request, login: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]
) -> User:
    state = request.app.state
    user = state.accounts.authenticate(login.credentials) if login else None
    if user is None:
        raise HTTPException(401, "Please log in.", headers={"WWW-Authenticate": "Bearer"})
    _limit(state.redis, f"requests:{user.user_id}", state.settings.requests_per_minute, 60)
    return user


CurrentUser = Annotated[User, Depends(_user)]


def _own_turn(request: Request, job_id: str, user: CurrentUser) -> dict[str, Any]:
    state = request.app.state
    turn = state.accounts.turn(job_id, user)
    if turn is None:
        raise HTTPException(404, "There is no such question.")
    return settle(state.accounts, state.redis, turn)


def _own_session(request: Request, session_id: str, user: CurrentUser) -> str:
    # The same answer whether it does not exist or belongs to someone else.
    if not request.app.state.accounts.owns(user, session_id):
        raise HTTPException(404, "There is no such conversation.")
    return session_id


OwnTurn = Annotated[dict[str, Any], Depends(_own_turn)]
OwnSession = Annotated[str, Depends(_own_session)]


def _view(turn: dict[str, Any]) -> dict[str, Any]:
    hidden = ("user_id", "comment", "started_at")
    return {key: value for key, value in turn.items() if key not in hidden}


def _attachment(content: bytes, media_type: str, name: str) -> Response:
    headers = {"Content-Disposition": f'attachment; filename="{name}"'}
    return Response(content, media_type=media_type, headers=headers)


def create_app(settings: Settings | None = None, accounts: Accounts | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = settings
        app.state.accounts = accounts or Accounts(settings)
        app.state.redis = connect(settings)
        app.state.queue = open_queue(app.state.redis)
        # Each open event stream waits on a connection of its own.
        app.state.events = redis.asyncio.Redis.from_url(settings.redis_url, socket_timeout=None)
        yield
        await app.state.events.aclose()
        app.state.redis.close()
        if accounts is None:
            app.state.accounts.close()

    app = FastAPI(title="Data Analysis Agent", lifespan=lifespan)

    @app.exception_handler(AccountError)
    async def refuse(request: Request, error: AccountError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, 409 if isinstance(error, Busy) else 400)

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        """Without a worker, questions wait in the queue."""
        return {"status": "ok", "workers": Worker.count(connection=request.app.state.redis)}

    # Logging in

    @app.post("/auth/login")
    def log_in(request: Request, login: Login) -> dict[str, str]:
        state = request.app.state
        # By name, against guessing one password. By address, against trying many names. The web
        # page logs all its users in from one address, so that limit is higher.
        client = request.client.host if request.client else "unknown"
        _limit(state.redis, f"login:name:{login.username.strip().lower()}", LOGINS_PER_MINUTE, 60)
        _limit(state.redis, f"login:from:{client}", LOGINS_PER_MINUTE * 6, 60)
        token = state.accounts.log_in(login.username, login.password)
        if token is None:
            raise HTTPException(401, "The username or password is wrong.")
        return {"token": token}

    @app.post("/auth/logout", status_code=204)
    def log_out(
        request: Request,
        user: CurrentUser,
        login: Annotated[HTTPAuthorizationCredentials, Depends(_bearer)],
    ) -> None:
        request.app.state.accounts.log_out(login.credentials)

    @app.get("/me")
    def me(user: CurrentUser) -> dict[str, Any]:
        return {
            "username": user.username,
            "sources": sorted(user.sources),
            "approve_personal": user.approve_personal,
        }

    # Conversations

    @app.post("/sessions", status_code=201)
    def create_session(request: Request, user: CurrentUser) -> dict[str, str]:
        return {"session_id": request.app.state.accounts.create_conversation(user)}

    @app.get("/sessions")
    def list_sessions(request: Request, user: CurrentUser) -> list[dict[str, Any]]:
        return request.app.state.accounts.conversations(user)

    @app.get("/sessions/{session_id}/messages")
    def history(request: Request, session_id: OwnSession) -> list[dict[str, Any]]:
        state = request.app.state
        turns = state.accounts.turns(session_id)
        return [_view(settle(state.accounts, state.redis, turn)) for turn in turns]

    @app.delete("/sessions/{session_id}", status_code=204)
    def delete_session(request: Request, session_id: OwnSession, user: CurrentUser) -> None:
        request.app.state.accounts.delete_conversation(user, session_id)
        # The agent's own copy of the messages.
        request.app.state.queue.enqueue("app.worker.forget", session_id, result_ttl=0)

    @app.get("/sessions/{session_id}/report")
    def report(
        request: Request,
        session_id: OwnSession,
        user: CurrentUser,
        format: Literal["pdf", "zip"] = "pdf",
    ) -> Response:
        """The finished questions, with tables, charts, and code."""
        turns = request.app.state.accounts.turns(session_id)
        turns = [turn for turn in turns if turn["status"] == "finished"]
        if not turns:
            raise HTTPException(409, "There is no finished answer to report yet.")
        store = result_store(settings, user)
        if format == "zip":
            return _attachment(build_zip(turns, store), "application/zip", "report.zip")
        return _attachment(build_pdf(turns, store), "application/pdf", "report.pdf")

    # Files

    @app.get("/files")
    def list_files(user: CurrentUser) -> list[dict[str, Any]]:
        files = [path for path in upload_folder(settings, user).iterdir() if path.suffix != ".part"]
        return [{"name": path.name, "bytes": path.stat().st_size} for path in sorted(files)]

    @app.put("/files/{name}", status_code=201)
    async def upload_file(request: Request, name: str, user: CurrentUser) -> dict[str, Any]:
        """The body is the file itself. A file with the same name is replaced."""
        if FILES not in user.sources:
            raise HTTPException(403, "You are not allowed to upload files.")
        name = safe_name(name)
        folder = upload_folder(settings, user)
        others = [path for path in folder.iterdir() if path.name != name]
        if len(others) >= settings.upload_max_files:
            raise HTTPException(409, f"You can keep {settings.upload_max_files} files.")
        # Under another name until it is complete, so that half a file is never read.
        part = folder / f"{name}.part"
        size = 0
        try:
            with part.open("wb") as target:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_FILE_BYTES:
                        raise HTTPException(
                            413, f"The file is larger than {MAX_FILE_BYTES // 1_000_000} MB."
                        )
                    await run_in_threadpool(target.write, chunk)
            if not size:
                raise HTTPException(400, "The file is empty.")
            part.replace(folder / name)
        finally:
            part.unlink(missing_ok=True)
        return {"name": name, "bytes": size}

    @app.delete("/files/{name}", status_code=204)
    def delete_file(name: str, user: CurrentUser) -> None:
        (upload_folder(settings, user) / safe_name(name)).unlink(missing_ok=True)

    # Questions

    @app.post("/analyze", status_code=202)
    def analyze(request: Request, body: Question, user: CurrentUser) -> dict[str, str]:
        """Start working on a question. Watch it at /analyze/{job_id}/events."""
        state = request.app.state
        if body.session_id is not None:
            session_id = _own_session(request, body.session_id, user)
            for turn in state.accounts.turns(session_id)[-1:]:
                settle(state.accounts, state.redis, turn)
        _limit(state.redis, f"questions:{user.user_id}", settings.questions_per_hour, 3600)
        if body.session_id is None:
            session_id = state.accounts.create_conversation(user)
        job_id = state.accounts.add_turn(session_id, body.question)
        try:
            state.queue.enqueue(
                "app.worker.run_job",
                job_id,
                job_id=job_id,
                # The worker ends a question itself. This only stops one that hangs.
                job_timeout=settings.turn_timeout_s + settings.review_timeout_s + 60,
                result_ttl=0,
                failure_ttl=KEEP_S,
            )
        except Exception:
            state.accounts.finish(job_id, "failed", error="The question could not be queued.")
            raise
        return {"job_id": job_id, "session_id": session_id}

    @app.get("/analyze/{job_id}/status")
    def status(turn: OwnTurn) -> dict[str, Any]:
        return {key: turn[key] for key in ("job_id", "session_id", "status", "error")}

    @app.get("/analyze/{job_id}/result")
    def result(turn: OwnTurn) -> dict[str, Any]:
        if is_active(turn):
            raise HTTPException(409, "The question is not finished yet.")
        return _view(turn)

    @app.get("/analyze/{job_id}/events")
    async def events(request: Request, turn: OwnTurn, user: CurrentUser) -> StreamingResponse:
        """Server-sent events. Last-Event-ID continues a stream that broke off."""
        last = request.headers.get("last-event-id", "0-0")
        if not EVENT_ID.fullmatch(last):
            raise HTTPException(400, "Last-Event-ID is not valid.")
        return StreamingResponse(
            _follow(request, turn, last),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    async def _follow(request: Request, turn: dict[str, Any], last: str) -> AsyncIterator[str]:
        state, job_id = request.app.state, turn["job_id"]
        while True:
            found = await state.events.xread({events_key(job_id): last}, count=50, block=WAIT_MS)
            for event_id, fields in found[0][1] if found else ():
                last = event_id.decode()
                data = fields[b"event"].decode()
                yield f"id: {last}\ndata: {data}\n\n"
                if json.loads(data)["type"] == FINAL:
                    return
            if found:
                continue
            row = await run_in_threadpool(state.accounts.turn, job_id)
            if row is None:
                return
            row = await run_in_threadpool(settle, state.accounts, state.redis, row)
            if not is_active(row):
                # Its events have expired, or it was settled just now.
                done = {key: row[key] for key in ("status", "answer", "error")}
                yield f"data: {json.dumps({'type': FINAL, **done})}\n\n"
                return
            yield ": waiting\n\n"  # Shows both sides that the connection is still there.

    @app.post("/analyze/{job_id}/review", status_code=204)
    def review(request: Request, turn: OwnTurn, body: Decision) -> None:
        channel = JobChannel(request.app.state.redis, turn["job_id"])
        if not channel.decide(body.review_id, body.approved):
            raise HTTPException(409, "This was already decided, or it has expired.")

    @app.post("/analyze/{job_id}/cancel", status_code=202)
    def cancel(request: Request, turn: OwnTurn) -> dict[str, str]:
        """Takes effect after the current step. A question that still waits ends at once."""
        state = request.app.state
        channel = JobChannel(state.redis, turn["job_id"])
        channel.cancel()
        if turn["status"] == "queued" and state.accounts.finish(turn["job_id"], "cancelled"):
            channel.publish(FINAL, status="cancelled", answer=None, error=None)
        return {"status": "cancelling"}

    @app.post("/analyze/{job_id}/feedback", status_code=204)
    def feedback(request: Request, turn: OwnTurn, body: Feedback) -> None:
        request.app.state.accounts.rate(turn["job_id"], body.rating, body.comment)

    # Results. Each user has a store of their own, so an ID of someone else is simply not found.

    def load(user: User, result_id: str) -> Any:
        try:
            return result_store(settings, user).get(result_id)
        except ToolError as error:
            raise HTTPException(404, "This table is no longer stored. Ask again.") from error

    @app.get("/results/{result_id}")
    def rows(result_id: str, user: CurrentUser) -> dict[str, Any]:
        frame = load(user, result_id)
        return {
            "columns": [str(name) for name in frame.columns],
            "row_count": len(frame),
            "rows": preview_rows(frame, MAX_ROWS_SHOWN),
        }

    @app.get("/results/{result_id}/csv")
    def csv(result_id: str, user: CurrentUser) -> Response:
        return _attachment(to_csv(load(user, result_id)), "text/csv", f"{result_id}.csv")

    @app.get("/images/{image_id}")
    def image(image_id: str, user: CurrentUser) -> Response:
        png = result_store(settings, user).get_image(image_id)
        if png is None:
            raise HTTPException(404, "This chart is no longer stored. Ask again.")
        return Response(png, media_type="image/png")

    return app
