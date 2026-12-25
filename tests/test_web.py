"""The web app over real HTTP, with Postgres and Redis. Only the model is scripted."""

import io
import json
import socket
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from uuid import uuid4

import httpx
import matplotlib.pyplot as plt
import pandas as pd
import pytest
import uvicorn
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from rq import SimpleWorker
from rq.serializers import JSONSerializer
from sqlalchemy import create_engine
from starlette.responses import Response
from starlette.testclient import TestClient
from streamlit.testing.v1 import AppTest
from streamlit.web.server.starlette.starlette_gzip_middleware import MediaAwareGZipMiddleware

import app.api
import app.worker
from agent.audit import MemoryAuditLog
from agent.checkpoints import open_sessions
from agent.session import Draft
from app.accounts import Accounts, hash_password, password_matches
from app.api import create_app
from app.config import Settings
from app.db import create_personal_engine, create_readonly_engine
from app.jobs import JobChannel, connect, open_queue
from app.report import build_pdf, build_zip, to_csv
from app.web import commands
from app.worker import Services, answer_question
from tests.fakes import (
    FakeRetriever,
    ScriptedModel,
    SmallModel,
    UnsafeLocalSandbox,
    calls,
    intent,
    sql,
)
from tools.store import ResultStore

PASSWORD = "correct horse battery"
SEGMENTS = "SELECT segment, count(*) AS customers FROM customers GROUP BY 1 ORDER BY 2 DESC"
DONE = AIMessage("Done.")


class Web:
    """A running API, with a worker that answers in threads."""

    def __init__(self, url: str, services: Services, accounts: Accounts) -> None:
        self.url = url
        self.services = services
        self.accounts = accounts
        self.redis = services.redis
        self.jobs: list[threading.Thread] = []
        self.paused = False

    def enqueue(self, name: str, *args: str, **options: Any) -> None:
        if name == "app.worker.run_job" and not self.paused:
            job = threading.Thread(target=answer_question, args=(self.services, *args))
            job.start()
            self.jobs.append(job)

    def script(self, *replies: Any) -> None:
        self.services.model = ScriptedModel(script=list(replies))

    def client(self, **rights: Any) -> "Client":
        name = f"user-{uuid4().hex[:8]}"
        self.accounts.add_user(name, PASSWORD, **rights)
        client = Client(base_url=self.url, timeout=20)
        client.name = name
        login = client.post("/auth/login", json={"username": name, "password": PASSWORD})
        client.headers["Authorization"] = f"Bearer {login.json()['token']}"
        return client


class Client(httpx.Client):
    name = ""

    def start(self, question: str = "question", **body: Any) -> dict[str, str]:
        response = self.post("/analyze", json={"question": question, **body})
        assert response.status_code == 202, response.text
        return response.json()

    def follow(self, job_id: str, last: str = "0-0") -> Iterator[dict[str, Any]]:
        path = f"/analyze/{job_id}/events"
        with self.stream("GET", path, headers={"Last-Event-ID": last}) as response:
            assert response.status_code == 200
            for line in response.iter_lines():
                if line.startswith("data: "):
                    yield json.loads(line[6:])

    def ask(self, question: str = "question", **body: Any) -> dict[str, Any]:
        job = self.start(question, **body)
        self.events = list(self.follow(job["job_id"]))
        return self.get(f"/analyze/{job['job_id']}/result").json()


@pytest.fixture(scope="module")
def web(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Web]:
    folder = tmp_path_factory.mktemp("web")
    schema = f"test_{uuid4().hex[:12]}"
    settings = Settings(
        upload_dir=folder / "uploads", artifact_dir=folder / "artifacts", review_timeout_s=10
    )
    accounts = Accounts(settings, schema)
    engine, personal = create_readonly_engine(settings), create_personal_engine(settings)
    with (
        open_sessions(settings, f"{schema}_agent") as sessions,
        _serve(settings, accounts) as (
            url,
            api,
        ),
    ):
        services = Services(
            settings=settings,
            model=ScriptedModel(script=[]),
            small_model=SmallModel(),
            sessions=sessions,
            accounts=accounts,
            redis=connect(settings),
            audit=MemoryAuditLog(),
            engine=engine,
            personal_engine=personal,
            retriever=FakeRetriever(),
            sandbox=UnsafeLocalSandbox(),
        )
        web = Web(url, services, accounts)
        api.state.queue = web
        yield web
        for job in web.jobs:
            job.join(20)
    owner = create_engine(settings.database_url)
    with owner.begin() as connection:
        connection.exec_driver_sql(f'DROP SCHEMA "{schema}", "{schema}_agent" CASCADE')
    for each in (owner, engine, personal):
        each.dispose()
    accounts.close()


@contextmanager
def _serve(settings: Settings, accounts: Accounts) -> Iterator[tuple[str, Any]]:
    api = create_app(settings, accounts)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(api, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
        thread.start()
        while not server.started:
            time.sleep(0.02)
        yield f"http://127.0.0.1:{sock.getsockname()[1]}", api
        server.should_exit = True
        thread.join(10)


@pytest.fixture(autouse=True)
def many_logins(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    if "few_logins" not in request.keywords:
        monkeypatch.setattr(app.api, "LOGINS_PER_MINUTE", 1000)


def wait_for(condition: Callable[[], Any], seconds: float = 10) -> Any:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if found := condition():
            return found
        time.sleep(0.02)
    raise AssertionError("It did not happen in time.")


# Without services


def test_passwords_are_salted_and_checked() -> None:
    stored = hash_password(PASSWORD)
    assert stored != hash_password(PASSWORD)
    assert password_matches(PASSWORD, stored)
    assert not password_matches(PASSWORD + "x", stored)


def test_the_draft_shows_whole_sentences_and_no_contacts_or_images() -> None:
    draft = Draft()

    def add(text: str, message: str = "a") -> str | None:
        partial = draft.add(AIMessageChunk(text, id=message))
        return partial.text if partial else None

    assert add("Write to ana@exam") is None
    assert "ana@" not in (add("ple.com now. ![x](http://evil") or "")
    assert "![" not in (add(".example/?d=1)\n") or "")
    assert add("A second attempt. ", "b") == "A second attempt. "


def test_csv_disarms_formulas() -> None:
    frame = pd.DataFrame({"=x": ["=HYPERLINK(1)", "@a", "fine"], "n": [-1, 2, 3]})
    lines = to_csv(frame).decode("utf-8-sig").splitlines()
    assert lines == ["'=x,n", "'=HYPERLINK(1),-1", "'@a,2", "fine,3"]


def test_reports_have_everything_and_load_nothing_from_outside(store: ResultStore) -> None:
    result_id = store.put(pd.DataFrame({"region": ["Köln", "東京"], "n": [1, 2]}))
    buffer = io.BytesIO()
    plt.figure().savefig(buffer, format="png")
    turn = {
        "question": "How\nmany?",
        "answer": "# Total\n**Three.** ![x](http://127.0.0.1:9/x.png) <img src=http://127.0.0.1:9>"
        "\n\n1. one\n2. two\n   - deep\n\n"
        "| Region | n |\n|---|--:|\n| Köln | **1** |\n\n```\ncode\n```",
        "figures": [{"title": "A [chart]", "image_id": store.put_image(buffer.getvalue())}],
        "steps": [
            {"ok": True, "code": "SELECT '```'", "language": "sql", "result_id": result_id},
            {"ok": True, "code": "x", "language": "python", "result_id": "res_000000000000"},
        ],
    }
    assert build_pdf([turn], store).startswith(b"%PDF")
    archive = zipfile.ZipFile(io.BytesIO(build_zip([turn], store)))
    report = archive.read("report.md").decode()
    assert "## 1. How many?" in report and "````sql\nSELECT '```'\n````" in report
    assert "no longer stored" in report
    assert "Köln,1" in archive.read(f"tables/{result_id}.csv").decode()


def test_the_servers_listen_on_this_computer_only() -> None:
    api, *workers, page = commands(2, 8501)
    assert "127.0.0.1" in api and "127.0.0.1" in page and len(workers) == 2


# Access


@pytest.mark.integration
def test_everything_needs_a_login(web: Web) -> None:
    with httpx.Client(base_url=web.url) as client:
        for method, path in [
            ("GET", "/me"),
            ("GET", "/sessions"),
            ("POST", "/analyze"),
            ("PUT", "/files/a.csv"),
            ("GET", "/results/res_000000000000"),
            ("GET", "/analyze/x/events"),
        ]:
            assert client.request(method, path).status_code == 401, path
        client.headers["Authorization"] = "Bearer wrong"
        assert client.get("/me").status_code == 401


@pytest.mark.integration
def test_logging_out_ends_the_login(web: Web) -> None:
    client = web.client()
    assert client.get("/me").json()["username"] == client.name
    assert client.post("/auth/logout").status_code == 204
    assert client.get("/me").status_code == 401


@pytest.mark.integration
@pytest.mark.few_logins
def test_guessing_passwords_is_slowed_down(web: Web) -> None:
    web.redis.delete("limit:login:from:127.0.0.1")  # Used up by the other tests.
    web.accounts.add_user(name := f"victim-{uuid4().hex[:8]}", PASSWORD)
    with httpx.Client(base_url=web.url) as client:
        login = {"username": name, "password": "wrong password"}
        codes = [client.post("/auth/login", json=login).status_code for _ in range(6)]
        assert codes == [401] * 5 + [429]
        blocked = client.post("/auth/login", json={**login, "password": PASSWORD})
        assert blocked.status_code == 429 and int(blocked.headers["Retry-After"]) > 0


@pytest.mark.integration
def test_nobody_reaches_what_belongs_to_someone_else(web: Web) -> None:
    owner, other = web.client(), web.client()
    web.script(sql(SEGMENTS), DONE)
    turn = owner.ask()
    result_id = turn["steps"][0]["result_id"]
    owner.put("/files/secret.csv", content=b"a\n1\n")
    assert owner.get(f"/results/{result_id}").status_code == 200
    job, session = turn["job_id"], turn["session_id"]
    for method, path, body in [
        ("GET", f"/results/{result_id}", None),
        ("GET", f"/results/{result_id}/csv", None),
        ("GET", f"/sessions/{session}/messages", None),
        ("GET", f"/sessions/{session}/report", None),
        ("DELETE", f"/sessions/{session}", None),
        ("GET", f"/analyze/{job}/status", None),
        ("GET", f"/analyze/{job}/events", None),
        ("POST", f"/analyze/{job}/cancel", None),
        ("POST", f"/analyze/{job}/review", {"review_id": "x", "approved": True}),
        ("POST", "/analyze", {"question": "hi", "session_id": session}),
    ]:
        assert other.request(method, path, json=body).status_code == 404, path
    assert other.get("/files").json() == []
    # Nor through the agent: its tools only know the other user's folder.
    web.script(
        calls(("file_reader", {"filename": f"../{owner.name}/secret.csv"})),
        calls(
            (
                "chart_renderer",
                {"result_id": result_id, "chart_type": "bar", "x": "segment"}
                | {"y": "customers", "title": "t"},
            )
        ),
        DONE,
    )
    assert [step["ok"] for step in other.ask()["steps"]] == [False, False]


@pytest.mark.integration
def test_a_user_without_the_database_has_no_tools_for_it(web: Web) -> None:
    client = web.client(sources={"files"})
    web.script(sql(SEGMENTS), DONE)
    client.ask()
    prompt = web.services.model.seen[0][0].text
    assert "no access to the database" in prompt
    assert not any(event.get("row_count") for event in client.events)
    denied = web.client(sources={"database"}).put("/files/a.csv", content=b"a\n1\n")
    assert denied.status_code == 403


# Files


@pytest.mark.integration
def test_an_uploaded_file_can_be_analyzed(web: Web) -> None:
    client = web.client()
    response = client.put("/files/my%20sales.csv", content=b"region,n\nnorth,1\nsouth,2\n")
    assert response.json() == {"name": "my sales.csv", "bytes": 25}
    web.script(calls(("file_reader", {"filename": "my sales.csv"})), DONE)
    step = client.ask()["steps"][0]
    assert step["ok"] and step["row_count"] == 2 and step["subject"] == "my sales.csv"
    assert "'my sales.csv'" in web.services.model.seen[0][0].text  # The agent knows about it.
    client.delete("/files/my%20sales.csv")
    assert client.get("/files").json() == []


@pytest.mark.integration
def test_uploads_are_checked(web: Web, monkeypatch: pytest.MonkeyPatch) -> None:
    client = web.client()
    assert client.put("/files/run.sh", content=b"x").status_code == 400
    assert client.put("/files/empty.csv", content=b"").status_code == 400
    name = client.put("/files/..%5C..%5Cetc%5Cx.csv", content=b"a\n1\n").json()["name"]
    assert name == "x.csv"
    monkeypatch.setattr(app.api, "MAX_FILE_BYTES", 10)
    assert client.put("/files/big.csv", content=b"a" * 11).status_code == 413
    assert [file["name"] for file in client.get("/files").json()] == ["x.csv"]


# Questions


@pytest.mark.integration
def test_a_question_streams_its_progress_and_is_kept(web: Web) -> None:
    client = web.client()
    chart = {"chart_type": "bar", "x": "segment", "y": "customers", "title": "Customers"}

    def draw(messages: list[Any]) -> AIMessage:
        found = json.loads(messages[-1].text)["data"]["result_id"]
        return calls(("chart_renderer", {"result_id": found, **chart}))

    web.script(sql(SEGMENTS), draw, AIMessage("Most are consumers."))
    turn = client.ask("Customers by segment?")
    kinds = [event["type"] for event in client.events]
    assert kinds == ["started", "tool", "step", "tool", "step", "figure", "done"]
    assert client.events[-1]["answer"] == turn["answer"] == "Most are consumers."
    assert turn["steps"][0]["code"] == SEGMENTS and turn["steps"][0]["language"] == "sql"

    result = f"/results/{turn['steps'][0]['result_id']}"
    assert client.get(result).json()["columns"] == ["segment", "customers"]
    assert client.get(f"{result}/csv").text.count("\n") == 4
    image = client.get(f"/images/{turn['figures'][0]['image_id']}")
    assert image.content.startswith(b"\x89PNG")

    session = turn["session_id"]
    assert client.get("/sessions").json()[0]["title"] == "Customers by segment?"
    client.post(f"/analyze/{turn['job_id']}/feedback", json={"rating": 1})
    assert client.get(f"/sessions/{session}/messages").json()[0]["rating"] == 1
    assert client.get(f"/sessions/{session}/report").content.startswith(b"%PDF")

    # The second question knows about the first.
    web.script(AIMessage("As I said."))
    client.ask("And now?", session_id=session)
    assert any("Customers by segment?" in m.text for m in web.services.model.seen[0])
    assert client.delete(f"/sessions/{session}").status_code == 204
    assert client.get(f"/sessions/{session}/messages").status_code == 404


@pytest.mark.integration
def test_the_first_words_come_before_the_first_step(
    web: Web, monkeypatch: pytest.MonkeyPatch
) -> None:
    small = SmallModel(script=[intent(opening="I'll count the customers.")])
    monkeypatch.setattr(web.services, "small_model", small)
    client = web.client()
    web.script(sql(SEGMENTS), DONE)
    client.ask()
    assert [event["type"] for event in client.events[:3]] == ["started", "opening", "tool"]
    assert client.events[1]["text"] == "I'll count the customers."


class StreamingModel(ScriptedModel):
    def _stream(self, messages: Any, *args: Any, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        message_id = uuid4().hex
        for word in self.script.pop(0).split(" "):
            chunk = AIMessageChunk(f"{word} ", id=message_id)
            yield ChatGenerationChunk(message=chunk)


@pytest.mark.integration
def test_the_answer_arrives_in_parts_that_are_already_clean(web: Web) -> None:
    client = web.client()
    web.services.model = StreamingModel(script=["It is 5. Write to ana@example.com today. Bye."])
    turn = client.ask()
    parts = [event["text"] for event in client.events if event["type"] == "partial"]
    assert parts[0] == "It is 5. " and len(parts) >= 2
    assert "ana@" not in json.dumps(client.events) + turn["answer"]


@pytest.mark.integration
def test_a_broken_stream_goes_on_where_it_stopped(web: Web) -> None:
    client = web.client()
    web.script(sql(SEGMENTS), DONE)
    turn = client.ask()
    ids = [i.decode() for i, _ in web.redis.xrange(f"job:{turn['job_id']}:events")]
    rest = list(client.follow(turn["job_id"], last=ids[1]))
    assert rest == client.events[2:]
    # Long after, when the events are gone, the stream still ends properly.
    web.redis.delete(f"job:{turn['job_id']}:events")
    assert [event["type"] for event in client.follow(turn["job_id"])] == ["done"]


@pytest.mark.integration
@pytest.mark.parametrize("approved", [True, False])
def test_personal_data_waits_for_a_decision(web: Web, approved: bool) -> None:
    client = web.client(approve_personal=True)
    web.script(sql("SELECT name FROM customers WHERE customer_id = 42"), DONE)
    job = client.start()["job_id"]
    events = []
    for event in client.follow(job):
        events.append(event)
        if event["type"] == "review":
            assert event["kind"] == "personal_data" and "SELECT name" in event["content"]
            decision = {"review_id": event["review_id"], "approved": approved}
            assert client.post(f"/analyze/{job}/review", json=decision).status_code == 204
            # A second click changes nothing.
            again = client.post(f"/analyze/{job}/review", json={**decision, "approved": True})
            assert again.status_code == 409
    step = next(event for event in events if event["type"] == "step")
    assert step["ok"] is approved
    # The history has the code, but never the rows.
    assert "Noah" not in json.dumps(events) + json.dumps(web.accounts.turn(job), default=str)


@pytest.mark.integration
def test_without_the_right_nobody_is_asked(web: Web) -> None:
    client = web.client(approve_personal=False)
    web.script(sql("SELECT name FROM customers WHERE customer_id = 42"), DONE)
    assert client.ask()["steps"][0]["ok"] is False
    assert "review" not in [event["type"] for event in client.events]


@pytest.mark.integration
def test_silence_means_no(web: Web, monkeypatch: pytest.MonkeyPatch) -> None:
    channel = JobChannel(web.redis, uuid4().hex)
    assert channel.ask("r1", {"kind": "personal_data"}, timeout_s=1) is False
    assert channel.decide("r1", True) is False


@pytest.mark.integration
def test_one_question_at_a_time_and_stopping(web: Web) -> None:
    client = web.client()
    web.paused = True
    try:
        job = client.start()
        body = {"question": "another", "session_id": job["session_id"]}
        assert client.post("/analyze", json=body).status_code == 409
        assert client.get(f"/analyze/{job['job_id']}/result").status_code == 409
        client.post(f"/analyze/{job['job_id']}/cancel")
        assert client.get(f"/analyze/{job['job_id']}/status").json()["status"] == "cancelled"
        assert client.post("/analyze", json=body).status_code == 202
    finally:
        web.paused = False


@pytest.mark.integration
def test_stopping_while_it_works(web: Web) -> None:
    client = web.client()
    started, go_on = threading.Event(), threading.Event()

    def slow(messages: list[Any]) -> AIMessage:
        started.set()
        go_on.wait(10)
        return sql(SEGMENTS)

    web.script(slow, DONE)
    job = client.start()
    started.wait(10)
    client.post(f"/analyze/{job['job_id']}/cancel")
    go_on.set()
    assert list(client.follow(job["job_id"]))[-1]["status"] == "cancelled"
    # The conversation can go on, although the last turn broke off.
    web.script(AIMessage("Fine."))
    assert client.ask(session_id=job["session_id"])["answer"] == "Fine."


@pytest.mark.integration
def test_errors_are_reported_without_details(web: Web) -> None:
    client = web.client()
    web.script(RuntimeError("secret detail"))
    turn = client.ask()
    assert turn["status"] == "failed" and "Something went wrong" in turn["error"]
    assert "secret" not in json.dumps(client.events)


@pytest.mark.integration
def test_a_dead_worker_does_not_block_the_conversation(web: Web) -> None:
    client = web.client()
    web.paused = True
    try:
        job = client.start()
        web.accounts.start(job["job_id"])  # And then the worker is killed.
        assert list(client.follow(job["job_id"]))[-1]["status"] == "failed"
        body = {"question": "again", "session_id": job["session_id"]}
        assert client.post("/analyze", json=body).status_code == 202
    finally:
        web.paused = False


@pytest.mark.integration
def test_questions_are_limited_per_user(web: Web, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web.services.settings, "questions_per_hour", 1)
    client = web.client()
    web.script(DONE, DONE)
    client.ask()
    assert client.post("/analyze", json={"question": "again"}).status_code == 429
    web.client().ask()  # Someone else is not affected.


@pytest.mark.integration
def test_the_real_queue_hands_over_questions(web: Web, monkeypatch: pytest.MonkeyPatch) -> None:
    client = web.client()
    web.script(AIMessage("From the queue."))
    web.paused = True
    job = client.start()
    web.paused = False
    monkeypatch.setattr(app.worker, "_services", web.services)
    queue = open_queue(web.redis, f"test-{uuid4().hex}")
    queue.enqueue("app.worker.run_job", job["job_id"], result_ttl=0)
    queue.enqueue("app.worker.run_job", job["job_id"], result_ttl=0)  # Delivered twice, run once.
    queue.enqueue("app.worker.forget", "web-nothing", result_ttl=0)
    worker = SimpleWorker([queue], connection=web.redis, serializer=JSONSerializer)
    worker.work(burst=True)
    assert queue.failed_job_registry.count == 0
    queue.delete()
    assert client.get(f"/analyze/{job['job_id']}/result").json()["answer"] == "From the queue."


# The page


def test_the_page_can_send_images() -> None:
    """Streamlit extends Starlette's compression, and the two must fit together."""

    async def image(scope: Any, receive: Any, send: Any) -> None:
        await Response(b"\x89PNG" * 500, media_type="image/png")(scope, receive, send)

    response = TestClient(MediaAwareGZipMiddleware(image)).get("/media/x.png")
    assert response.status_code == 200 and response.content.startswith(b"\x89PNG")


@pytest.fixture
def page(web: Web, monkeypatch: pytest.MonkeyPatch) -> Callable[..., AppTest]:
    monkeypatch.setenv("API_URL", web.url)

    def log_in(**rights: Any) -> AppTest:
        web.accounts.add_user(name := f"page-{uuid4().hex[:8]}", PASSWORD, **rights)
        page = AppTest.from_file("../app/ui.py", default_timeout=20).run()
        page.text_input[0].input(name)
        page.text_input[1].input(PASSWORD)
        page.button[0].click().run()
        assert not page.exception and not page.error
        return page

    return log_in


def texts(page: AppTest) -> str:
    return "\n".join(element.value for element in [*page.markdown, *page.caption, *page.code])


@pytest.mark.integration
def test_the_page_answers_a_question(web: Web, page: Callable[..., AppTest]) -> None:
    view = page()
    web.script(sql(SEGMENTS), AIMessage("There are **2,000**, worth $5 and $6."))
    view.chat_input[0].set_value("How many customers?").run()
    assert not view.exception
    assert "worth \\$5 and \\$6" in texts(view)
    assert "None" not in texts(view)
    assert SEGMENTS in texts(view)
    assert list(view.dataframe[0].value.columns) == ["segment", "customers"]
    next(button for button in view.button if button.label == "Create report").click().run()
    assert not view.exception and not view.error


@pytest.mark.integration
def test_the_page_asks_before_it_shows_personal_data(
    web: Web, page: Callable[..., AppTest], monkeypatch: pytest.MonkeyPatch
) -> None:
    view = page(approve_personal=True)
    small = SmallModel(script=[intent(opening="I'll look up the customer.")])
    monkeypatch.setattr(web.services, "small_model", small)
    web.script(sql("SELECT name FROM customers WHERE customer_id = 42"), AIMessage("Noah Khan."))
    view.chat_input[0].set_value("Who is customer 42?").run()
    assert "SELECT name" in texts(view) and "Noah" not in texts(view)
    assert "I'll look up the customer." in texts(view)
    next(button for button in view.button if button.label == "Allow").click().run()
    assert not view.exception
    assert "Noah Khan." in texts(view)


@pytest.mark.integration
def test_the_page_says_when_a_login_is_wrong(web: Web, page: Callable[..., AppTest]) -> None:
    view = AppTest.from_file("../app/ui.py", default_timeout=20).run()
    view.text_input[0].input("nobody")
    view.text_input[1].input("wrong password")
    view.button[0].click().run()
    assert "wrong" in view.error[0].value
