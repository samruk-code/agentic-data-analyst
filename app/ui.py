"""The web page. It only talks to the API, so it can do no more than the user may.

Started by app.web, or: uv run streamlit run app/ui.py
"""

import json
import os
from collections.abc import Iterator
from typing import Any
from urllib.parse import quote

import httpx
import pandas as pd
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
PROGRESS = {
    "schema_inspector": "Looking at the schema",
    "sql_query_runner": "Running a query",
    "file_reader": "Reading the file",
    "python_executor": "Running Python",
    "chart_renderer": "Drawing a chart",
}
QUESTIONS = {
    "python": "Run this code?",
    "personal_data": "Allow this query? The rows are also sent to the model provider.",
    "more_steps": "Let the agent take 10 more steps?",
}
EXAMPLES = [
    "What was our net revenue by region last quarter?",
    "Plot monthly revenue for 2026 as a line chart",
    "Which products are below their reorder point?",
]
state = st.session_state


@st.cache_resource
def client() -> httpx.Client:
    return httpx.Client(base_url=API_URL, timeout=30)


class Refused(Exception):
    """The API said no. The message is meant for the user."""


def check(response: httpx.Response) -> httpx.Response:
    if response.status_code == 401 and "token" in state:
        state.clear()
        st.rerun()
    if response.is_error:
        try:
            detail = response.json()["detail"]
        except (ValueError, KeyError, TypeError):
            detail = None
        raise Refused(detail if isinstance(detail, str) else "The request was refused.")
    return response


def headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {state.token}"} if "token" in state else {}


def call(method: str, path: str, **options: Any) -> httpx.Response:
    try:
        return check(client().request(method, path, headers=headers(), **options))
    except httpx.TransportError as error:
        raise Refused("The server cannot be reached. Is it running?") from error


def text(value: str) -> str:
    """Markdown in which $ is a currency and not the start of a formula."""
    return value.replace("\\$", "$").replace("$", "\\$")


def shorten(value: str, most: int) -> str:
    return value if len(value) <= most else f"{value[: most - 1].rstrip()}…"


# Loaded once per login. The API still checks each first request.
@st.cache_data(show_spinner=False, ttl=600, max_entries=200)
def load(path: str, _token: str, user_key: str) -> bytes | None:
    try:
        return call("GET", path).content
    except Refused:
        return None


def fetch(path: str) -> bytes | None:
    return load(path, state.token, state.me["username"])


def login_page() -> None:
    st.title("Data analyst")
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Log in", type="primary"):
            try:
                login = {"username": username, "password": password}
                state.token = call("POST", "/auth/login", json=login).json()["token"]
                state.me = call("GET", "/me").json()
                st.rerun()
            except Refused as error:
                st.error(str(error))
    st.caption("No account yet? Add one with: uv run python -m app.users add NAME")


def open_session(session_id: str | None) -> None:
    state.session_id = session_id
    state.pop("job", None)
    state.pop("report", None)


def sidebar() -> None:
    with st.sidebar:
        if st.button("New conversation", icon=":material/add:", width="stretch"):
            open_session(None)
        if "files" in state.me["sources"]:
            files()
        st.subheader("Conversations")
        for item in call("GET", "/sessions").json():
            current = item["session_id"] == state.session_id
            name, remove = st.columns([5, 1])
            name.button(
                text(shorten(item["title"], 34)),
                key=f"open-{item['session_id']}",
                type="secondary" if current else "tertiary",
                help=text(item["title"]),
                on_click=open_session,
                args=(item["session_id"],),
            )
            if remove.button("", icon=":material/delete:", key=f"delete-{item['session_id']}"):
                confirm_delete(item)
        st.divider()
        st.caption(f"Logged in as {state.me['username']}")
        if st.button("Log out"):
            call("POST", "/auth/logout")
            state.clear()
            st.rerun()


@st.dialog("Delete this conversation?")
def confirm_delete(item: dict[str, Any]) -> None:
    st.write(text(item["title"]))
    if st.button("Delete", type="primary"):
        try:
            call("DELETE", f"/sessions/{item['session_id']}")
        except Refused as error:
            st.error(str(error))
            return
        if item["session_id"] == state.session_id:
            open_session(None)
        st.rerun()


def files() -> None:
    st.subheader("Files")
    upload = st.file_uploader(
        "Upload a file", type=["csv", "tsv", "parquet", "json", "jsonl", "xlsx"], max_upload_size=50
    )
    if upload and state.get("uploaded") != upload.file_id:
        call("PUT", f"/files/{quote(upload.name, safe='')}", content=upload.getvalue())
        state.uploaded = upload.file_id  # The page runs again on each click: upload only once.
    for file in call("GET", "/files").json():
        name, remove = st.columns([5, 1])
        name.caption(f"{text(file['name'])} ({max(file['bytes'] / 1000, 1):,.0f} KB)")
        if remove.button("", icon=":material/close:", key=f"file-{file['name']}"):
            call("DELETE", f"/files/{quote(file['name'], safe='')}")
            st.rerun()


def figures(items: list[dict[str, Any]]) -> None:
    for figure in items:
        if png := fetch(f"/images/{figure['image_id']}"):
            st.image(png, caption=text(figure["title"]))
        else:
            st.caption(f"The chart {text(figure['title'])!r} is no longer stored.")


def details(turn: dict[str, Any]) -> None:
    """The tables and the code behind an answer."""
    tables = [step for step in turn["steps"] if step["ok"] and step["result_id"]]
    if tables:
        with st.expander("Tables"):
            for step in tables:
                found = fetch(f"/results/{step['result_id']}")
                if found is None:
                    st.caption("This table is no longer stored. Ask again to get it back.")
                    continue
                table = json.loads(found)
                st.dataframe(pd.DataFrame(table["rows"], columns=table["columns"]), hide_index=True)
                shown = len(table["rows"])
                if shown < table["row_count"]:
                    st.caption(f"The first {shown} of {table['row_count']:,} rows.")
                if csv := fetch(f"/results/{step['result_id']}/csv"):
                    st.download_button(
                        "Download CSV",
                        csv,
                        f"{step['result_id']}.csv",
                        "text/csv",
                        key=f"csv-{turn['job_id']}-{step['result_id']}",
                    )
    if code := [step for step in turn["steps"] if step["code"]]:
        with st.expander("Generated code"):
            for step in code:
                st.code(step["code"], language=step["language"])
                if not step["ok"]:
                    st.caption(f"This attempt failed: {text(step['error'] or '')}")


def rate(job_id: str) -> None:
    choice = state[f"rate-{job_id}"]
    if choice is not None:
        call("POST", f"/analyze/{job_id}/feedback", json={"rating": 1 if choice else -1})


def show_turn(turn: dict[str, Any]) -> None:
    with st.chat_message("user"):
        st.markdown(text(turn["question"]))
    if turn["status"] in ("queued", "running"):
        return
    with st.chat_message("assistant"):
        if turn["status"] == "cancelled":
            st.caption("Stopped.")
        elif turn["status"] == "failed":
            st.error(turn["error"] or "The question could not be answered.")
        else:
            st.markdown(text(turn["answer"] or ""))
        figures(turn["figures"])
        details(turn)
        if turn["status"] == "finished":
            key = f"rate-{turn['job_id']}"
            if key not in state and turn["rating"]:
                state[key] = 1 if turn["rating"] > 0 else 0
            st.feedback("thumbs", key=key, on_change=rate, args=(turn["job_id"],))


def stream(job: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The events of a job, from where the page last stopped."""
    while True:
        try:
            with client().stream(
                "GET",
                f"/analyze/{job['job_id']}/events",
                headers={**headers(), "Last-Event-ID": job["last"]},
                timeout=60,
            ) as response:
                if response.is_error:
                    response.read()
                check(response)
                for line in response.iter_lines():
                    if line.startswith("id: "):
                        job["last"] = line[4:]
                    elif line.startswith("data: "):
                        event = json.loads(line[6:])
                        yield event
                        if event["type"] == "done":
                            return
                return
        except httpx.TransportError as error:
            job["broken"] = job.get("broken", 0) + 1
            if job["broken"] > 3:
                raise Refused("The connection was lost. Reload the page to go on.") from error


def decide(job: dict[str, Any], approved: bool) -> None:
    review = job.pop("review")
    try:
        answer = {"review_id": review["review_id"], "approved": approved}
        call("POST", f"/analyze/{job['job_id']}/review", json=answer)
    except Refused as error:
        st.toast(str(error))


def ask_review(job: dict[str, Any]) -> None:
    review = job["review"]
    with st.container(border=True):
        st.markdown(f"**{QUESTIONS[review['kind']]}**")
        st.write(text(review["reason"]))
        if review["content"]:
            st.code(review["content"], language="sql" if review["kind"] != "python" else "python")
        st.caption(f"Without a reply within {review['timeout_s'] // 60} minutes, the answer is no.")
        yes, no, _ = st.columns([1, 2, 4])
        yes.button("Allow", type="primary", on_click=decide, args=(job, True))
        no.button("Do not allow", on_click=decide, args=(job, False))


def stop(job_id: str) -> None:
    call("POST", f"/analyze/{job_id}/cancel")


def show_job(job: dict[str, Any]) -> None:
    """Follow a running question until it is done or needs a decision."""
    with st.chat_message("assistant"):
        if "review" in job:
            ask_review(job)
            return
        st.button("Stop", icon=":material/stop:", on_click=stop, args=(job["job_id"],))
        opening = st.empty()
        if job.get("opening"):  # Shown again after a decision.
            opening.markdown(text(job["opening"]))
        progress = st.status(job["steps"][-1] if job["steps"] else "Waiting to start…")
        for step in job["steps"]:
            progress.write(step)
        answer = st.empty()
        for event in stream(job):
            label = None
            match event["type"]:
                case "started":
                    label = "Reading the question…"
                case "opening":
                    job["opening"] = event["text"]
                    opening.markdown(text(event["text"]))
                case "tool":
                    label = f"{PROGRESS.get(event['tool'], 'Working')}…"
                    answer.empty()  # What came before the call was not the answer yet.
                case "partial":
                    answer.markdown(text(event["text"]))
                case "figure":
                    figures([event])
                case "notice":
                    st.info(text(event["text"]))
                case "review":
                    job["review"] = event
                    st.rerun()
                case "done":
                    state.pop("job", None)
                    state.pop("report", None)
                    st.rerun()
            if label:
                job["steps"].append(label)
                progress.update(label=label)
                progress.write(label)


def report(turns: list[dict[str, Any]]) -> None:
    """Made only on request: it loads every chart and table of the conversation."""
    if not any(turn["status"] == "finished" for turn in turns):
        return
    if "report" not in state:
        if st.button("Create report", icon=":material/description:"):
            path = f"/sessions/{state.session_id}/report"
            with st.spinner("Creating the report…"):
                state.report = {
                    kind: call("GET", path, params={"format": kind}).content
                    for kind in ("pdf", "zip")
                }
            st.rerun()
        return
    pdf, archive, _ = st.columns([1, 2, 2])
    pdf.download_button("PDF", state.report["pdf"], "report.pdf", "application/pdf")
    archive.download_button(
        "ZIP with tables and code", state.report["zip"], "report.zip", "application/zip"
    )


def start(question: str) -> None:
    body = {"question": question, "session_id": state.session_id}
    job = call("POST", "/analyze", json=body).json()
    state.session_id = job["session_id"]
    state.job = {"job_id": job["job_id"], "last": "0-0", "steps": []}
    state.pop("report", None)


def chat_page() -> None:
    state.setdefault("session_id", None)
    sidebar()
    turns = []
    if state.session_id:
        turns = call("GET", f"/sessions/{state.session_id}/messages").json()
    else:
        st.title("What would you like to know?")
        for example in EXAMPLES if "database" in state.me["sources"] else ():
            if st.button(example):
                start(example)
                st.rerun()
    for turn in turns:
        show_turn(turn)
    active = turns[-1] if turns and turns[-1]["status"] in ("queued", "running") else None
    if active and state.get("job", {}).get("job_id") != active["job_id"]:
        state.job = {"job_id": active["job_id"], "last": "0-0", "steps": []}  # Page reloaded.
    if not active:
        state.pop("job", None)
        report(turns)
    # Before the job, which keeps the page busy until it is done.
    question = st.chat_input("Ask a question about your data", disabled=active is not None)
    if question:
        start(question)
        st.rerun()
    if active:
        show_job(state.job)


st.set_page_config(page_title="Data analyst", page_icon=":material/analytics:")
try:
    # Not as one expression: Streamlit would show its value.
    if "token" in state:
        chat_page()
    else:
        login_page()
except Refused as refused:
    st.error(str(refused))
