"""Command-line chat with the agent: uv run python -m app.cli"""

import argparse
import contextlib
import logging
import re
import sys
from collections.abc import Iterator
from datetime import date, datetime
from pathlib import Path

from psycopg_pool import PoolTimeout
from sqlalchemy import Engine

from agent.audit import AuditUnavailable, PostgresAuditLog
from agent.checkpoints import SessionStore, open_sessions
from agent.core import build_agent
from agent.llm import ConfigurationError, create_model
from agent.review import Review
from agent.session import Answer, ChatSession, FigureReady, Notice, Opening, ToolRequested
from agent.tracing import configure_tracing
from app.config import get_settings
from app.db import create_personal_engine, create_readonly_engine
from app.maintenance import clean_up, create_store
from tools.sandbox import Sandbox, SandboxUnavailable, build_image, image_exists
from tools.schema_index import SchemaIndex, open_schema_index
from tools.schema_models import ModelUnavailable

logger = logging.getLogger(__name__)

HELP = (
    "Commands: /new starts over, /continue finishes an interrupted question, "
    "/trace shows the last turn's steps, /context shows what fills the model's context, "
    "/quit exits."
)
LATEST = "latest"
PROGRESS = {
    "schema_inspector": "Looking at the schema",
    "sql_query_runner": "Running a query",
    "file_reader": "Reading the file",
    "python_executor": "Running Python",
    "chart_renderer": "Drawing a chart",
}


def printable(text: str) -> str:
    """Escape control characters. Otherwise code could use them to hide itself in the terminal."""
    return "".join(
        char if char.isprintable() or char in "\n\t" else char.encode("unicode_escape").decode()
        for char in text
    )


def ask_approval(review: Review) -> bool:
    question = {
        "python": "Run this code?",
        "personal_data": "Let the agent read this? The rows are also sent to the model provider.",
        "more_steps": "Let it make 10 more?",
    }[review.kind]
    print(f"\n{printable(review.reason)}")
    if review.question:
        print(f"Question: {printable(review.question)}")
    if review.steps:
        print("Steps so far:")
        print("\n".join(f"  - {printable(step)}" for step in review.steps))
    if review.content:
        print()
        print("\n".join(f"    {line}" for line in printable(review.content).split("\n")))
    if not sys.stdin.isatty():
        print("\nDeclined: there is no terminal to approve it.")
        return False
    try:
        return input(f"\n{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def save_figure(figure: FigureReady, folder: Path) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "-", figure.title.lower()).strip("-")[:50] or "figure"
    stem = f"{datetime.now():%Y%m%d-%H%M%S}-{slug}"
    number = 1
    while True:
        path = folder / (f"{stem}.png" if number == 1 else f"{stem}-{number}.png")
        try:
            with path.open("xb") as file:
                file.write(figure.png)
            return path
        except FileExistsError:
            number += 1


def run_turn(session: ChatSession, question: str | None, folder: Path) -> bool:
    """Run one question, or continue the interrupted one if it is None.

    Prints what happens, and returns whether the turn finished.
    """
    try:
        for event in session.resume() if question is None else session.ask(question):
            match event:
                case Opening(text):
                    print(f"  {printable(text)}", flush=True)
                case ToolRequested(name):
                    print(f"  {PROGRESS.get(name, printable(name))}…", flush=True)
                case Notice(text):
                    print(f"  Note: {printable(text)}", flush=True)
                case FigureReady():
                    print(f"  Chart saved: {save_figure(event, folder)}", flush=True)
                case Answer(text):
                    print(f"\n{printable(text)}\n")
        print(f"[{session.trace.summary()}]")
        return True
    except KeyboardInterrupt:
        print("\nCancelled. /continue picks it up again.")
    except Exception as error:
        logger.exception("The turn failed")
        print(
            f"\nThe question could not be answered ({type(error).__name__}). "
            f"Details are in {folder / 'agent.log'}. /continue tries again from the last step."
        )
    return False


def show_context(session: ChatSession) -> None:
    layers = session.context_tokens
    for name, tokens in layers.items():
        print(f"{name:<18} {tokens:>7,}")
    print(f"{'total':<18} {sum(layers.values()):>7,} tokens (estimated)")


def questions() -> Iterator[str]:
    while True:
        try:
            yield input("\n> ").strip()
        except KeyboardInterrupt:
            print()
        except EOFError:
            print()
            return


def chat(session: ChatSession, folder: Path) -> None:
    print(f"Ask a question about the data. {HELP}")
    for line in questions():
        match line:
            case "":
                continue
            case "/quit" | "/exit":
                return
            case "/new":
                session.reset()
                print("Started a new conversation.")
            case "/trace":
                print(session.trace.details())
            case "/context":
                show_context(session)
            case "/continue":
                if session.unfinished_question is None:
                    print("The last question was finished. There is nothing to continue.")
                else:
                    run_turn(session, None, folder)
            case _ if line.startswith("/"):
                print(HELP)
            case _:
                run_turn(session, line, folder)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="app.cli", description="Chat with your data.")
    parser.add_argument("--question", help="answer one question and exit")
    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        default=date.today(),
        metavar="YYYY-MM-DD",
        help="the date to treat as today",
    )
    parser.add_argument(
        "--confirm-python",
        action="store_true",
        help="ask before running the agent's Python code, although it is sandboxed",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const=LATEST,
        metavar="SESSION_ID",
        help="go on with a saved conversation, by default the latest one",
    )
    return parser.parse_args(argv)


def find_session(sessions: SessionStore, wanted: str | None) -> str | None:
    """The saved session to resume, or None to start a new one."""
    if wanted is None:
        return None
    found = sessions.latest() if wanted == LATEST else wanted
    if found is None or not sessions.exists(found):
        raise ConfigurationError("There is no such saved conversation to resume.")
    return found


def refresh_index(index: SchemaIndex, engine: Engine) -> None:
    """Pick up schema changes. The first run also downloads the search model."""
    try:
        report = index.refresh(engine)
    except ModelUnavailable as error:
        raise ConfigurationError(
            f"The schema search model {error} could not be loaded. "
            "The first start needs an internet connection to download it."
        ) from error
    if report.embedded or report.removed:
        print(f"Schema index updated: {report}.")


def open_sandbox() -> Sandbox | None:
    """Start the Python sandbox. Without it, Python stays off: there is no unsafe fallback."""
    try:
        if not image_exists():
            print("Building the Python sandbox. This happens once and takes a few minutes…")
            build_image()
    except SandboxUnavailable as error:
        print(f"Python is switched off. {error}")
        return None
    sandbox = Sandbox()
    sandbox.warm()
    return sandbox


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    try:
        model = create_model(settings)
        small_model = create_model(settings, settings.small_model)
    except ConfigurationError as error:
        print(error, file=sys.stderr)
        return 2
    folder = settings.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=folder / "agent.log",
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    audit = PostgresAuditLog(settings)
    tracing = configure_tracing(settings, audit)
    engine = create_readonly_engine(settings)
    personal_engine = create_personal_engine(settings)
    sandbox = None
    try:
        with open_sessions(settings) as sessions, open_schema_index(settings) as index:
            session_id = find_session(sessions, args.resume)
            store = create_store(settings)
            clean_up(settings, sessions, store, keep=session_id)
            refresh_index(index, engine)
            sandbox = open_sandbox()
            agent = build_agent(
                model,
                small_model=small_model,
                checkpointer=sessions.saver,
                store=store,
                engine=engine,
                settings=settings,
                retriever=index,
                as_of=args.as_of,
                audit=audit,
                sandbox=sandbox,
                personal_engine=personal_engine,
                confirm_python=args.confirm_python,
            )
            session = ChatSession(
                agent,
                store=store,
                model_name=settings.llm_model,
                approve=ask_approval,
                audit=audit,
                settings=settings,
                session_id=session_id,
            )
            if args.question:
                return 0 if run_turn(session, args.question, folder) else 1
            with contextlib.suppress(ImportError):
                import readline  # noqa: F401  Gives input() line editing and history.
            if question := session.unfinished_question:
                print(f"This question was interrupted: {printable(question)}")
                print("Type /continue to finish it, or ask something else.\n")
            chat(session, folder)
            if session.history:
                print(f"To go on later: uv run python -m app.cli --resume {session.session_id}")
            return 0
    except (ConfigurationError, AuditUnavailable) as error:
        print(error, file=sys.stderr)
        return 2
    except PoolTimeout:
        print("Postgres is not reachable. Start it: docker compose up -d --wait", file=sys.stderr)
        return 2
    finally:
        if sandbox:
            sandbox.close()
        engine.dispose()
        personal_engine.dispose()
        audit.close()
        if tracing:
            tracing.flush()


if __name__ == "__main__":
    sys.exit(main())
