"""Run by test_sessions.py in its own process, which is killed while the turn is running."""

import sys
import time
from datetime import date
from pathlib import Path

from agent.audit import MemoryAuditLog
from agent.checkpoints import open_sessions
from agent.core import build_agent
from agent.session import ChatSession
from app.config import get_settings
from app.db import create_readonly_engine
from tests.fakes import FakeRetriever, ScriptedModel, SmallModel, calls, sql
from tools.store import ResultStore


def hang(*args: object) -> bool:
    print("READY", flush=True)
    time.sleep(120)
    raise AssertionError("the process should have been killed")


if __name__ == "__main__":
    schema, session_id, folder, moment = sys.argv[1:]
    script = [sql("SELECT count(*) AS n FROM orders")]
    script.append(hang if moment == "model" else calls(("python_executor", {"code": "result = 5"})))
    settings = get_settings()
    audit = MemoryAuditLog()
    store = ResultStore(Path(folder))
    with open_sessions(settings, schema) as sessions:
        agent = build_agent(
            ScriptedModel(script=script),
            small_model=SmallModel(),
            checkpointer=sessions.saver,
            store=store,
            engine=create_readonly_engine(settings),
            settings=settings,
            retriever=FakeRetriever(),
            as_of=date(2026, 12, 25),
            audit=audit,
            confirm_python=True,
        )
        session = ChatSession(
            agent,
            store=store,
            model_name="scripted",
            approve=hang,
            session_id=session_id,
            audit=audit,
            settings=settings,
        )
        list(session.ask("How many orders?"))
