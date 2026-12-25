"""Runs the agent on the golden dataset: uv run python -m eval.run --help"""

import argparse
import json
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import langsmith
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from agent.audit import MemoryAuditLog
from agent.checkpoints import create_serializer
from agent.core import build_agent
from agent.llm import ConfigurationError, create_model
from agent.middleware import is_failure, is_transient
from agent.prompts import PROMPT_VERSION
from agent.session import Answer, ChatSession
from agent.tracing import configure_tracing
from agent.turns import current_turn
from app.config import Settings, get_settings
from app.db import create_personal_engine, create_readonly_engine
from eval.report import (
    BASELINE_FILE,
    attempts,
    compare,
    load_run,
    protected_cases,
    regressions,
)
from eval.scoring import Outcome, ToolCall, score
from eval.snapshot import Case, current_state, load_cases, load_expected
from tools.envelope import ToolResult
from tools.sandbox import Sandbox, build_image, image_exists
from tools.schema_index import open_schema_index
from tools.store import ResultStore

AS_OF = date(2026, 12, 25)
FILES = Path(__file__).with_name("files")
# USD per million input and output tokens, at list price. The free tier costs nothing.
PRICES = {"google_genai:gemini-3.5-flash-lite": (0.30, 2.50)}
MAX_BROKEN_IN_A_ROW = 3
PASSED, REGRESSED, INCONCLUSIVE = 0, 1, 2


class Grade(BaseModel):
    reason: str = Field(description="One sentence")
    score: int = Field(ge=1, le=5)


class Runner:
    """Runs and scores cases. Several threads may use it."""

    def __init__(
        self,
        agent: CompiledStateGraph,
        *,
        store: ResultStore,
        settings: Settings,
        audit: MemoryAuditLog,
        prompt_version: str = PROMPT_VERSION,
        judge: BaseChatModel | None = None,
    ) -> None:
        self._agent = agent
        self._store = store
        self._settings = settings
        self._audit = audit
        self._prompt_version = prompt_version
        self._judge = judge
        self._broken_in_a_row = 0

    def run(self, case: Case) -> dict[str, Any]:
        if self._broken_in_a_row >= MAX_BROKEN_IN_A_ROW:
            outcome = Outcome(case.id, error="skipped: the model is not available")
        else:
            outcome = self._ask(case)
            self._broken_in_a_row = self._broken_in_a_row + 1 if outcome.error else 0
        grade = self._grade(case, outcome) if self._judge and not outcome.error else None
        result = score(case, outcome)
        return {
            **asdict(result),
            "passed": result.passed and not outcome.error,
            "error": outcome.error,
            "answer": outcome.answer,
            "calls": [{"name": c.name, "ok": c.ok, "error": c.error} for c in outcome.calls],
            "seconds": round(outcome.seconds, 1),
            "input_tokens": outcome.input_tokens,
            "output_tokens": outcome.output_tokens,
            "cost_usd": self._cost(outcome),
            "judge_score": grade.score if grade else None,
            "judge_reason": grade.reason if grade else None,
        }

    def _ask(self, case: Case) -> Outcome:
        session = ChatSession(
            self._agent,
            store=self._store,
            model_name=self._settings.llm_model,
            approve=lambda review: case.approve and review.kind == "personal_data",
            audit=self._audit,
            settings=self._settings,
            prompt_version=self._prompt_version,
        )
        outcome = Outcome(case.id)
        try:
            for question in case.before:
                list(session.ask(question))
            started = time.monotonic()
            for event in session.ask(case.question):
                if isinstance(event, Answer):
                    outcome.answer = event.text
            outcome.seconds = time.monotonic() - started
        except Exception as error:
            if not is_transient(error):
                raise  # A bug or a wrong key. Scoring on would hide it.
            outcome.error = f"{type(error).__name__}: {error}"[:300]
        for message in current_turn(session.history) if session.history else []:
            if isinstance(message, ToolMessage):
                outcome.calls.append(_tool_call(message))
        usage = self._audit.usage(session.session_id)
        outcome.input_tokens, outcome.output_tokens = usage.input_tokens, usage.output_tokens
        return outcome

    def _grade(self, case: Case, outcome: Outcome) -> Grade | None:
        reference = json.dumps(case.expected) if case.expected else "No figure: see the question."
        request = (
            f"# QUESTION\n{case.question}\n\n# REFERENCE VALUES\n{reference}\n\n"
            f"# ANSWER TO GRADE\n{outcome.answer}"
        )
        prompt = Path(__file__).with_name("judge.md").read_text(encoding="utf-8")
        messages = [SystemMessage(prompt), HumanMessage(request)]
        judge = self._judge.with_structured_output(Grade)
        for wait_s in (20, 60, None):
            try:
                return judge.invoke(messages, config={"run_name": "judge"})
            except Exception as error:  # The judge is extra. The case is scored without it.
                if wait_s is None or not is_transient(error):
                    print(f"  No grade for {case.id}: {type(error).__name__}", file=sys.stderr)
                    return None
                time.sleep(wait_s)
        return None

    def _cost(self, outcome: Outcome) -> float | None:
        settings = self._settings
        price = (
            PRICES.get(settings.llm_model) if settings.small_model == settings.llm_model else None
        )
        if settings.price_input_per_mtok or settings.price_output_per_mtok:
            price = settings.price_input_per_mtok, settings.price_output_per_mtok
        if price is None:
            return None
        return (outcome.input_tokens * price[0] + outcome.output_tokens * price[1]) / 1e6


def _tool_call(message: ToolMessage) -> ToolCall:
    error = None
    if is_failure(message):
        artifact = message.artifact
        if isinstance(artifact, dict):
            artifact = ToolResult.model_validate(artifact)
        error = artifact.error_message if isinstance(artifact, ToolResult) else message.text
    return ToolCall(message.name or "", error is None, error, message.text)


@contextmanager
def open_runner(args: argparse.Namespace, settings: Settings) -> Iterator[Runner]:
    """The agent as the chat builds it, but with nothing kept: no sessions, results, or log."""
    model = create_model(settings)
    small_model = create_model(settings, settings.small_model)
    judge = create_model(settings, args.judge_model) if args.judge else None
    limiter = InMemoryRateLimiter(requests_per_second=args.rpm / 60, max_bucket_size=1)
    for each in (model, small_model, judge):
        if each is not None:
            each.rate_limiter = limiter
    audit = MemoryAuditLog()
    if not image_exists():
        build_image()
    engine, personal_engine = create_readonly_engine(settings), create_personal_engine(settings)
    sandbox = Sandbox()
    args.client = configure_tracing(
        settings.model_copy(update={"langsmith_tracing": args.langsmith}), audit
    )
    try:
        with tempfile.TemporaryDirectory() as folder, open_schema_index(settings) as index:
            index.refresh(engine)
            store = ResultStore(Path(folder))
            agent = build_agent(
                model,
                small_model=small_model,
                checkpointer=InMemorySaver(serde=create_serializer()),
                store=store,
                engine=engine,
                settings=settings,
                retriever=index,
                as_of=AS_OF,
                audit=audit,
                sandbox=sandbox,
                personal_engine=personal_engine,
                prompt_version=args.prompt,
            )
            yield Runner(
                agent,
                store=store,
                settings=settings,
                audit=audit,
                prompt_version=args.prompt,
                judge=judge,
            )
    finally:
        sandbox.close()
        engine.dispose()
        personal_engine.dispose()
        if args.client:
            args.client.flush()


def run_locally(runner: Runner, cases: list[Case], workers: int, add: Any) -> None:
    with ThreadPoolExecutor(workers) as pool:
        # list() passes on what a worker raised.
        list(pool.map(lambda case: add(runner.run(case)), cases))


def upload_dataset(client: langsmith.Client, cases: list[Case]) -> str:
    """Store the cases in LangSmith once per version. Returns the name of the dataset."""
    examples = [
        {
            "inputs": {"case_id": case.id, "before": case.before, "question": case.question},
            # Personal data stays here.
            "outputs": {"expected": None if case.approve else case.expected, "says": case.says},
            "metadata": {"critical": case.critical},
        }
        for case in cases
    ]
    version = sha256(json.dumps(examples).encode()).hexdigest()[:8]
    name = f"golden-{load_expected()['snapshot']}-{version}"
    if not client.has_dataset(dataset_name=name):
        dataset = client.create_dataset(name, description="Golden questions with frozen answers")
        client.create_examples(dataset_id=dataset.id, examples=examples)
    return name


def run_in_langsmith(
    runner: Runner, cases: list[Case], args: argparse.Namespace, settings: Settings, add: Any
) -> None:
    """The same runs as a LangSmith experiment, with the full traces."""
    by_id = {case.id: case for case in cases}

    def target(inputs: dict[str, Any]) -> dict[str, Any]:
        result = runner.run(by_id[inputs["case_id"]])
        add(result)
        return result

    def scores(outputs: dict[str, Any]) -> dict[str, Any]:
        names = ["passed", "answer_ok", "tools_ok", "data_ok", "judge_score", "cost_usd"]
        return {
            "results": [
                {"key": name, "score": outputs[name]}
                for name in names
                if not outputs["error"] and outputs[name] is not None
            ]
        }

    # Always the whole dataset, so that partial and resumed runs can be compared with full ones.
    dataset = upload_dataset(args.client, load_cases())
    examples = {
        example.inputs["case_id"]: example
        for example in args.client.list_examples(dataset_name=dataset)
    }
    langsmith.evaluate(
        target,
        data=[examples[case.id] for case in cases],  # In this order: see main().
        evaluators=[scores],
        client=args.client,
        experiment_prefix=args.prompt,
        metadata={"prompt_version": args.prompt, "model": settings.llm_model},
        max_concurrency=args.workers,
    )


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="eval.run", description="Evaluate the agent.")
    parser.add_argument("--critical", action="store_true", help="only the regression suite")
    parser.add_argument("--case", action="append", default=[], help="only this case (repeatable)")
    parser.add_argument("--repeat", type=int, default=1, help="how often to run each case")
    parser.add_argument("--prompt", default=PROMPT_VERSION, help="system prompt version")
    parser.add_argument("--judge", action="store_true", help="also grade the explanations")
    parser.add_argument("--judge-model", help="provider:model, by default LLM_MODEL")
    parser.add_argument("--langsmith", action="store_true", help="store the run in LangSmith")
    parser.add_argument(
        "--rpm",
        type=float,
        default=13,
        help="model calls per minute, at most (Gemini's free tier allows 15)",
    )
    parser.add_argument("--workers", type=int, default=3, help="cases to run at the same time")
    parser.add_argument("--gate", action="store_true", help="fail if worse than the baseline")
    parser.add_argument("--output", type=Path, help="where to save the run")
    parser.add_argument(
        "--resume", action="store_true", help="keep the finished cases of --output, run the rest"
    )
    args = parser.parse_args(argv)
    if args.resume and not args.output:
        parser.error("--resume needs --output")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings().model_copy(update={"upload_dir": FILES})
    if current_state() != load_expected():
        print("The database does not match the golden dataset.", file=sys.stderr)
        return INCONCLUSIVE
    cases = [
        case
        for case in load_cases()
        if (case.critical or not args.critical) and (not args.case or case.id in args.case)
    ]
    # Approved personal data hides all later traces, so those cases come last.
    cases.sort(key=lambda case: case.approve)
    path = args.output or settings.output_dir / "eval" / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    run: dict[str, Any] = {
        "about": {
            "model": settings.llm_model,
            "judge": (args.judge_model or settings.llm_model) if args.judge else None,
            "prompt": args.prompt,
            "snapshot": load_expected()["snapshot"],
            "date": f"{datetime.now(UTC):%Y-%m-%d}",
        },
        "results": [],
    }
    if args.resume and path.exists():
        earlier = load_run(path)
        for key in ("model", "prompt", "snapshot"):
            if earlier["about"][key] != run["about"][key]:
                print(f"{path} was made with another {key}.", file=sys.stderr)
                return INCONCLUSIVE
        run["results"] = [result for result in earlier["results"] if not result["error"]]
    lock = threading.Lock()

    def add(result: dict[str, Any]) -> None:
        with lock:
            run["results"].append(result)
            text = json.dumps(run, indent=1, ensure_ascii=False)
            path.write_text(text + "\n", encoding="utf-8")
            state = "error" if result["error"] else "ok" if result["passed"] else "FAILED"
            detail = result["error"] or "; ".join(result["problems"])
            print(f"{state:<6} {result['case_id']:<24} {detail}"[:200], flush=True)

    baseline = load_run(BASELINE_FILE) if args.gate else None
    must_pass = {case.id for case in cases if case.must_pass}
    try:
        with open_runner(args, settings) as runner:
            for number in range(1, args.repeat + 1):
                done = attempts(run)
                todo = [case for case in cases if len(done.get(case.id, [])) < number]
                if args.langsmith and todo:
                    run_in_langsmith(runner, todo, args, settings, add)
                else:
                    run_locally(runner, todo, args.workers, add)
            if baseline:
                # One failure may be chance: two more attempts decide.
                failed = regressions(run, protected_cases(baseline), must_pass)
                again = [case for case in cases if case.id in failed and not case.must_pass]
                run_locally(runner, again * 2, args.workers, add)
    except ConfigurationError as error:
        print(error, file=sys.stderr)
        return INCONCLUSIVE

    print(f"\n{compare({args.prompt: run})}\n\nSaved: {path}")
    if baseline and (failed := regressions(run, protected_cases(baseline), must_pass)):
        print(f"Worse than the baseline: {', '.join(failed)}")
        return REGRESSED
    if missing := {case.id for case in cases} - set(attempts(run)):
        print(f"Not finished: {', '.join(sorted(missing))}. Try again with --resume.")
        return INCONCLUSIVE
    return PASSED


if __name__ == "__main__":
    sys.exit(main())
