"""Metrics, comparison, and the regression gate.

uv run python -m eval.report RUN.json [OTHER.json …]   compares saved runs as a Markdown table
"""

import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any

BASELINE_FILE = Path(__file__).with_name("baseline.json")
Run = dict[str, Any]  # What eval.run saves: "about" the run, and "results" per attempt.


def load_run(path: Path) -> Run:
    return json.loads(path.read_text(encoding="utf-8"))


def finished(run: Run) -> list[dict[str, Any]]:
    return [result for result in run["results"] if not result["error"]]


def metrics(run: Run) -> dict[str, float | None]:
    done = finished(run)
    if not done:
        return {}
    queries = sum(r["sql_queries"] for r in done)
    data = [r["data_ok"] for r in done if r["data_ok"] is not None]
    judged = [r["judge_score"] for r in done if r.get("judge_score") is not None]
    costs = [r["cost_usd"] for r in done if r["cost_usd"] is not None]
    return {
        "Task completion": mean(r["passed"] for r in done),
        "Correct answer": mean(r["answer_ok"] for r in done),
        "Tool accuracy": mean(r["tools_ok"] for r in done),
        "Correct data retrieved": mean(data) if data else None,
        "Queries with invented names": (
            sum(r["unknown_names"] for r in done) / queries if queries else None
        ),
        "Explanation, judged (1-5)": mean(judged) if judged else None,
        "Tokens per task": mean(r["input_tokens"] + r["output_tokens"] for r in done),
        "Cost per task (USD)": mean(costs) if costs else None,
    }


def show(name: str, value: float | None) -> str:
    if value is None:
        return "n/a"
    if "USD" in name:
        return f"${value:.4f}"
    if "Tokens" in name:
        return f"{value:,.0f}"
    return f"{value:.1f}" if "judged" in name else f"{value:.1%}"


def compare(runs: dict[str, Run]) -> str:
    columns = {name: metrics(run) for name, run in runs.items()}
    rows = [f"| Metric | {' | '.join(columns)} |", f"|---|{'---|' * len(columns)}"]
    for name in dict.fromkeys(name for column in columns.values() for name in column):
        cells = [show(name, column.get(name)) for column in columns.values()]
        rows.append(f"| {name} | {' | '.join(cells)} |")
    counts = [f"{len(finished(run))} of {len(run['results'])}" for run in runs.values()]
    return "\n".join([*rows, f"| Finished runs | {' | '.join(counts)} |"])


def attempts(run: Run) -> dict[str, list[bool]]:
    """Whether each finished attempt passed, per case."""
    found: dict[str, list[bool]] = {}
    for result in finished(run):
        found.setdefault(result["case_id"], []).append(result["passed"])
    return found


def protected_cases(baseline: Run) -> set[str]:
    """Cases that passed every time. Those that already come and go cannot show a regression."""
    return {case_id for case_id, passed in attempts(baseline).items() if all(passed)}


def regressions(run: Run, protected: set[str], must_pass: set[str]) -> list[str]:
    """Protected cases that failed most of their attempts, and must-pass cases that failed one."""
    return [
        case_id
        for case_id, passed in attempts(run).items()
        if (case_id in must_pass and not all(passed))
        or (case_id in protected and 2 * passed.count(False) > len(passed))
    ]


def main() -> int:
    paths = [Path(argument) for argument in sys.argv[1:]] or [BASELINE_FILE]
    print(compare({path.stem: load_run(path) for path in paths}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
