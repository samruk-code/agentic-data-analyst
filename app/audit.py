"""Replays a session from the audit log: uv run python -m app.audit SESSION_ID"""

import argparse
import json
import sys
from collections.abc import Mapping
from typing import Any

from agent.audit import AuditUnavailable, PostgresAuditLog
from app.config import get_settings
from tools.validation import truncate

MAX_TEXT = 400


def describe(event: Mapping[str, Any]) -> str:
    """One event as a line, with its inputs and output below it."""
    head = f"{event['at']:%Y-%m-%d %H:%M:%S}  {event['event']}"
    if event["tool"]:
        head += f"  {event['tool']}"
    if event["error_type"]:
        head += f"  failed: {event['error_type']}"
    if event["latency_ms"] is not None:
        head += f"  {event['latency_ms']:,} ms"
    if event["row_count"] is not None:
        head += f"  {event['row_count']:,} rows"
    if event["input_tokens"] is not None:
        head += f"  {event['input_tokens']:,} tokens in, {event['output_tokens']:,} out"
    lines = [head]
    if event["inputs"]:
        lines.append(f"    in:  {_one_line(json.dumps(event['inputs'], ensure_ascii=False))}")
    if event["output"]:
        lines.append(f"    out: {_one_line(event['output'])}")
    return "\n".join(lines)


def _one_line(value: str) -> str:
    text = " ".join(value.split())
    return truncate("".join(char if char.isprintable() else "?" for char in text), MAX_TEXT)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="app.audit", description="Show what a session did.")
    parser.add_argument("session_id")
    args = parser.parse_args(argv)
    audit = PostgresAuditLog(get_settings())
    try:
        events = audit.events(args.session_id)
        usage = audit.usage(args.session_id)
    except AuditUnavailable as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        audit.close()
    if not events:
        print("There is no such session in the audit log.", file=sys.stderr)
        return 1
    for event in events:
        print(describe(event))
    print(f"\n{usage.tool_calls} tool calls, {usage.rows:,} rows, {usage.tokens:,} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
