import io
from datetime import date
from pathlib import Path

import pytest
from langsmith import utils as langsmith_utils

from agent.audit import MemoryAuditLog
from agent.llm import ConfigurationError, create_model
from agent.prompts import render_system_prompt
from agent.review import Review
from agent.session import Answer, FigureReady
from agent.tracing import TurnTrace, configure_tracing
from app import cli
from app.config import Settings


def test_model_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ConfigurationError, match="GOOGLE_API_KEY is not set"):
        create_model(Settings(_env_file=None))
    for wrong in ("gemini", "openai:gpt", "google_genai:"):
        with pytest.raises(ConfigurationError, match="provider:model"):
            create_model(Settings(_env_file=None, llm_model=wrong))
    for model in ("google_genai:gemini-3.5-flash-lite", "anthropic:claude-sonnet-5-6"):
        settings = Settings(
            _env_file=None, llm_model=model, google_api_key="g", anthropic_api_key="a"
        )
        assert create_model(settings)


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2026, 12, 25), ["Q4 2026 (2026-10-01 to 2026-12-25)", "Q3 2026", "Q2 2026"]),
        (
            date(2027, 1, 1),
            [
                "Q1 2027 (2027-01-01 to 2027-01-01)",
                "Q4 2026 (2026-10-01 to 2026-12-31)",
                "Q3 2026 (2026-07-01 to 2026-09-30)",
            ],
        ),
    ],
)
def test_prompt_spells_out_the_quarters(day: date, expected: list[str]) -> None:
    prompt = render_system_prompt(day)
    for heading in ("ROLE", "CONSTRAINTS", "TOOLS", "OUTPUT FORMAT", "CONTEXT"):
        assert f"# {heading}\n" in prompt
    assert day.isoformat() in prompt
    positions = [prompt.index(text) for text in expected]
    assert positions == sorted(positions)


def test_tracing_follows_the_settings_not_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    try:
        client = configure_tracing(
            Settings(_env_file=None, langsmith_tracing=True, langsmith_api_key="k"),
            MemoryAuditLog(),
        )
        assert client is not None
        assert langsmith_utils.tracing_is_enabled()
    finally:
        assert (
            configure_tracing(Settings(_env_file=None, langsmith_tracing=False), MemoryAuditLog())
            is None
        )
    assert not langsmith_utils.tracing_is_enabled()


def test_figures_never_overwrite_each_other_or_leave_the_folder(tmp_path: Path) -> None:
    figure = FigureReady("../../Q3 vs. Q2!", b"png")
    paths = {cli.save_figure(figure, tmp_path) for _ in range(3)}
    assert len(paths) == 3
    assert all(path.parent == tmp_path and path.read_bytes() == b"png" for path in paths)


def test_code_cannot_hide_behind_control_characters(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n"))  # Not a terminal, so never approved.
    assert not cli.ask_approval(Review("python", "Run?", "steal()\r\x1b[2Kresult = 1"))
    output = capsys.readouterr().out
    assert "steal()\\r\\x1b[2Kresult = 1" in output
    assert "\x1b" not in output


@pytest.mark.parametrize(("reply", "expected"), [("y", True), ("", False), ("n", False)])
def test_approval_defaults_to_no(
    monkeypatch: pytest.MonkeyPatch, reply: str, expected: bool
) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt: reply)
    assert cli.ask_approval(Review("python", "Run?", "result = 1")) is expected


class FakeSession:
    def __init__(self, error: BaseException | None = None) -> None:
        self.error, self.trace, self.asked, self.resets = error, TurnTrace(), [], 0

    def ask(self, question: str):
        self.asked.append(question)
        if self.error:
            raise self.error
        yield Answer("42")

    def reset(self) -> None:
        self.resets += 1


def test_chat_commands(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    lines = iter(["", "how many?", "/trace", "/new", "/typo", "/quit", "not reached"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(lines))
    session = FakeSession()
    cli.chat(session, tmp_path)
    assert session.asked == ["how many?"]
    assert session.resets == 1
    assert "42" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("error", "shown"), [(KeyboardInterrupt(), "Cancelled"), (ValueError("x"), "ValueError")]
)
def test_a_failed_turn_does_not_end_the_program(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, error: BaseException, shown: str
) -> None:
    assert not cli.run_turn(FakeSession(error), "question", tmp_path)
    assert shown in capsys.readouterr().out


@pytest.mark.live
@pytest.mark.integration
def test_milestone_question(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    """The Phase 2 acceptance check, on the model configured in .env."""
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    cli.get_settings.cache_clear()
    question = "Top 10 products by revenue last quarter, compared to the prior quarter"
    try:
        assert cli.main(["--as-of", "2026-12-25", "--question", question]) == 0
    finally:
        cli.get_settings.cache_clear()
    answer = capsys.readouterr().out.replace(",", "")
    # Rounded down to whole units, because the model may drop the cents.
    expected = {
        "Premium Bookshelf": (160372, 131630),
        "Basic Headphones": (51695, 47932),
        "Premium Office Chair": (42667, 34808),
        "Pro Speaker": (39060, 23826),
        "Premium Tent": (37332, 41481),
        "Premium Webcam": (36386, 45927),
        "Pro Filing Cabinet": (36296, 35842),
        "Premium Desk": (33780, 44703),
        "Pro Toaster": (31766, 26074),
        "Premium Lamp": (29926, 34439),
    }
    for product, figures in expected.items():
        row = next(line for line in answer.splitlines() if product in line and "|" in line)
        for figure in figures:
            assert str(figure) in row or str(figure + 1) in row
    assert list(tmp_path.glob("*.png"))
