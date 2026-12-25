"""The sandbox itself. What code cannot do inside it is tested in test_redteam.py."""

import subprocess
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest

from tools import sandbox as sandbox_module
from tools.envelope import ErrorType
from tools.python_executor import execute_python
from tools.sandbox import IMAGE_NAME, Sandbox, build_image, image_exists
from tools.store import ResultStore


@pytest.fixture(scope="module")
def sandbox() -> Iterator[Sandbox]:
    if not image_exists():
        build_image()
    sandbox = Sandbox()
    yield sandbox
    sandbox.close()


def containers() -> set[str]:
    command = ["docker", "ps", "--all", "--format={{.Names}}", f"--filter=label={IMAGE_NAME}"]
    return set(subprocess.run(command, capture_output=True, text=True).stdout.split())


@pytest.mark.integration
def test_tables_and_figures_pass_through(sandbox: Sandbox, store: ResultStore) -> None:
    source = store.put(pd.DataFrame({"k": ["a", "a", "b"], "v": [1, 2, 5]}))
    code = (
        "import matplotlib.pyplot as plt\n"
        f"df = datasets['{source}']\nplt.plot(df.v)\nprint('hi')\n"
        "result = df.groupby('k')['v'].sum()"
    )
    result = execute_python(code, store=store, sandbox=sandbox, result_ids=[source])
    assert result.success, result.error_message
    assert result.data["stdout"] == "hi\n"
    assert result.data["result"]["rows"] == [{"k": "a", "v": 3}, {"k": "b", "v": 5}]
    assert store.get_image(result.figures[0]).startswith(b"\x89PNG")


@pytest.mark.integration
def test_nothing_is_kept_between_runs(sandbox: Sandbox, store: ResultStore) -> None:
    code = "from pathlib import Path\np = Path('/tmp/mark')\nresult = p.exists()\np.write_text('x')"
    for _ in range(2):
        result = execute_python(code, store=store, sandbox=sandbox)
        assert result.data["result"] is False


@pytest.mark.integration
def test_no_container_is_left_behind(store: ResultStore) -> None:
    sandbox = Sandbox()
    names: list[str] = []
    command = sandbox.command
    sandbox.command = lambda name: names.append(name) or command(name)
    result = execute_python("while True: pass", store=store, sandbox=sandbox, timeout_s=1)
    assert result.error_type == ErrorType.TIMEOUT
    sandbox.close()  # While the next container is still starting.
    assert len(names) == 2
    assert not containers() & set(names)


@pytest.mark.integration
def test_a_flood_of_output_is_cut_off(
    sandbox: Sandbox, store: ResultStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sandbox_module, "MAX_REPLY_BYTES", 1_000_000)
    code = (
        "import os\nwhile True:\n  for fd in range(3, 9):\n    try: os.write(fd, b'x' * 65536)\n"
        "    except OSError: pass"
    )
    result = execute_python(code, store=store, sandbox=sandbox, timeout_s=20)
    assert "too large" in result.error_message


def test_a_table_with_too_many_rows_is_refused(store: ResultStore) -> None:
    from tests.fakes import UnsafeLocalSandbox

    code = "result = pd.DataFrame({'x': np.zeros(1_000_001, dtype='int8')})"
    result = execute_python(code, store=store, sandbox=UnsafeLocalSandbox())
    assert "more than 1,000,000 rows" in result.error_message


def test_python_is_off_without_a_sandbox(store: ResultStore) -> None:
    result = execute_python("result = 1", store=store, sandbox=None)
    assert "switched off" in result.error_message


def test_the_libraries_match_the_lock_file() -> None:
    folder = Path(sandbox_module._INFRA)
    command = ["uv", "export", "--frozen", "--only-group", "sandbox", "--no-annotate"]
    exported = subprocess.run([*command, "--no-header"], capture_output=True, text=True)
    assert exported.stdout == (folder / "requirements.txt").read_text()
