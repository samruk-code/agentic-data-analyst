import time

import pandas as pd

from tests.fakes import UnsafeLocalSandbox
from tools.envelope import ErrorType, ToolResult
from tools.python_executor import execute_python
from tools.store import ResultStore


def run(code: str, store: ResultStore, **options: object) -> ToolResult:
    return execute_python(code, store=store, sandbox=UnsafeLocalSandbox(), **options)


def test_table_in_table_out(store: ResultStore) -> None:
    source = store.put(pd.DataFrame({"k": ["a", "a", "b"], "v": [1, 2, 5]}))
    code = f"result = datasets['{source}'].groupby('k')['v'].sum()\nprint('done')"
    result = run(code, store, result_ids=[source])
    assert result.success, result.error_message
    assert result.data["stdout"] == "done\n"
    assert result.data["result"]["rows"] == [{"k": "a", "v": 3}, {"k": "b", "v": 5}]
    assert len(store.get(result.data["result"]["result_id"])) == 2


def test_scientific_libraries_and_plain_values(store: ResultStore) -> None:
    code = """
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
x = np.arange(10)
model = LinearRegression().fit(x.reshape(-1, 1), 2 * x)
result = {"r": round(float(stats.pearsonr(x, 2 * x)[0]), 6), "slope": round(model.coef_[0], 6)}
"""
    result = run(code, store)
    assert result.success, result.error_message
    assert result.data["result"] == {"r": 1.0, "slope": 2.0}


def test_figures_are_returned_as_png(store: ResultStore) -> None:
    code = "import matplotlib.pyplot as plt\nplt.plot([1, 2])\nplt.figure()\nplt.plot([3])"
    result = run(code, store)
    assert len(result.figures) == 2
    assert store.get_image(result.figures[0]).startswith(b"\x89PNG")


def test_endless_loop_is_stopped(store: ResultStore) -> None:
    start = time.monotonic()
    assert run("while True: pass", store, timeout_s=1).error_type == ErrorType.TIMEOUT
    assert time.monotonic() - start < 15


def test_errors_show_the_line_in_the_code(store: ResultStore) -> None:
    result = run("print('before')\nvalue = 1 / 0", store)
    assert result.error_type == ErrorType.EXECUTION_ERROR
    assert "line 2" in result.error_message
    assert "ZeroDivisionError" in result.error_message
    assert "_python_child" not in result.error_message
    assert result.data["stdout"] == "before\n"


def test_unlisted_dataset_gets_a_useful_hint(store: ResultStore) -> None:
    result = run("datasets['res_abc']", store)
    assert "result_ids" in result.suggestion


def test_exit_and_crash_are_reported(store: ResultStore) -> None:
    assert "SystemExit" in run("exit(0)", store).error_message
    crash = run("import os\nos._exit(3)", store)
    assert crash.error_type == ErrorType.EXECUTION_ERROR
    assert "exit code 3" in crash.error_message


def test_long_output_is_cut_and_silence_is_flagged(store: ResultStore) -> None:
    result = run("print('x' * 100_000)", store)
    assert len(result.data["stdout"]) < 4_100
    assert "no output" in run("x = 1", store).warnings[0]


def test_bad_input_fails_before_a_process_starts(store: ResultStore) -> None:
    assert run("def (", store).error_type == ErrorType.INVALID_INPUT
    unknown = run("pass", store, result_ids=["res_unknown"])
    assert unknown.error_type == ErrorType.NOT_FOUND
