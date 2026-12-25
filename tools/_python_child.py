"""Runs one script for python_executor, inside the sandbox container.

Talks to tools/sandbox.py over stdin and stdout. Each message is an 8-byte length, a JSON header
of that length, and then binary data. A single byte before that says that the imports are done.
"""

import base64
import io
import json
import os
import runpy
import shutil
import struct
import sys
import tempfile
import traceback
from pathlib import Path

MAX_FIGURES = 5
MAX_STDOUT_BYTES = 16_000

# Keep the real stdout for the reply. What the script prints goes to a file.
reply_stream = os.fdopen(os.dup(1), "wb")
workdir = Path(tempfile.gettempdir())
if os.path.isdir("/opt/matplotlib"):
    os.environ["MPLCONFIGDIR"] = str(shutil.copytree("/opt/matplotlib", workdir / "matplotlib"))
printed = tempfile.TemporaryFile()  # noqa: SIM115
os.dup2(printed.fileno(), 1)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

normalize_frame = runpy.run_path(str(Path(__file__).with_name("frames.py")))["normalize_frame"]


def user_traceback(error: BaseException) -> str:
    """The traceback without the frames that belong to this file."""
    trace = error.__traceback__
    while trace and trace.tb_frame.f_code.co_filename != "code.py":
        trace = trace.tb_next
    return "".join(traceback.format_exception(type(error), error, trace, chain=False)).strip()


def save_figures() -> list[str]:
    images = []
    for number in plt.get_fignums()[:MAX_FIGURES]:
        buffer = io.BytesIO()
        plt.figure(number).savefig(buffer, format="png", dpi=120, bbox_inches="tight")
        images.append(base64.b64encode(buffer.getvalue()).decode())
    return images


def pack_result(value: object) -> tuple[dict, bytes]:
    if isinstance(value, np.ndarray) and value.ndim in (1, 2) and value.size:
        value = pd.DataFrame(value)
    if isinstance(value, pd.Series):
        value = value.to_frame(name="value" if value.name is None else value.name)
    if isinstance(value, pd.DataFrame):
        return {"kind": "table"}, normalize_frame(value).to_parquet()
    if isinstance(value, np.generic):
        value = value.item()
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError):
        value = str(value)
    return {"kind": "value", "value": value}, b""


def main() -> None:
    reply_stream.write(b"R")
    reply_stream.flush()
    request = sys.stdin.buffer
    prefix = request.read(8)
    if len(prefix) < 8:
        return  # Never used: the app has closed.
    header = json.loads(request.read(struct.unpack(">Q", prefix)[0]))
    datasets = {
        name: pd.read_parquet(io.BytesIO(request.read(size))) for name, size in header["inputs"]
    }
    scope = {"__name__": "__main__", "datasets": datasets, "pd": pd, "np": np}
    table = b""
    try:
        exec(compile(header["code"], "code.py", "exec"), scope)
        output = {"figures": save_figures()}
        if scope.get("result") is not None:
            output["result"], table = pack_result(scope["result"])
    except BaseException as error:  # Includes SystemExit, so that exit() is reported.
        output, table = {"error": user_traceback(error)}, b""
    sys.stdout.flush()
    printed.seek(0)
    output["stdout"] = printed.read(MAX_STDOUT_BYTES).decode("utf-8", errors="replace")
    head = json.dumps(output).encode()
    reply_stream.write(struct.pack(">Q", len(head)) + head + table)
    reply_stream.flush()


main()
