"""Runs Python in throwaway Docker containers without network, files, or subprocesses.

Data goes in through stdin and comes back through stdout. No folder is shared with the container,
so code cannot plant a link that makes the app open one of the user's files.

Everything that comes back is untrusted: the code can write anything it likes to the reply.
"""

import contextlib
import hashlib
import io
import json
import shutil
import struct
import subprocess
import tarfile
import uuid
from collections.abc import Mapping
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any

from tools.envelope import ErrorType, ToolError

IMAGE_NAME = "data-analysis-agent-sandbox"
START_TIMEOUT_S = 60.0
STOP_TIMEOUT_S = 20.0
BUILD_TIMEOUT_S = 1_800
MAX_REPLY_BYTES = 150_000_000
MAX_HEADER_BYTES = 20_000_000

_INFRA = Path(__file__).parents[1] / "infra" / "sandbox"
_SECCOMP = _INFRA / "seccomp.json"
_CONTEXT = [
    _INFRA / "Dockerfile",
    _INFRA / "requirements.txt",
    Path(__file__).with_name("_python_child.py"),
    Path(__file__).with_name("frames.py"),
]

LIMITS = [
    "--network=none",
    "--read-only",
    # The only writable place. It is in memory and counts towards the limit.
    "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=128m",
    "--memory=1g",
    "--memory-swap=1g",
    "--cpus=1",
    "--pids-limit=64",
    "--ulimit=nofile=256:256",
    "--ulimit=core=0",
    "--cap-drop=ALL",
    "--security-opt=no-new-privileges",
    f"--security-opt=seccomp={_SECCOMP}",
    "--ipc=none",
    "--user=65534:65534",
    "--hostname=sandbox",
    "--log-driver=none",
]


class SandboxUnavailable(Exception):
    """Docker is missing, not running, or cannot build the image. The message is for the user."""


def _docker(*args: str, timeout: float = 20, **options: Any) -> subprocess.CompletedProcess:
    if shutil.which("docker") is None:
        raise SandboxUnavailable("Docker is not installed.")
    try:
        return subprocess.run(["docker", *args], capture_output=True, timeout=timeout, **options)
    except subprocess.TimeoutExpired:
        raise SandboxUnavailable(f"docker {args[0]} did not finish in time.") from None


def image_tag() -> str:
    """Changes with every file in the image, so an outdated image is never used."""
    digest = hashlib.sha256()
    for path in _CONTEXT:
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return f"{IMAGE_NAME}:{digest.hexdigest()[:12]}"


def image_exists() -> bool:
    result = _docker("image", "inspect", image_tag())
    if result.returncode and b"No such image" not in result.stderr:
        raise SandboxUnavailable("Docker is not running.")
    return result.returncode == 0


def build_image() -> None:
    context = io.BytesIO()
    with tarfile.open(fileobj=context, mode="w") as archive:
        for path in _CONTEXT:
            content = path.read_bytes()
            entry = tarfile.TarInfo(path.name)
            entry.size, entry.mode = len(content), 0o644
            archive.addfile(entry, io.BytesIO(content))
    result = _docker(
        "build", "--tag", image_tag(), "-", input=context.getvalue(), timeout=BUILD_TIMEOUT_S
    )
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip()[-500:]
        raise SandboxUnavailable(f"The sandbox image could not be built. {detail}")


class _Worker:
    """One container, used once. It starts early, because importing pandas takes a while."""

    def __init__(self, command: list[str], name: str) -> None:
        self._name = name
        self._ready, self._finished = Event(), Event()
        self._reply, self._errors = bytearray(), bytearray()
        # A session of its own, so that Ctrl+C reaches only the app, which then cleans up.
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        for target in (self._read_reply, self._read_errors):
            Thread(target=target, daemon=True).start()

    def _read_reply(self) -> None:
        try:
            if self.process.stdout.read(1) == b"R":
                self._ready.set()
            while chunk := self.process.stdout.read1(65_536):
                if len(self._reply) <= MAX_REPLY_BYTES:
                    self._reply += chunk
                else:
                    # Read on without keeping it: Docker cannot stop a container that waits
                    # for its output to be taken.
                    self._finished.set()
        except (OSError, ValueError):
            pass  # Closed by kill().
        self._finished.set()
        self._ready.set()

    def _read_errors(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            while chunk := self.process.stderr.read1(4_096):
                self._errors = (self._errors + chunk)[-4_096:]

    def run(self, request: bytes, timeout_s: float) -> tuple[bytes, int]:
        """The reply and the exit code. The time limit starts when the container is ready."""
        if not self._ready.wait(START_TIMEOUT_S) or self._finished.is_set():
            detail = self._errors.decode(errors="replace").strip()[-300:]
            raise ToolError(
                ErrorType.EXECUTION_ERROR,
                f"The Python sandbox did not start. {detail}".strip(),
                "This is not a problem with the code. Use SQL, or tell the user.",
            )
        Thread(target=self._send, args=(request,), daemon=True).start()
        if not self._finished.wait(timeout_s):
            raise ToolError(
                ErrorType.TIMEOUT,
                f"The code ran for more than {timeout_s:g} seconds and was stopped.",
                "Look for an endless loop, or aggregate the data in SQL first.",
            )
        if len(self._reply) > MAX_REPLY_BYTES:
            raise ToolError(
                ErrorType.EXECUTION_ERROR,
                "The result is too large to return.",
                "Aggregate or filter the data, and draw fewer figures.",
            )
        return bytes(self._reply), self.process.wait(10)

    def _send(self, request: bytes) -> None:
        with contextlib.suppress(OSError, ValueError):
            self.process.stdin.write(request)
            self.process.stdin.close()

    def kill(self) -> None:
        """End the container. Killing only the docker command could leave it behind."""
        if self._ready.is_set() and self.process.poll() is None:
            with contextlib.suppress(SandboxUnavailable):
                self._stop_container()
        else:
            # Still starting, so it cannot be killed yet. Without input it ends on its own.
            with contextlib.suppress(OSError, ValueError):
                self.process.stdin.close()
        try:
            self.process.wait(STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def _stop_container(self) -> None:
        _docker("kill", self._name)


class Sandbox:
    """Keeps one container warm. Each container runs one script and is then removed."""

    worker = _Worker

    def __init__(self) -> None:
        self._spare: _Worker | None = None
        self._lock = Lock()
        self._closed = False

    def command(self, name: str) -> list[str]:
        return [
            "docker", "run", "--rm", "--interactive", "--pull=never", f"--name={name}",
            f"--label={IMAGE_NAME}", *LIMITS, image_tag(),
        ]  # fmt: skip

    def _start(self) -> _Worker:
        name = f"{IMAGE_NAME}-{uuid.uuid4().hex[:12]}"
        return self.worker(self.command(name), name)

    def warm(self) -> None:
        with self._lock:
            if self._spare is None and not self._closed:
                self._spare = self._start()

    def run(self, code: str, inputs: Mapping[str, bytes], timeout_s: float) -> tuple[bytes, int]:
        with self._lock:
            worker, self._spare = self._spare, None
        if worker is None or worker.process.poll() is not None:
            worker = self._start()
        header = {"code": code, "inputs": [[name, len(data)] for name, data in inputs.items()]}
        head = json.dumps(header).encode()
        request = b"".join([struct.pack(">Q", len(head)), head, *inputs.values()])
        try:
            return worker.run(request, timeout_s)
        finally:
            worker.kill()
            self.warm()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            worker, self._spare = self._spare, None
        if worker:
            worker.kill()


def parse_reply(reply: bytes) -> tuple[dict[str, Any], bytes] | None:
    """The header and the table of a reply, or None if it is not a valid one."""
    if len(reply) < 8:
        return None
    size = struct.unpack(">Q", reply[:8])[0]
    if size > min(MAX_HEADER_BYTES, len(reply) - 8):
        return None
    try:
        header = json.loads(reply[8 : 8 + size])
    except (ValueError, RecursionError):
        return None
    return (header, reply[8 + size :]) if isinstance(header, dict) else None
