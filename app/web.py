"""Starts the API, a worker, and the web page together: uv run python -m app.web"""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from app.config import get_settings

PAGE = Path(__file__).with_name("ui.py")


def commands(workers: int, port: int) -> list[list[str]]:
    api = urlsplit(get_settings().api_url)
    python = sys.executable
    # Only on this computer. Put a proxy with HTTPS in front to open it to others.
    server = f"--host 127.0.0.1 --port {api.port or 8000} --no-access-log"
    page = (
        f"--server.address 127.0.0.1 --server.port {port} --server.headless true "
        "--server.maxUploadSize 50 --browser.gatherUsageStats false "
        "--client.toolbarMode minimal --client.showErrorDetails none"
    )
    return [
        [python, "-m", "uvicorn", "app.api:create_app", "--factory", *server.split()],
        *[[python, "-m", "app.worker"]] * workers,
        [python, "-m", "streamlit", "run", str(PAGE), *page.split()],
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="app.web", description="Start the web app.")
    parser.add_argument("--workers", type=int, default=1, help="questions answered at once")
    parser.add_argument("--port", type=int, default=8501, help="port of the web page")
    args = parser.parse_args(argv)
    env = {**os.environ, "API_URL": get_settings().api_url}
    # Otherwise a plain kill would end only this process, and leave the others running.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    processes = [
        subprocess.Popen(command, env=env) for command in commands(args.workers, args.port)
    ]
    print(f"\nOpen http://127.0.0.1:{args.port}    Ctrl+C stops everything.\n", flush=True)
    try:
        # They belong together: if one ends, so do the others.
        while all(process.poll() is None for process in processes):
            time.sleep(0.5)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            try:
                process.wait(15)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    sys.exit(main())
