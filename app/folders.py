"""Each user's own files and results. The agent of one user never sees the folder of another."""

import re
from pathlib import Path

from app.accounts import AccountError, User
from app.config import Settings
from tools.file_reader import SUFFIXES
from tools.store import ResultStore

MAX_NAME = 100


def upload_folder(settings: Settings, user: User) -> Path:
    folder = settings.upload_dir / "users" / user.user_id
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    return folder


def result_store(settings: Settings, user: User) -> ResultStore:
    folder = settings.artifact_dir / "users" / user.user_id
    return ResultStore(folder, ttl_s=settings.artifact_ttl_hours * 3600, max_bytes=500_000_000)


def safe_name(name: str) -> str:
    """The file name with only harmless characters. Raises AccountError if none are left."""
    path = Path(name.replace("\\", "/"))
    stem = re.sub(r"[^\w .()-]+", "_", path.stem).strip(" .")[:MAX_NAME]
    suffix = path.suffix.lower()
    if not stem or suffix not in SUFFIXES:
        raise AccountError(f"Please upload one of these: {', '.join(SUFFIXES)}.")
    return f"{stem}{suffix}"
