"""Stores DataFrames and images on disk, so that tools and sessions can share them by ID.

Each frame has a small JSON recipe next to it: the tool call that produced it. The recipe
outlives the data, so an expired ID can be told apart from one that never existed, and
results of read-only tools can be produced again.
"""

import json
import os
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

import pandas as pd

from tools.envelope import ErrorType, ToolError
from tools.frames import normalize_frame

MAX_FRAME_BYTES = 500_000_000

# IDs come from the model and become file names, so nothing else is ever looked up.
_RESULT_ID = re.compile(r"res_[0-9a-f]{12}")
_IMAGE_ID = re.compile(r"img_[0-9a-f]{12}")
_DATA_FILE = re.compile(r"(res_[0-9a-f]{12}\.parquet|img_[0-9a-f]{12}\.png)")
_RECIPE_FILE = re.compile(r"res_[0-9a-f]{12}\.json")


@dataclass(frozen=True)
class Recipe:
    """The tool call that produced a result."""

    tool: str
    args: dict[str, Any] = field(default_factory=dict)


Rebuild = Callable[[dict[str, Any]], pd.DataFrame]


class ResultStore:
    """Keeps files until their TTL passes or space runs out, oldest first."""

    def __init__(
        self,
        folder: Path,
        *,
        ttl_s: float = 24 * 3600,
        max_bytes: int = 2_000_000_000,
        max_frame_bytes: int = MAX_FRAME_BYTES,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._folder = folder
        self._ttl_s = ttl_s
        self._max_bytes = max_bytes
        self._max_frame_bytes = max_frame_bytes
        self._clock = clock
        self._lock = Lock()
        self._rebuilders: dict[str, Rebuild] = {}
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)

    def rebuild_with(self, tool: str, rebuild: Rebuild) -> None:
        """Let expired results of a tool be produced again. Only for tools safe to re-run."""
        self._rebuilders[tool] = rebuild

    def put(self, frame: pd.DataFrame, recipe: Recipe | None = None) -> str:
        result_id = f"res_{uuid.uuid4().hex[:12]}"
        self._write_frame(result_id, frame, recipe)
        return result_id

    def get(self, result_id: str, warnings: list[str] | None = None) -> pd.DataFrame:
        """Load a frame, producing it again if it expired. Doing so adds to warnings."""
        if _RESULT_ID.fullmatch(result_id):
            with self._lock:
                self._drop_expired()
            try:
                return pd.read_parquet(self._folder / f"{result_id}.parquet")
            except FileNotFoundError:
                pass
            if recipe := self._recipe(result_id):
                return self._restore(result_id, recipe, warnings)
        raise ToolError(
            ErrorType.NOT_FOUND,
            f"There is no result {result_id!r}.",
            "Use a result_id exactly as an earlier tool call returned it.",
        )

    def put_image(self, png: bytes) -> str:
        image_id = f"img_{uuid.uuid4().hex[:12]}"
        self._write(f"{image_id}.png", lambda path: path.write_bytes(png))
        return image_id

    def get_image(self, image_id: str) -> bytes | None:
        """The PNG, or None if it is gone."""
        if not _IMAGE_ID.fullmatch(image_id):
            return None
        try:
            return (self._folder / f"{image_id}.png").read_bytes()
        except FileNotFoundError:
            return None

    def clean_up(self, recipe_age_s: float) -> None:
        """Delete expired data, and recipes that are older than the sessions that use them."""
        with self._lock:
            self._drop_expired()
            limit = self._clock() - recipe_age_s
            for path in self._folder.iterdir():
                if (
                    _RECIPE_FILE.fullmatch(path.name)
                    and not path.with_suffix(".parquet").exists()
                    and path.stat().st_mtime <= limit
                ):
                    path.unlink(missing_ok=True)

    def _write_frame(self, result_id: str, frame: pd.DataFrame, recipe: Recipe | None) -> None:
        frame = normalize_frame(frame)
        size = int(frame.memory_usage(deep=True).sum())
        if size > self._max_frame_bytes:
            raise ToolError(
                ErrorType.INVALID_INPUT,
                f"The result is too large to store ({size:,} bytes).",
                "Aggregate or filter the data, or select fewer columns.",
            )
        recipe = recipe or Recipe("")
        # The recipe goes first, so that data without one can never be seen.
        content = json.dumps({"tool": recipe.tool, "args": recipe.args})
        self._write(f"{result_id}.json", lambda path: path.write_text(content, encoding="utf-8"))
        self._write(f"{result_id}.parquet", frame.to_parquet)

    def _write(self, name: str, write: Callable[[Path], object]) -> None:
        """Write under a temporary name first, so that a crash never leaves half a file."""
        target = self._folder / name
        temporary = self._folder / f".{name}.{uuid.uuid4().hex}.tmp"
        try:
            write(temporary)
            now = self._clock()
            os.utime(temporary, (now, now))
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        with self._lock:
            self._drop_expired()
            self._make_room(keep=name)

    def _recipe(self, result_id: str) -> Recipe | None:
        try:
            return Recipe(**json.loads((self._folder / f"{result_id}.json").read_text("utf-8")))
        except FileNotFoundError:
            return None

    def _restore(self, result_id: str, recipe: Recipe, warnings: list[str] | None) -> pd.DataFrame:
        rebuild = self._rebuilders.get(recipe.tool)
        if rebuild is None:
            suggestion = "Re-run the tool call that produced it and use the new result_id."
            if recipe.args:
                suggestion += f" It was {recipe.tool} with {json.dumps(recipe.args)}"
            raise ToolError(
                ErrorType.STALE_REFERENCE, f"Result {result_id!r} has expired.", suggestion
            )
        try:
            self._write_frame(result_id, rebuild(recipe.args), recipe)
        except ToolError as error:
            raise ToolError(
                error.error_type,
                f"Result {result_id!r} has expired and could not be produced again: "
                f"{error.message}",
                error.suggestion,
            ) from error
        if warnings is not None:
            warnings.append(
                f"Result {result_id} had expired and was produced again. If the source data has "
                "changed since, its numbers differ from those quoted earlier."
            )
        return pd.read_parquet(self._folder / f"{result_id}.parquet")

    def _data_files(self) -> list[tuple[float, int, Path]]:
        """(modified, size, path) of every frame and image, oldest first."""
        files = []
        for path in self._folder.iterdir():
            if _DATA_FILE.fullmatch(path.name):
                try:
                    stat = path.stat()
                except FileNotFoundError:  # Another process dropped it.
                    continue
                files.append((stat.st_mtime, stat.st_size, path))
        return sorted(files)

    def _drop_expired(self) -> None:
        limit = self._clock() - self._ttl_s
        for modified, _, path in self._data_files():
            if modified <= limit:
                path.unlink(missing_ok=True)

    def _make_room(self, keep: str) -> None:
        files = self._data_files()
        total = sum(size for _, size, _ in files)
        for _, size, path in files:
            if total <= self._max_bytes:
                return
            if path.name != keep:
                path.unlink(missing_ok=True)
                total -= size
