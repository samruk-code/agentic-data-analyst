import json
from pathlib import Path

import pandas as pd
import pytest

from tools import file_reader
from tools.envelope import ErrorType, ToolResult
from tools.store import ResultStore

FRAME = pd.DataFrame({"city": ["Oslo", "Lima"], "sales": [10, 20], "ratio": [0.5, None]})


@pytest.fixture
def uploads(tmp_path: Path) -> Path:
    folder = tmp_path / "uploads"
    folder.mkdir()
    return folder


def read(name: str, uploads: Path, store: ResultStore, sheet: str | None = None) -> ToolResult:
    return file_reader.read_file(name, upload_dir=uploads, store=store, sheet=sheet)


@pytest.mark.parametrize("suffix", ["csv", "tsv", "parquet", "json", "jsonl", "xlsx"])
def test_every_format_gives_the_same_table(suffix: str, uploads: Path, store: ResultStore) -> None:
    path = uploads / f"data.{suffix}"
    match suffix:
        case "csv":
            FRAME.to_csv(path, index=False)
        case "tsv":
            FRAME.to_csv(path, index=False, sep="\t")
        case "parquet":
            FRAME.to_parquet(path)
        case "json":
            FRAME.to_json(path, orient="records")
        case "jsonl":
            FRAME.to_json(path, orient="records", lines=True)
        case "xlsx":
            FRAME.to_excel(path, index=False)
    result = read(path.name, uploads, store)
    assert result.success, result.error_message
    pd.testing.assert_frame_equal(store.get(result.data["result_id"]), FRAME, check_dtype=False)
    assert [column["nulls"] for column in result.data["columns"]] == [0, 0, 1]


def test_type_inference_does_not_lose_information(uploads: Path, store: ResultStore) -> None:
    (uploads / "data.csv").write_text(
        "zip,region,amount,day,active\n00123,NA,NA,2026-01-05,true\n04567,EU,1.5,2026-02-06,false\n"
    )
    frame = store.get(read("data.csv", uploads, store).data["result_id"])
    assert frame["zip"].tolist() == ["00123", "04567"]
    assert frame["region"].tolist() == ["NA", "EU"]
    assert frame["amount"].isna().tolist() == [True, False]
    assert frame["amount"].dtype == "float64"
    assert frame["day"].iloc[0] == pd.Timestamp("2026-01-05")
    assert frame["active"].tolist() == [True, False]


def test_semicolons_and_latin1(uploads: Path, store: ResultStore) -> None:
    (uploads / "data.csv").write_bytes("name;n\nJosé;1\n".encode("latin-1"))
    result = read("data.csv", uploads, store)
    assert result.data["preview"] == [{"name": "José", "n": 1}]
    assert "Latin-1" in result.warnings[0]


def test_preview_stops_at_50_rows(uploads: Path, store: ResultStore) -> None:
    pd.DataFrame({"n": range(200)}).to_csv(uploads / "data.csv", index=False)
    result = read("data.csv", uploads, store)
    assert result.data["row_count"] == 200
    assert len(result.data["preview"]) == 50


def test_nested_json_is_flattened(uploads: Path, store: ResultStore) -> None:
    (uploads / "data.json").write_text(json.dumps([{"id": 1, "user": {"name": "Ana"}}]))
    assert read("data.json", uploads, store).data["preview"] == [{"id": 1, "user.name": "Ana"}]


def test_excel_sheets(uploads: Path, store: ResultStore) -> None:
    with pd.ExcelWriter(uploads / "book.xlsx") as writer:
        FRAME.to_excel(writer, sheet_name="First", index=False)
        FRAME.head(1).to_excel(writer, sheet_name="Second", index=False)
    assert "Second" in read("book.xlsx", uploads, store).warnings[0]
    assert read("book.xlsx", uploads, store, "Second").data["row_count"] == 1
    missing = read("book.xlsx", uploads, store, "Third")
    assert missing.error_type == ErrorType.NOT_FOUND
    assert "First, Second" in missing.suggestion


def test_files_outside_the_upload_folder_are_unreachable(uploads: Path, store: ResultStore) -> None:
    secret = uploads.parent / "secret.csv"
    secret.write_text("key\nabc\n")
    (uploads / "link.csv").symlink_to(secret)
    for name in ["../secret.csv", str(secret), "link.csv", "missing.csv", ".", "a\x00.csv"]:
        assert read(name, uploads, store).error_type == ErrorType.NOT_FOUND, name


def test_bad_files_fail_cleanly(
    uploads: Path, store: ResultStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    (uploads / "notes.txt").write_text("hello")
    (uploads / "empty.csv").write_text("")
    for suffix in ["parquet", "json", "xlsx"]:
        (uploads / f"bad.{suffix}").write_text("not really")
    for name in ["notes.txt", "empty.csv", "bad.parquet", "bad.json", "bad.xlsx"]:
        assert read(name, uploads, store).error_type == ErrorType.INVALID_INPUT, name
    monkeypatch.setattr(file_reader, "MAX_FILE_BYTES", 3)
    assert "larger" in read("bad.json", uploads, store).error_message
