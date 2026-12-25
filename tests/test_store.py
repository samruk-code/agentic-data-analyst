from datetime import date
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from tools.envelope import ErrorType, ToolError, ToolResult
from tools.frames import normalize_frame
from tools.store import Recipe, ResultStore
from tools.validation import preview_rows, size_warnings, visible_rows


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


def error_of(store: ResultStore, result_id: str) -> ErrorType:
    with pytest.raises(ToolError) as caught:
        store.get(result_id)
    return caught.value.error_type


def test_round_trip_is_isolated_from_later_changes(store: ResultStore) -> None:
    result_id = store.put(pd.DataFrame({"a": [1, 2]}))
    changed = store.get(result_id)
    changed.loc[0, "a"] = 99
    assert store.get(result_id)["a"].tolist() == [1, 2]


def test_expired_and_unknown_ids_are_told_apart(tmp_path: Path) -> None:
    clock = Clock()
    store = ResultStore(tmp_path, ttl_s=10, clock=clock)
    result_id = store.put(pd.DataFrame({"a": [1]}))
    clock.now = 9
    store.get(result_id)
    clock.now = 10
    assert error_of(store, result_id) == ErrorType.STALE_REFERENCE
    for unknown in ("res_unknown", "res_000000000000", f"../{tmp_path.name}/{result_id}"):
        assert error_of(store, unknown) == ErrorType.NOT_FOUND


def test_oldest_result_is_dropped_when_full(tmp_path: Path) -> None:
    frame = pd.DataFrame({"a": range(1000)})
    ResultStore(tmp_path / "probe").put(frame)
    size = next((tmp_path / "probe").glob("*.parquet")).stat().st_size
    clock = Clock()
    store = ResultStore(tmp_path / "small", max_bytes=int(size * 2.5), clock=clock)
    ids = []
    for clock.now in (1.0, 2.0, 3.0):
        ids.append(store.put(frame))
    first, second, third = ids
    assert error_of(store, first) == ErrorType.STALE_REFERENCE
    assert len(store.get(second)) == len(store.get(third)) == 1000


def test_oversized_result_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ToolError):
        ResultStore(tmp_path, max_frame_bytes=100).put(pd.DataFrame({"a": range(1000)}))


def test_results_survive_a_restart_until_their_session_is_gone(tmp_path: Path) -> None:
    clock = Clock()
    result_id = ResultStore(tmp_path, clock=clock).put(pd.DataFrame({"a": [1]}))
    store = ResultStore(tmp_path, ttl_s=10, clock=clock)
    assert store.get(result_id)["a"].tolist() == [1]
    image_id = store.put_image(b"png")
    assert store.get_image(image_id) == b"png"
    assert store.get_image("../secret") is None
    (tmp_path / "notes.txt").write_text("not ours")
    clock.now = 20
    store.clean_up(recipe_age_s=100)
    assert store.get_image(image_id) is None
    assert error_of(store, result_id) == ErrorType.STALE_REFERENCE
    clock.now = 100
    store.clean_up(recipe_age_s=100)
    assert error_of(store, result_id) == ErrorType.NOT_FOUND
    assert [path.name for path in tmp_path.iterdir()] == ["notes.txt"]


def test_expired_results_are_rebuilt_only_for_safe_tools(tmp_path: Path) -> None:
    clock = Clock()
    store = ResultStore(tmp_path, ttl_s=10, clock=clock)
    store.rebuild_with("sql_query_runner", lambda args: pd.DataFrame({"a": [args["n"]]}))
    safe = store.put(pd.DataFrame({"a": [7]}), Recipe("sql_query_runner", {"n": 7}))
    code = store.put(pd.DataFrame({"a": [1]}), Recipe("python_executor", {"code": "result = 1"}))
    clock.now = 10
    warnings: list[str] = []
    assert store.get(safe, warnings)["a"].tolist() == [7]
    assert store.get(safe, warnings)["a"].tolist() == [7]
    assert len(warnings) == 1
    with pytest.raises(ToolError) as caught:
        store.get(code)
    assert caught.value.error_type == ErrorType.STALE_REFERENCE
    assert "result = 1" in caught.value.suggestion


def test_normalized_types_survive_parquet(tmp_path) -> None:
    frame = normalize_frame(
        pd.DataFrame(
            {
                "money": [Decimal("1.50"), None],
                "day": [date(2026, 1, 2), None],
                "mixed": [1, "x"],
                "nested": [{"a": 1}, None],
                "flag": pd.Series([True, None], dtype=object),
            }
        )
    )
    assert frame["money"].iloc[0] == 1.5
    assert frame["day"].iloc[0] == pd.Timestamp("2026-01-02")
    assert frame["mixed"].tolist() == ["1", "x"]
    assert frame["nested"].iloc[0] == '{"a": 1}'
    assert frame["nested"].isna().tolist() == [False, True]
    frame.to_parquet(tmp_path / "frame.parquet")


def test_column_names_become_unique_strings() -> None:
    frame = pd.DataFrame([[1, 2, 3, 4]], columns=["a", "a", "a_2", 7])
    assert normalize_frame(frame).columns.tolist() == ["a", "a_3", "a_2", "7"]


def test_group_keys_are_kept_and_filtered_index_is_not() -> None:
    frame = pd.DataFrame({"k": ["x", "x", "y"], "v": [1, 2, 3]})
    grouped = normalize_frame(frame.groupby("k").agg({"v": ["sum", "max"]}))
    assert grouped.columns.tolist() == ["k", "v_sum", "v_max"]
    filtered = normalize_frame(frame[frame["v"] > 1])
    assert filtered.columns.tolist() == ["k", "v"]
    assert filtered.index.tolist() == [0, 1]


def test_preview_is_json_safe_and_cut() -> None:
    frame = pd.DataFrame({"text": ["x" * 5000], "bad": [float("inf")]})
    row = preview_rows(frame, 3)[0]
    assert len(row["text"]) < 300
    assert row["bad"] is None
    wide = pd.DataFrame([range(80)], columns=[str(i) for i in range(80)])
    assert len(preview_rows(wide, 1)[0]) == 50
    assert "80 columns" in size_warnings(wide)[0]


def test_model_output_leaves_out_images() -> None:
    result = ToolResult.ok({}, {"a": 1}, figures=["img_1"])
    assert "img_1" not in result.for_model()
    assert '"figure_count": 1' in result.for_model()


def test_short_results_are_shown_whole_and_long_ones_say_what_is_missing() -> None:
    assert len(visible_rows(pd.DataFrame({"a": range(30)}))["rows"]) == 30
    for frame in (pd.DataFrame({"a": range(31)}), pd.DataFrame({"a": ["x" * 300] * 30})):
        shown = visible_rows(frame)
        assert len(shown["preview"]) == 3
        assert f"3 of {len(frame)} rows" in shown["preview_note"]
