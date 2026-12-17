"""File adapter tests (Phase 3 Step 4). Synthetic files in tmp_path only."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from idem.ingestion.file_adapter import FileAdapter
from idem.ingestion.interfaces import SourceAdapter

BASE_TIME = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def make_clock(times: list[datetime]) -> Callable[[], datetime]:
    iterator: Iterator[datetime] = iter(times)

    def clock() -> datetime:
        return next(iterator)

    return clock


def write_files(folder: Path) -> dict[str, bytes]:
    contents = {"b.txt": b"synthetic-b", "a.bin": b"synthetic-a", "c.dat": b"synthetic-c"}
    for name, payload in contents.items():
        (folder / name).write_bytes(payload)
    return contents


def test_file_adapter_uses_base_time_interval_sorted_order_and_injected_clock(
    tmp_path: Path,
) -> None:
    contents = write_files(tmp_path)
    # File mtimes must not affect capture timestamps.
    old = datetime(2030, 5, 6, 7, 8, 9, tzinfo=UTC).timestamp()
    os.utime(tmp_path / "b.txt", (old, old))

    ingested = [
        datetime(2026, 12, 17, 12, 0, 0, tzinfo=UTC),
        datetime(2026, 12, 17, 12, 0, 1, tzinfo=UTC),
        datetime(2026, 12, 17, 12, 0, 2, tzinfo=UTC),
    ]
    adapter = FileAdapter(
        tmp_path,
        source_id="file-source-01",
        source_type="file",
        base_time=BASE_TIME,
        interval_s=2.5,
        source_clock_offset_s=1.5,
        clock=make_clock(ingested),
    )
    assert isinstance(adapter, SourceAdapter)
    items = list(adapter.iter_items())

    assert [item.payload for item in items] == [contents[name] for name in sorted(contents)]
    assert [item.frame_ref for item in items] == sorted(contents)
    assert [item.timestamp for item in items] == [
        BASE_TIME,
        BASE_TIME + timedelta(seconds=2.5),
        BASE_TIME + timedelta(seconds=5.0),
    ]
    assert [item.ingested_at for item in items] == ingested
    assert all(item.source_id == "file-source-01" for item in items)
    assert all(item.source_type == "file" for item in items)
    assert all(item.source_clock_offset_s == 1.5 for item in items)
    assert [item.observation_id for item in items] == [
        "file-source-01:000000",
        "file-source-01:000001",
        "file-source-01:000002",
    ]


def test_file_adapter_default_clock_is_current_utc_and_never_used_for_timestamp(
    tmp_path: Path,
) -> None:
    (tmp_path / "only.bin").write_bytes(b"synthetic-only")
    before = datetime.now(UTC)
    adapter = FileAdapter(tmp_path, source_id="file-source-02", base_time=BASE_TIME, interval_s=1)
    items = list(adapter.iter_items())
    after = datetime.now(UTC)

    assert len(items) == 1
    assert items[0].timestamp == BASE_TIME
    assert items[0].ingested_at.tzinfo is not None
    assert before <= items[0].ingested_at <= after


def test_file_adapter_reads_subfolders_as_nothing_and_empty_folder_yields_nothing(
    tmp_path: Path,
) -> None:
    (tmp_path / "subdir").mkdir()
    adapter = FileAdapter(tmp_path, source_id="file-source-03", base_time=BASE_TIME, interval_s=1)
    assert list(adapter.iter_items()) == []


def test_file_adapter_missing_or_invalid_folder_raises_os_error(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    adapter = FileAdapter(missing, source_id="file-source-04", base_time=BASE_TIME, interval_s=1)
    with pytest.raises(FileNotFoundError):
        list(adapter.iter_items())

    not_dir = tmp_path / "not-a-dir.bin"
    not_dir.write_bytes(b"synthetic")
    adapter = FileAdapter(not_dir, source_id="file-source-04", base_time=BASE_TIME, interval_s=1)
    with pytest.raises(NotADirectoryError):
        list(adapter.iter_items())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"source_id": ""},
        {"source_id": "   "},
        {"source_type": "camera"},
        {"base_time": datetime(2026, 1, 2, 3, 4, 5)},
        {"base_time": "2026-01-02T03:04:05+00:00"},
        {"interval_s": float("nan")},
        {"interval_s": float("inf")},
        {"interval_s": -1.0},
        {"source_clock_offset_s": float("nan")},
        {"source_clock_offset_s": float("inf")},
    ],
    ids=[
        "empty-source-id",
        "blank-source-id",
        "non-file-source-type",
        "naive-base-time",
        "string-base-time",
        "nan-interval",
        "inf-interval",
        "negative-interval",
        "nan-offset",
        "inf-offset",
    ],
)
def test_file_adapter_rejects_invalid_configuration(tmp_path: Path, kwargs: dict) -> None:
    values = {
        "source_id": "file-source-05",
        "base_time": BASE_TIME,
        "interval_s": 1.0,
    }
    values.update(kwargs)
    with pytest.raises(ValueError):
        FileAdapter(tmp_path, **values)
