"""File adapter tests (Phase 3 Step 4). Synthetic files in tmp_path only."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from idem.common.observation import ObservationRecord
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


def test_file_adapter_skips_hidden_system_empty_and_records_reasons(tmp_path: Path) -> None:
    contents = {"b.txt": b"synthetic-b", "a.bin": b"synthetic-a"}
    for name, payload in contents.items():
        (tmp_path / name).write_bytes(payload)
    (tmp_path / ".hidden.bin").write_bytes(b"synthetic-hidden")
    # Mixed case proves the match is case-insensitive without relying on a
    # case-sensitive filesystem (Windows cannot hold both casings at once).
    for name in ("Thumbs.db", "DESKTOP.INI"):
        (tmp_path / name).write_bytes(b"synthetic-system")
    (tmp_path / "empty.bin").write_bytes(b"")
    (tmp_path / "subdir").mkdir()
    (tmp_path / "subdir" / "nested.bin").write_bytes(b"synthetic-nested")

    adapter = FileAdapter(tmp_path, source_id="file-source-06", base_time=BASE_TIME, interval_s=1)
    assert adapter.skipped == ()
    items = list(adapter.iter_items())
    assert [item.frame_ref for item in items] == ["a.bin", "b.txt"]
    assert [item.payload for item in items] == [contents["a.bin"], contents["b.txt"]]
    expected = sorted(
        [
            (".hidden.bin", "hidden"),
            ("DESKTOP.INI", "system_file"),
            ("Thumbs.db", "system_file"),
            ("empty.bin", "empty"),
        ]
    )
    assert adapter.skipped == tuple(expected)
    assert all(isinstance(entry, tuple) and len(entry) == 2 for entry in adapter.skipped)
    with pytest.raises(AttributeError):
        adapter.skipped = ()  # type: ignore[misc]


class _FakeSymlinkEntry:
    def __init__(self, name: str) -> None:
        self.name = name

    def is_symlink(self) -> bool:
        return True

    def is_dir(self) -> bool:
        return False

    def is_file(self) -> bool:
        return True

    def stat(self) -> object:
        raise AssertionError("symlink entry must not be stat-ed")

    def read_bytes(self) -> bytes:
        raise AssertionError("symlink entry must not be read")


def test_file_adapter_skips_entries_reported_as_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = _FakeSymlinkEntry("link.bin")
    monkeypatch.setattr(Path, "iterdir", lambda self: iter([entry]))
    adapter = FileAdapter(tmp_path, source_id="file-source-07", base_time=BASE_TIME, interval_s=1)
    assert list(adapter.iter_items()) == []
    assert adapter.skipped == (("link.bin", "symlink"),)


def test_file_adapter_skips_real_symlink(tmp_path: Path) -> None:
    target = tmp_path / "target.bin"
    target.write_bytes(b"synthetic-target")
    link = tmp_path / "link.bin"
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is not permitted on this platform")
    adapter = FileAdapter(tmp_path, source_id="file-source-08", base_time=BASE_TIME, interval_s=1)
    items = list(adapter.iter_items())
    assert [item.frame_ref for item in items] == ["target.bin"]
    assert adapter.skipped == (("link.bin", "symlink"),)


def test_file_adapter_sorts_by_plain_filename_regardless_of_creation_and_mtime(
    tmp_path: Path,
) -> None:
    expected = sorted(["frame2.bin", "a.bin", "frame10.bin", "B.bin"])
    assert expected == ["B.bin", "a.bin", "frame10.bin", "frame2.bin"]
    # Reverse-alphabetical creation order.
    for name in ["frame2.bin", "frame10.bin", "a.bin", "B.bin"]:
        (tmp_path / name).write_bytes(b"synthetic-" + name.encode())
    # File mtimes opposite to name order: first sorted name gets the newest mtime.
    base_epoch = datetime(2031, 1, 1, tzinfo=UTC).timestamp()
    for rank, name in enumerate(expected):
        stamp = base_epoch + (len(expected) - rank) * 1000
        os.utime(tmp_path / name, (stamp, stamp))

    adapter = FileAdapter(tmp_path, source_id="file-source-09", base_time=BASE_TIME, interval_s=1)
    items = list(adapter.iter_items())
    assert [item.frame_ref for item in items] == expected
    assert [item.payload for item in items] == [b"synthetic-" + name.encode() for name in expected]
    refs = [item.frame_ref for item in items]
    assert refs.index("frame10.bin") < refs.index("frame2.bin")
    assert adapter.skipped == ()


@pytest.mark.parametrize(
    "bad_source_id",
    ["bad id", "bad/id", "bad\\id", "bad\nid", "föö", "a" * 129, "a" * 122],
    ids=[
        "space",
        "slash",
        "backslash",
        "newline",
        "unicode",
        "schema-too-long",
        "no-room-for-suffix",
    ],
)
def test_file_adapter_rejects_schema_invalid_or_too_long_source_id(
    tmp_path: Path, bad_source_id: str
) -> None:
    with pytest.raises(ValueError):
        FileAdapter(tmp_path, source_id=bad_source_id, base_time=BASE_TIME, interval_s=1)


def test_file_adapter_accepts_121_char_source_id_and_128_char_observation_id(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.bin").write_bytes(b"synthetic-a")
    source_id = "s" * 121
    adapter = FileAdapter(tmp_path, source_id=source_id, base_time=BASE_TIME, interval_s=1)
    items = list(adapter.iter_items())
    assert len(items) == 1
    assert items[0].observation_id == source_id + ":000000"
    assert len(items[0].observation_id) == 128


def test_every_file_adapter_item_builds_a_valid_observation_record(tmp_path: Path) -> None:
    (tmp_path / "frame01.bin").write_bytes(b"synthetic-one")
    (tmp_path / "frame02.bin").write_bytes(b"synthetic-two")
    adapter = FileAdapter(tmp_path, source_id="file-source-10", base_time=BASE_TIME, interval_s=1.0)
    items = list(adapter.iter_items())
    assert len(items) == 2
    for item in items:
        record = ObservationRecord.model_validate(
            {
                "schema_version": "0.1.1",
                "observation_id": item.observation_id,
                "source_id": item.source_id,
                "source_type": item.source_type,
                "timestamp": item.timestamp,
                "source_clock_offset_s": item.source_clock_offset_s,
                "ingested_at": item.ingested_at,
                "frame_ref": item.frame_ref,
                "quality": {"state": "usable", "score": 0.5},
                "model_version": "stub-0.0.0",
                "provenance": {
                    "adapter": "file",
                    "is_stub": True,
                    "data_origin": "development",
                },
            }
        )
        assert record.observation_id == item.observation_id
        assert record.source_id == item.source_id
        assert record.source_type == item.source_type
