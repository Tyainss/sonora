import json
from datetime import UTC, datetime, timedelta

import pytest
from lastfm_export.integrity import WindowReport, WindowResult
from lastfm_export.models import Scrobble

from sonora.data import acquire_lastfm as storage
from sonora.data.locking import writer_lock
from sonora.data.paths import DataPaths
from sonora.data.sync_lastfm import synchronize_user_history


class FakeLastFM:
    username = "Listener"

    def __init__(self, records, *, fail_at=None):
        self.records = records
        self.fail_at = fail_at
        self.calls = []

    def get_user_history_start_unix(self):
        return int(datetime(2024, 1, 1, tzinfo=UTC).timestamp())

    def fetch_recent_tracks_window(self, *, from_unix, to_unix, page_size):
        self.calls.append((from_unix, to_unix))
        if self.fail_at == from_unix:
            raise RuntimeError("interrupted")
        records = sorted(
            [r for r in self.records if from_unix <= r.timestamp_unix <= to_unix],
            key=lambda r: r.timestamp_unix,
            reverse=True,
        )
        return WindowResult(
            records,
            WindowReport(
                from_unix,
                to_unix,
                api_total=len(records),
                materialized_count=len(records),
                page_count=1,
            ),
        )


def event(month, day, track="Song"):
    return Scrobble(
        "Artist", track, None, int(datetime(2024, month, day, tzinfo=UTC).timestamp())
    )


def read(snapshot):
    return [
        json.loads(line)
        for path in snapshot.files
        for line in path.read_text().splitlines()
    ]


@pytest.fixture
def collected(tmp_path):
    paths = DataPaths(tmp_path / "data")
    original = [event(1, 5), event(2, 10), event(2, 25), event(2, 25)]
    snapshot = storage.acquire_user_history(
        lastfm=FakeLastFM(original),
        paths=paths,
        cutoff=datetime(2024, 3, 1, tzinfo=UTC) - timedelta(seconds=1),
    )
    return paths, snapshot, original


def sync(paths, records, **kwargs):
    return synchronize_user_history(
        lastfm=kwargs.pop("lastfm", FakeLastFM(records)),
        paths=paths,
        cutoff=kwargs.pop("cutoff", datetime(2024, 3, 3, tzinfo=UTC)),
        **kwargs,
    )


def test_replaces_recent_interval_and_preserves_older_records_and_duplicates(collected):
    paths, previous, original = collected
    fresh = [event(2, 10, "Edited"), event(2, 25), event(2, 25), event(3, 2)]
    client = FakeLastFM(fresh)
    updated = sync(paths, fresh, lastfm=client)
    assert sorted(read(updated), key=str) == sorted(
        [r.to_record(include_raw=True) for r in [original[0], *fresh]], key=str
    )
    assert len(read(previous)) == 4
    assert updated.user_id == previous.user_id
    assert (
        updated.manifest["last_full_extraction_at"]
        == previous.manifest["last_full_extraction_at"]
    )
    assert (
        updated.manifest["last_successful_sync_at"] == updated.manifest["completed_at"]
    )
    assert min(start for start, _ in client.calls) == int(
        datetime(2024, 2, 1, tzinfo=UTC).timestamp()
    )


def test_failed_sync_keeps_published_history_and_resumes_completed_months(collected):
    paths, previous, original = collected
    february = int(datetime(2024, 2, 1, tzinfo=UTC).timestamp())
    with pytest.raises(RuntimeError):
        sync(paths, original, lastfm=FakeLastFM(original, fail_at=february))
    assert (
        storage.read_user_snapshot("Listener", paths=paths).directory
        == previous.directory
    )
    assert (
        storage.read_user_snapshot("Listener", paths=paths).manifest[
            "last_successful_sync_at"
        ]
        is None
    )
    client = FakeLastFM(original)
    updated = sync(paths, original, lastfm=client, cutoff=None)
    assert client.calls == [
        (february, int(datetime(2024, 3, 1, tzinfo=UTC).timestamp()) - 1)
    ]
    assert updated.manifest["plan"]["to_unix"] == int(
        datetime(2024, 3, 3, tzinfo=UTC).timestamp()
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"overlap_days": 8},
        {"page_size": 100},
        {"cutoff": datetime(2024, 3, 4, tzinfo=UTC)},
    ],
)
def test_resume_rejects_changed_settings(collected, settings):
    paths, _, original = collected
    with pytest.raises(RuntimeError):
        sync(
            paths,
            original,
            lastfm=FakeLastFM(
                original, fail_at=int(datetime(2024, 2, 1, tzinfo=UTC).timestamp())
            ),
        )
    with pytest.raises(ValueError, match="Resume settings"):
        sync(paths, original, **settings)


def test_empty_replacement_removes_recent_records(collected):
    paths, _, original = collected
    updated = sync(paths, [])
    assert read(updated) == [original[0].to_record(include_raw=True)]


def test_publication_failure_preserves_previous_and_can_retry(collected, monkeypatch):
    paths, previous, original = collected
    atomic = storage._atomic_json

    def fail_pointer(path, value):
        if path.name == "current.json":
            raise OSError("disk unavailable")
        atomic(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "_atomic_json", fail_pointer)
        with pytest.raises(OSError):
            sync(paths, original)
    assert (
        storage.read_user_snapshot("Listener", paths=paths).directory
        == previous.directory
    )
    client = FakeLastFM(original)
    assert sync(paths, original, lastfm=client).user_id == previous.user_id
    assert not client.calls


def test_lost_publish_acknowledgement_does_not_start_a_second_sync(
    collected, monkeypatch
):
    paths, _, original = collected
    atomic = storage._atomic_json

    def lose_ack(path, value):
        atomic(path, value)
        if path.name == "current.json":
            raise OSError("lost acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(storage, "_atomic_json", lose_ack)
        with pytest.raises(OSError):
            sync(paths, original)
    completed = storage.read_user_snapshot("Listener", paths=paths)
    client = FakeLastFM(original)
    assert sync(paths, original, lastfm=client).directory == completed.directory
    assert not client.calls


@pytest.mark.parametrize(
    "settings",
    [
        {"overlap_days": 0},
        {"overlap_days": True},
        {"page_size": 0},
        {"cutoff": datetime(2024, 3, 3, tzinfo=UTC).replace(tzinfo=None)},
        {"cutoff": datetime(2024, 2, 1, tzinfo=UTC)},
    ],
)
def test_invalid_sync_settings_preserve_current(collected, settings):
    paths, previous, original = collected
    with pytest.raises(ValueError):
        sync(paths, original, **settings)
    assert (
        storage.read_user_snapshot("Listener", paths=paths).directory
        == previous.directory
    )


def test_requires_completed_full_history(tmp_path):
    with pytest.raises(ValueError, match="full history"):
        sync(DataPaths(tmp_path), [])


def test_concurrent_writer_keeps_lock(collected):
    paths, _, original = collected
    lock = storage._user_directory("Listener", paths) / ".writer.lock"
    with writer_lock(lock):
        before = lock.read_bytes()
        with pytest.raises(FileExistsError):
            sync(paths, original)
        assert lock.read_bytes() == before


def test_repeated_sync_does_not_accumulate_records(collected):
    paths, _, original = collected
    first = sync(paths, original)
    second = sync(paths, original)
    assert read(first) == read(second)
    assert first.user_id == second.user_id
    assert (
        second.manifest["last_full_extraction_at"]
        == first.manifest["last_full_extraction_at"]
    )


def test_batch_continues_after_failed_user_and_returns_failure(monkeypatch, capsys):
    from types import SimpleNamespace

    from sonora.data import sync_lastfm

    monkeypatch.setenv("LASTFM_API_KEY", "private-key")
    monkeypatch.setattr("sys.argv", ["sync_lastfm", "--all"])
    monkeypatch.setattr(sync_lastfm, "load_dotenv", lambda: None)
    monkeypatch.setattr(
        storage,
        "iter_completed_users",
        lambda **_: [
            SimpleNamespace(manifest={"username": "first"}),
            SimpleNamespace(manifest={"username": "second"}),
        ],
    )
    visited = []

    def update(**kwargs):
        username = kwargs["lastfm"].username
        visited.append(username)
        if username == "first":
            raise OSError("private-key")
        return SimpleNamespace(manifest={"record_count": 2})

    monkeypatch.setattr(sync_lastfm, "synchronize_user_history", update)
    with pytest.raises(SystemExit) as caught:
        sync_lastfm.main()
    assert caught.value.code == 1
    assert visited == ["first", "second"]
    assert "private-key" not in capsys.readouterr().out
