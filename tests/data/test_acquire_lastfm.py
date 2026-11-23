import json
from datetime import UTC, datetime, timedelta

import pytest
from lastfm_export.integrity import WindowReport, WindowResult
from lastfm_export.models import Scrobble

from sonora.data import acquire_lastfm as acquisition
from sonora.data.locking import writer_lock
from sonora.data.paths import DataPaths


def _unix(year, month, day):
    return int(datetime(year, month, day, tzinfo=UTC).timestamp())


def test_cli_progress_prints_utc_timestamp(monkeypatch, capsys):
    monkeypatch.setattr(acquisition, "_now", lambda: "2026-11-22T21:00:00+00:00")
    acquisition._print_progress("[Listener] Saved 5 scrobbles")
    assert (
        capsys.readouterr().out
        == "2026-11-22 21:00:00 UTC | [Listener] Saved 5 scrobbles\n"
    )


@pytest.mark.parametrize("persistent", [False, True])
def test_atomic_checkpoint_retries_windows_access_conflicts(
    tmp_path, monkeypatch, persistent
):
    path = tmp_path / "state.json"
    acquisition._atomic_json(path, {"version": 1})
    replace = acquisition.os.replace
    calls = []

    def conflict(source, target):
        calls.append(target)
        if persistent or len(calls) < 3:
            error = PermissionError("Windows file access conflict")
            error.winerror = 5
            raise error
        replace(source, target)

    monkeypatch.setattr(acquisition.os, "replace", conflict)
    monkeypatch.setattr(acquisition.time, "sleep", lambda _: None)
    if persistent:
        with pytest.raises(PermissionError):
            acquisition._atomic_json(path, {"version": 2})
        assert json.loads(path.read_text()) == {"version": 1}
        assert len(calls) == 6
    else:
        acquisition._atomic_json(path, {"version": 2})
        assert json.loads(path.read_text()) == {"version": 2}
        assert len(calls) == 3
    assert not list(tmp_path.glob("*.tmp"))


class FakeLastFM:
    def __init__(
        self, records, start, *, username="Listener", fail_at=None, bad_months=False
    ):
        self.username = username
        self.records = records
        self.start = start
        self.calls = []
        self.start_calls = 0
        self.fail_at = fail_at
        self.bad_months = bad_months

    def get_user_history_start_unix(self):
        self.start_calls += 1
        return self.start

    def fetch_recent_tracks_window(self, *, from_unix, to_unix, page_size):
        self.calls.append((from_unix, to_unix))
        if from_unix == self.fail_at:
            raise RuntimeError("interrupted; private-api-key must not be logged")
        records = [
            record
            for record in self.records
            if from_unix <= record.timestamp_unix <= to_unix
        ]
        report = WindowReport(
            from_unix,
            to_unix,
            api_total=len(records),
            materialized_count=len(records),
            page_count=1,
        )
        if self.bad_months and to_unix - from_unix >= 86_400:
            report.violations.append("simulated monthly mismatch")
        return WindowResult(records, report)


@pytest.fixture
def history(tmp_path):
    lower, upper = _unix(2024, 1, 31), _unix(2024, 2, 4) - 1

    def record(timestamp):
        return Scrobble(
            "A", "Song", None, timestamp, raw={"artist": {"#text": "A", "mbid": ""}}
        )

    records = [
        record(upper),
        record(upper),
        record(_unix(2024, 2, 2)),
        record(_unix(2024, 2, 1)),
        record(lower),
    ]
    return (
        DataPaths(tmp_path / "data"),
        records,
        lower,
        datetime.fromtimestamp(upper, UTC),
    )


def _collect(history, client=None, **kwargs):
    paths, records, lower, cutoff = history
    return acquisition.acquire_user_history(
        lastfm=client or FakeLastFM(records, lower),
        paths=paths,
        cutoff=kwargs.pop("cutoff", cutoff),
        **kwargs,
    )


def test_history_logs_identify_user_running_total_and_completion(history):
    messages = []
    snapshot = _collect(history, notify=messages.append)
    saved = [m for m in messages if "Saved " in m]
    assert len(saved) == 2
    assert all(m.startswith("[Listener] Saved ") for m in saved)
    assert all("UTC" in m and "saved total for user" in m for m in saved)
    assert "5 saved total for user" in saved[-1]
    assert messages[-1] == "[Listener] History extraction complete | 5 scrobbles"
    assert snapshot.manifest["record_count"] == 5


def test_verification_logs_identify_user_and_failure_reason(history):
    _, records, lower, _ = history
    messages = []
    _collect(
        history, FakeLastFM(records, lower, bad_months=True), notify=messages.append
    )
    failures = [m for m in messages if "Verification failed" in m]
    assert failures
    assert all(
        m.startswith("[Listener]") and "UTC" in m and "simulated monthly mismatch" in m
        for m in failures
    )


def _user_directory(paths):
    return next(paths.raw_lastfm_users_dir.iterdir())


def _records(snapshot):
    return [
        json.loads(line)
        for path in snapshot.files
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def test_full_acquisition_preserves_occurrences_and_reuses_case_insensitive_identity(
    history,
):
    paths, records, lower, cutoff = history
    client = FakeLastFM(records, lower)
    first = _collect(history, client)
    assert first.is_full_history
    assert first.manifest["record_count"] == 5
    assert first.manifest["plan"]["to_unix"] == int(cutoff.timestamp())
    assert [row["timestamp_unix"] for row in _records(first)] == [
        row.timestamp_unix for row in records
    ]
    assert len(list(acquisition.iter_completed_users(paths=paths))) == 1
    reused = FakeLastFM(records, lower, username="LISTENER")
    second = acquisition.acquire_user_history(lastfm=reused, paths=paths)
    assert second.user_id == first.user_id
    assert second.directory == first.directory
    assert reused.calls == []
    assert reused.start_calls == 0


def test_interrupted_acquisition_keeps_original_cutoff_and_skips_committed_month(
    history,
):
    paths, records, lower, cutoff = history
    with pytest.raises(RuntimeError):
        _collect(history, FakeLastFM(records, lower, fail_at=lower))
    assert acquisition.read_user_snapshot("Listener", paths=paths) is None
    assert list(acquisition.iter_completed_users(paths=paths)) == []
    assert (
        "private-api-key"
        not in (_user_directory(paths) / "last_failure.json").read_text()
    )
    resumed = FakeLastFM(records, lower)
    snapshot = acquisition.acquire_user_history(lastfm=resumed, paths=paths)
    assert resumed.calls == [(lower, _unix(2024, 2, 1) - 1)]
    assert resumed.start_calls == 0
    assert snapshot.manifest["plan"]["to_unix"] == int(cutoff.timestamp())
    assert snapshot.manifest["record_count"] == 5


def test_resume_does_not_repeat_completed_fallback_days(history):
    paths, records, lower, _ = history
    with pytest.raises(RuntimeError):
        _collect(
            history,
            FakeLastFM(records, lower, bad_months=True, fail_at=_unix(2024, 2, 2)),
        )
    pending = json.loads((_user_directory(paths) / "pending.json").read_text())
    assert len(pending["windows"]) == 1
    assert pending["windows"][0]["from_unix"] == _unix(2024, 2, 3)
    assert len(pending["rejected_windows"]) == 2
    client = FakeLastFM(records, lower, bad_months=True)
    snapshot = acquisition.acquire_user_history(lastfm=client, paths=paths)
    assert all(end < _unix(2024, 2, 3) for _, end in client.calls)
    assert snapshot.manifest["record_count"] == 5


@pytest.mark.parametrize("changed", ["cutoff", "page_size", "user_id", "from_unix"])
def test_resume_rejects_changed_settings_before_new_requests(history, changed):
    _paths, records, lower, cutoff = history
    with pytest.raises(RuntimeError):
        _collect(history, FakeLastFM(records, lower, fail_at=lower))
    kwargs = (
        {"cutoff": cutoff + timedelta(days=1)}
        if changed == "cutoff"
        else {
            changed: {"page_size": 50, "user_id": "different", "from_unix": lower - 1}[
                changed
            ]
        }
    )
    client = FakeLastFM(records, lower)
    with pytest.raises(ValueError, match="Resume settings"):
        _collect(history, client, **kwargs)
    assert client.calls == []


def test_corrupt_checkpoint_is_not_reused_or_silently_refetched(history):
    paths, records, lower, _ = history
    with pytest.raises(RuntimeError):
        _collect(history, FakeLastFM(records, lower, fail_at=lower))
    chunk = next(_user_directory(paths).glob("generations/*/chunks/*.ndjson"))
    chunk.write_text("corrupt")
    client = FakeLastFM(records, lower)
    with pytest.raises(ValueError, match="checksum"):
        acquisition.acquire_user_history(lastfm=client, paths=paths)
    assert client.calls == []


def test_failure_before_checkpoint_commit_leaves_orphan_out_of_published_history(
    history, monkeypatch
):
    paths, _records, _lower, _ = history
    original = acquisition._atomic_json

    def fail_checkpoint(path, value):
        if path.name == "pending.json" and len(value["windows"]) == 1:
            raise OSError("disk unavailable")
        original(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(acquisition, "_atomic_json", fail_checkpoint)
        with pytest.raises(OSError):
            _collect(history)
    assert acquisition.read_user_snapshot("Listener", paths=paths) is None
    snapshot = _collect(history)
    assert snapshot.manifest["record_count"] == 5
    assert len(snapshot.files) == 2
    assert len(list((snapshot.directory / "chunks").glob("*.ndjson"))) == 3


def test_failure_to_publish_resumes_without_reextracting_or_changing_completion_time(
    history, monkeypatch
):
    paths, records, lower, _ = history
    original = acquisition._atomic_json

    def fail_pointer(path, value):
        if path.name == "current.json":
            raise OSError("cannot publish")
        original(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(acquisition, "_atomic_json", fail_pointer)
        with pytest.raises(OSError):
            _collect(history)
    assert list(acquisition.iter_completed_users(paths=paths)) == []
    manifest_path = next(_user_directory(paths).glob("generations/*/manifest.json"))
    completed_at = json.loads(manifest_path.read_text())["completed_at"]
    client = FakeLastFM(records, lower)
    snapshot = _collect(history, client)
    assert not client.calls
    assert snapshot.manifest["completed_at"] == completed_at


def test_lost_acknowledgement_after_atomic_publish_does_not_regress_state(
    history, monkeypatch
):
    paths, records, lower, _ = history
    original = acquisition._atomic_json

    def fail_after_commit(path, value):
        original(path, value)
        if path.name == "current.json":
            raise OSError("acknowledgement lost")

    with monkeypatch.context() as patch:
        patch.setattr(acquisition, "_atomic_json", fail_after_commit)
        with pytest.raises(OSError):
            _collect(history)
    assert len(list(acquisition.iter_completed_users(paths=paths))) == 1
    client = FakeLastFM(records, lower)
    assert _collect(history, client).is_full_history
    assert not client.calls
    assert not (_user_directory(paths) / "pending.json").exists()


def test_existing_range_is_preserved_when_full_acquisition_fails(history):
    paths, records, lower, _cutoff = history
    previous = _collect(history, from_unix=_unix(2024, 2, 1))
    assert not previous.is_full_history
    assert list(acquisition.iter_completed_users(paths=paths)) == []
    pointer = _user_directory(paths) / "current.json"
    before = pointer.read_bytes()
    with pytest.raises(RuntimeError):
        _collect(history, FakeLastFM(records, lower, fail_at=lower))
    assert pointer.read_bytes() == before
    assert (
        acquisition.read_user_snapshot("Listener", paths=paths).directory
        == previous.directory
    )
    completed = _collect(history)
    assert completed.user_id == previous.user_id
    assert completed.is_full_history
    assert len(list(acquisition.iter_completed_users(paths=paths))) == 1


def test_users_are_isolated_and_external_usernames_never_form_paths(history):
    paths, records, lower, _ = history
    first = _collect(history)
    second = _collect(history, FakeLastFM(records, lower, username="../../another"))
    assert first.user_id != second.user_id
    assert first.directory != second.directory
    assert second.directory.resolve().is_relative_to(
        paths.raw_lastfm_users_dir.resolve()
    )
    assert len(list(acquisition.iter_completed_users(paths=paths))) == 2


def test_empty_history_has_coverage_but_no_event_watermark(history):
    _paths, _, lower, cutoff = history
    snapshot = _collect(history, FakeLastFM([], lower))
    assert snapshot.manifest["record_count"] == 0
    assert snapshot.manifest["plan"]["to_unix"] == int(cutoff.timestamp())
    assert all(
        window["max_timestamp_unix"] is None for window in snapshot.manifest["windows"]
    )
    assert snapshot.is_full_history


def test_rejected_concurrent_writer_does_not_remove_existing_guard(history):
    paths, records, lower, _ = history
    directory = acquisition._user_directory("Listener", paths)
    directory.mkdir(parents=True)
    lock = directory / ".writer.lock"
    with writer_lock(lock):
        before = lock.read_bytes()
        client = FakeLastFM(records, lower)
        with pytest.raises(FileExistsError):
            _collect(history, client)
        assert lock.read_bytes() == before
        assert not client.calls


def test_published_manifest_or_chunk_corruption_is_detected(history):
    paths, _, _, _ = history
    snapshot = _collect(history)
    snapshot.files[0].write_text("corrupt")
    with pytest.raises(ValueError, match="checksum"):
        acquisition.read_user_snapshot("Listener", paths=paths)


def test_invalid_cutoff_is_rejected_before_state_creation(history):
    paths, _, _, _ = history
    with pytest.raises(ValueError, match="timezone-aware"):
        _collect(history, cutoff=datetime(2024, 2, 4, tzinfo=UTC).replace(tzinfo=None))
    assert not paths.raw_lastfm_users_dir.exists()
