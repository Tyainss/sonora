import pytest

from sonora.data import acquire_lastfm as storage
from sonora.data import pilot_run
from sonora.data.locking import writer_lock
from sonora.data.paths import DataPaths


def test_status_reader_handles_old_powershell_metadata_and_corruption(tmp_path):
    path = tmp_path / "run.json"
    path.write_text('{"status":"failed"}', encoding="utf-8-sig")
    assert pilot_run._read_optional(path) == {"status": "failed"}
    path.write_text("broken", encoding="utf-8")
    assert pilot_run._read_optional(path)["status"] == "unreadable"


def test_status_detects_stale_running_state_and_live_locks(tmp_path):
    paths = DataPaths(tmp_path)
    root = paths.raw_lastfm_dir
    (root / "pilot").mkdir(parents=True)
    storage._atomic_json(root / "pilot/run.json", {"status": "running"})
    storage._atomic_json(
        root / "discovery.json", {"status": "running", "collected_users": 34}
    )
    assert pilot_run.pilot_status(paths=paths)["status"] == "stopped_unexpectedly"
    with writer_lock(root / "pilot/supervisor.lock"):
        assert pilot_run.pilot_status(paths=paths)["status"] == "starting"
        with writer_lock(root / "discovery.lock"):
            assert pilot_run.pilot_status(paths=paths)["status"] == "running"


@pytest.mark.parametrize(
    "code,campaign,status",
    [
        (0, "target_reached", "completed"),
        (0, "exhausted", "completed"),
        (1, "running", "failed"),
    ],
)
def test_supervisor_records_exit_and_notifies_even_without_worker_failure_state(
    tmp_path, monkeypatch, code, campaign, status
):
    paths = DataPaths(tmp_path)
    paths.raw_lastfm_dir.mkdir(parents=True)
    storage._atomic_json(
        paths.raw_lastfm_dir / "discovery.json",
        {"status": campaign, "collected_users": 34},
    )

    class Process:
        pid = 123

        def __init__(self, *args, **kwargs):
            pass

        def poll(self):
            return code

    monkeypatch.setattr(pilot_run.subprocess, "Popen", Process)
    notifications = []
    monkeypatch.setattr(
        pilot_run, "_notify", lambda *args: notifications.append(args) or True
    )
    run = pilot_run.supervise_pilot(paths=paths, seeds=["Tyains"])
    saved = storage._read_json(paths.raw_lastfm_dir / "pilot/run.json")
    assert saved["status"] == run["status"] == status
    assert saved["exit_code"] == code
    assert saved["notification"] == "requested"
    assert len(notifications) == 1
    assert "34/50" in notifications[0][1]
    assert "resume_command" in saved


def test_supervisor_refuses_to_start_when_worker_is_alive(tmp_path):
    paths = DataPaths(tmp_path)
    paths.raw_lastfm_dir.mkdir(parents=True)
    with (
        writer_lock(paths.raw_lastfm_dir / "discovery.lock"),
        pytest.raises(FileExistsError),
    ):
        pilot_run.supervise_pilot(paths=paths, seeds=["Tyains"])


def test_windows_notification_uses_environment_text_and_handles_delivery_failure(
    monkeypatch,
):
    from types import SimpleNamespace

    monkeypatch.setattr(pilot_run.os, "name", "nt")
    monkeypatch.setattr(pilot_run.subprocess, "CREATE_NO_WINDOW", 0, raising=False)
    calls = []

    def deliver(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pilot_run.subprocess, "run", deliver)
    assert pilot_run._notify("Pilot", "Stopped; details in log")
    assert calls[0][1]["env"]["SONORA_NOTICE_TEXT"] == "Stopped; details in log"
    assert "Stopped; details in log" not in calls[0][0][-1]
    assert "Add-Type" in calls[0][0][-1]

    def fail(*args, **kwargs):
        raise OSError("notification unavailable")

    monkeypatch.setattr(pilot_run.subprocess, "run", fail)
    assert not pilot_run._notify("Pilot", "Stopped")
