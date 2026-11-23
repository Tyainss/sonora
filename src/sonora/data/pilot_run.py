import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from sonora.data import acquire_lastfm as storage
from sonora.data.locking import writer_lock
from sonora.data.paths import DEFAULT_MULTI_USER_PATHS, DataPaths


def _lock_held(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        with writer_lock(path):
            return False
    except FileExistsError:
        return True


def _read_optional(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(value, dict):
            raise TypeError("Expected run metadata object")
        return value
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, TypeError) as exc:
        return {"status": "unreadable", "read_error": type(exc).__name__}


def pilot_status(*, paths: DataPaths = DEFAULT_MULTI_USER_PATHS) -> dict:
    root = paths.raw_lastfm_dir
    run = _read_optional(root / "pilot/run.json")
    campaign = _read_optional(root / "discovery.json")
    worker_alive = _lock_held(root / "discovery.lock")
    supervisor_alive = _lock_held(root / "pilot/supervisor.lock")
    status = run.get("status", campaign.get("status", "not_started"))
    if worker_alive:
        status = "running"
    elif supervisor_alive and status in {"starting", "running"}:
        status = "starting"
    elif not supervisor_alive and status in {"starting", "running"}:
        status = "stopped_unexpectedly"
    return {
        "phase": "loading_saved_histories"
        if worker_alive and campaign.get("updated_at", "") < run.get("started_at", "")
        else "discovery",
        "campaign_status": campaign.get("status"),
        "status": status,
        "worker_alive": worker_alive,
        "supervisor_alive": supervisor_alive,
        "collected_users": campaign.get("collected_users", 0),
        "max_users": campaign.get("max_users", run.get("max_users", 50)),
        "active_user": campaign.get("stack", [None])[-1]
        if campaign.get("stack")
        else None,
        "last_progress_at": campaign.get("updated_at"),
        "last_check_at": run.get("heartbeat_at"),
        "state_read_error": campaign.get("read_error") or run.get("read_error"),
        "resume_command": run.get("resume_command"),
        "last_error": campaign.get("last_error")
        if status not in {"starting", "running", "completed"}
        else None,
        "error_log": str(root / "pilot/discovery.stderr.log"),
    }


def _notify(title: str, message: str) -> bool:
    if os.name != "nt":
        return False
    script = """
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$notice = New-Object System.Windows.Forms.NotifyIcon
$notice.Icon = [System.Drawing.SystemIcons]::Information
$notice.Visible = $true
try {
    $notice.ShowBalloonTip(10000, $env:SONORA_NOTICE_TITLE, $env:SONORA_NOTICE_TEXT, [System.Windows.Forms.ToolTipIcon]::Info)
    Start-Sleep -Seconds 12
} finally { $notice.Dispose() }
"""
    try:
        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-WindowStyle",
                "Hidden",
                "-Command",
                script,
            ],
            env={
                **os.environ,
                "SONORA_NOTICE_TITLE": title,
                "SONORA_NOTICE_TEXT": message,
            },
            capture_output=True,
            check=False,
            timeout=20,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def supervise_pilot(
    *,
    paths: DataPaths = DEFAULT_MULTI_USER_PATHS,
    seeds: list[str],
    max_users: int = 50,
) -> dict:
    root = paths.raw_lastfm_dir
    pilot = root / "pilot"
    pilot.mkdir(parents=True, exist_ok=True)
    with writer_lock(pilot / "supervisor.lock"):
        if _lock_held(root / "discovery.lock"):
            raise FileExistsError("Discovery is already running")
        stamp = storage._now().replace(":", "-")
        for name in ("discovery.stdout.log", "discovery.stderr.log", "run.json"):
            if (pilot / name).exists():
                shutil.copyfile(pilot / name, pilot / f"{name}.before-{stamp}")
        command = [
            sys.executable,
            "-u",
            "-m",
            "sonora.data.discover_lastfm",
            "--data-dir",
            str(paths.data_dir),
            "--seeds",
            *seeds,
            "--max-users",
            str(max_users),
        ]
        run = {
            "status": "starting",
            "supervisor_pid": os.getpid(),
            "started_at": storage._now(),
            "seeds": seeds,
            "max_users": max_users,
        }
        process = None
        try:
            with (
                (pilot / "discovery.stdout.log").open("w", encoding="utf-8") as stdout,
                (pilot / "discovery.stderr.log").open("w", encoding="utf-8") as stderr,
            ):
                process = subprocess.Popen(command, stdout=stdout, stderr=stderr)
                run["worker_pid"] = process.pid
                while True:
                    code = process.poll()
                    run["heartbeat_at"] = storage._now()
                    run["status"] = (
                        "running" if _lock_held(root / "discovery.lock") else "starting"
                    )
                    storage._atomic_json(pilot / "run.json", run)
                    if code is not None:
                        break
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
            campaign = _read_optional(root / "discovery.json")
            run["exit_code"] = code
            run["campaign_status"] = campaign.get("status")
            run["status"] = (
                "completed"
                if code == 0
                and campaign.get("status") in {"target_reached", "exhausted"}
                else "failed"
            )
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            run["status"] = "supervisor_failed"
            run["error_type"] = type(exc).__name__
            # The worker may still be alive; status reports its lock independently.
        run["finished_at"] = storage._now()
        campaign = _read_optional(root / "discovery.json")
        run["resume_command"] = (
            f'python -m sonora.data.pilot_run run --data-dir "{paths.data_dir}" --seeds {" ".join(seeds)} --max-users {max_users}'
        )
        try:
            storage._atomic_json(pilot / "run.json", run)
        except OSError as exc:
            run["status"] = "supervisor_failed"
            run["error_type"] = type(exc).__name__
        outcome = (
            campaign.get("status") if run["status"] == "completed" else run["status"]
        )
        summary = f"{campaign.get('collected_users', 0)}/{max_users} users. Status: {outcome}."
        if run["status"] != "completed":
            summary += f" Error log: {pilot / 'discovery.stderr.log'}"
        run["notification"] = (
            "requested" if _notify("Sonora pilot", summary) else "unavailable"
        )
        try:
            storage._atomic_json(pilot / "run.json", run)
        except OSError:
            print(
                "Could not save supervisor status; check pilot logs.",
                file=sys.stderr,
                flush=True,
            )
        return run


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run or inspect the supervised Last.fm pilot."
    )
    parser.add_argument("action", choices=("run", "status"))
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_MULTI_USER_PATHS.data_dir
    )
    parser.add_argument("--seeds", nargs="+", default=["Tyains"])
    parser.add_argument("--max-users", type=int, default=50)
    args = parser.parse_args()
    paths = DataPaths(args.data_dir)
    result = (
        pilot_status(paths=paths)
        if args.action == "status"
        else supervise_pilot(paths=paths, seeds=args.seeds, max_users=args.max_users)
    )
    print(json.dumps(result, indent=2), flush=True)
    if args.action == "run" and result["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
