from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import UUID, uuid4

from dotenv import load_dotenv
from lastfm_export.clients import http as http_module
from lastfm_export.clients import lastfm as lastfm_module
from lastfm_export.clients.http import HttpClient
from lastfm_export.clients.lastfm import LastFMClient
from lastfm_export.integrity import WindowReport, WindowResult
from lastfm_export.pipelines import scrobble_windows as windows_module
from lastfm_export.pipelines.scrobble_windows import iter_verified_scrobble_windows

from sonora.data.locking import writer_lock
from sonora.data.paths import DEFAULT_MULTI_USER_PATHS, DataPaths

_SCHEMA_VERSION = 1
_POLICY = "monthly_verified_v1"


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _print_progress(message: str) -> None:
    timestamp = datetime.fromisoformat(_now()).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"{timestamp} | {message}", flush=True)


def _date_range(start: int, end: int) -> str:
    first = datetime.fromtimestamp(start, UTC).date().isoformat()
    last = datetime.fromtimestamp(end, UTC).date().isoformat()
    return first if first == last else f"{first} to {last}"


def _username_key(username: str) -> str:
    if not isinstance(username, str) or not username.strip():
        raise ValueError("A nonempty Last.fm username is required")
    return username.strip().casefold()


def _user_directory(username: str, paths: DataPaths) -> Path:
    key = hashlib.sha256(_username_key(username).encode("utf-8")).hexdigest()
    directory = paths.raw_lastfm_users_dir / key
    if not directory.resolve().is_relative_to(paths.raw_lastfm_users_dir.resolve()):
        raise ValueError("User directory escapes the acquisition root")
    return directory


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sync_directory(directory: Path) -> None:
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(6):
            try:
                os.replace(temporary, path)
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in {5, 32, 33} or attempt == 5:
                    raise
                time.sleep(0.1 * 2**attempt)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path.name}")
    return value


def _generation_directory(directory: Path, generation_id: str) -> Path:
    if not isinstance(generation_id, str) or str(UUID(generation_id)) != generation_id:
        raise ValueError("Invalid generation ID")
    result = directory / "generations" / generation_id
    if not result.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Generation escapes the user directory")
    return result


def _chunk_path(directory: Path, filename: str) -> Path:
    if (
        not isinstance(filename, str)
        or re.fullmatch(r"[0-9a-f-]+\.ndjson", filename) is None
    ):
        raise ValueError("Invalid history chunk filename")
    path = directory / "chunks" / filename
    if not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError("History chunk escapes the generation")
    return path


def _missing_ranges(state: dict) -> list[tuple[int, int]]:
    """Subtract disjoint committed intervals, returning gaps newest first."""
    plan = state["plan"]
    cursor = plan["from_unix"]
    gaps = []
    for window in sorted(state["windows"], key=lambda item: item["from_unix"]):
        lower, upper = window["from_unix"], window["to_unix"]
        if not cursor <= lower <= upper <= plan["to_unix"]:
            raise ValueError(
                "History checkpoints overlap or exceed the planned interval"
            )
        if cursor < lower:
            gaps.append((cursor, lower - 1))
        cursor = upper + 1
    if cursor <= plan["to_unix"]:
        gaps.append((cursor, plan["to_unix"]))
    return list(reversed(gaps))


def _validate_state(
    state: dict, directory: Path, username: str, *, completed: bool
) -> None:
    try:
        if state["schema_version"] != _SCHEMA_VERSION:
            raise ValueError("Unsupported history schema")
        if state["state"] != ("completed" if completed else "collecting"):
            raise ValueError("Unexpected history state")
        if _username_key(state["username"]) != _username_key(username):
            raise ValueError("History belongs to another user")
        if not isinstance(state["user_id"], str) or not state["user_id"].strip():
            raise ValueError("Invalid Sonora user ID")
        plan = state["plan"]
        if plan["policy"] != _POLICY or plan["scope"] not in {"full", "range"}:
            raise ValueError("Unsupported acquisition policy or scope")
        if any(
            type(plan[field]) is not int
            for field in ("from_unix", "to_unix", "page_size")
        ):
            raise ValueError("History bounds and page size must be integers")
        if (
            not 0 <= plan["from_unix"] <= plan["to_unix"]
            or not 1 <= plan["page_size"] <= 200
        ):
            raise ValueError("Invalid history bounds or page size")
        if not isinstance(state["windows"], list) or not isinstance(
            state["rejected_windows"], list
        ):
            raise TypeError("Invalid history checkpoints")
        for window in state["windows"]:
            report = WindowReport(**window["report"])
            if (
                not report.ok
                or report.from_unix != window["from_unix"]
                or report.to_unix != window["to_unix"]
                or report.api_total != window["record_count"]
                or report.materialized_count != window["record_count"]
                or report.page_count < 1
                or window["record_count"] < 0
            ):
                raise ValueError("Invalid window verification metadata")
            if _sha256(_chunk_path(directory, window["file"])) != window["sha256"]:
                raise ValueError("History chunk checksum differs")
        gaps = _missing_ranges(state)
        if completed and (
            gaps
            or state["record_count"] != sum(w["record_count"] for w in state["windows"])
        ):
            raise ValueError("Completed history has gaps or inconsistent record counts")
    except (KeyError, TypeError) as exc:
        raise ValueError("Invalid history manifest") from exc


@dataclass(frozen=True, slots=True)
class UserSnapshot:
    directory: Path
    manifest: dict

    @property
    def user_id(self) -> str:
        return self.manifest["user_id"]

    @property
    def is_full_history(self) -> bool:
        return self.manifest["plan"]["scope"] == "full"

    @property
    def files(self) -> tuple[Path, ...]:
        return tuple(
            _chunk_path(self.directory, window["file"])
            for window in self.manifest["windows"]
        )


def _read_published(
    directory: Path, username: str | None = None
) -> UserSnapshot | None:
    pointer_path = directory / "current.json"
    if not pointer_path.exists():
        return None
    pointer = _read_json(pointer_path)
    if pointer.get("schema_version") != _SCHEMA_VERSION:
        raise ValueError("Unsupported history pointer schema")
    generation = _generation_directory(directory, pointer["generation_id"])
    manifest_path = generation / "manifest.json"
    if _sha256(manifest_path) != pointer["manifest_sha256"]:
        raise ValueError("Published manifest checksum differs")
    manifest = _read_json(manifest_path)
    stored_username = manifest["username"]
    expected_key = hashlib.sha256(
        _username_key(stored_username).encode("utf-8")
    ).hexdigest()
    if (
        directory.name != expected_key
        or manifest["generation_id"] != pointer["generation_id"]
    ):
        raise ValueError("Published history identity differs")
    _validate_state(manifest, generation, username or stored_username, completed=True)
    return UserSnapshot(generation, manifest)


def read_user_snapshot(
    username: str, *, paths: DataPaths = DEFAULT_MULTI_USER_PATHS
) -> UserSnapshot | None:
    """Read and verify the committed snapshot; pending work is never exposed."""
    return _read_published(_user_directory(username, paths), username)


def iter_completed_users(
    *, paths: DataPaths = DEFAULT_MULTI_USER_PATHS
) -> Iterator[UserSnapshot]:
    """Yield validated full histories only; range exports and pending work do not count."""
    for directory in sorted(paths.raw_lastfm_users_dir.glob("*")):
        if directory.is_dir() and re.fullmatch(r"[0-9a-f]{64}", directory.name):
            if not directory.resolve().is_relative_to(
                paths.raw_lastfm_users_dir.resolve()
            ):
                raise ValueError("User directory escapes the acquisition root")
            snapshot = _read_published(directory)
            if snapshot is not None and snapshot.is_full_history:
                yield snapshot


def _software() -> dict:
    return {
        "lastfm_export_version": version("lastfm-export"),
        "source_sha256": {
            name: _sha256(Path(module.__file__))
            for name, module in (
                ("lastfm", lastfm_module),
                ("http", http_module),
                ("windows", windows_module),
            )
        },
        "sonora_acquisition_sha256": _sha256(Path(__file__)),
    }


def _write_window(directory: Path, result: WindowResult, software: dict) -> dict:
    report = result.report
    if (
        not report.ok
        or report.api_total != len(result.scrobbles)
        or report.materialized_count != len(result.scrobbles)
    ):
        raise ValueError("Cannot checkpoint an unverified history window")
    filename = f"{report.from_unix}-{report.to_unix}-{uuid4().hex}.ndjson"
    path = _chunk_path(directory, filename)
    temporary = path.with_suffix(".partial")
    timestamps = []
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            for record in result.scrobbles:
                if not report.from_unix <= record.timestamp_unix <= report.to_unix:
                    raise ValueError("History event is outside its verified window")
                timestamps.append(record.timestamp_unix)
                stream.write(
                    json.dumps(record.to_record(include_raw=True), ensure_ascii=False)
                    + "\n"
                )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "file": filename,
        "from_unix": report.from_unix,
        "to_unix": report.to_unix,
        "record_count": len(timestamps),
        "min_timestamp_unix": min(timestamps, default=None),
        "max_timestamp_unix": max(timestamps, default=None),
        "sha256": _sha256(path),
        "report": report.to_record(),
        "acquired_at": _now(),
        "software": software,
    }


def _publish(directory: Path, state: dict) -> UserSnapshot:
    generation = _generation_directory(directory, state["generation_id"])
    _validate_state(state, generation, state["username"], completed=False)
    if _missing_ranges(state):
        raise ValueError("Cannot publish an incomplete history")
    manifest_path = generation / "manifest.json"
    if manifest_path.exists():
        manifest = _read_json(manifest_path)
        _validate_state(manifest, generation, state["username"], completed=True)
        if any(
            manifest[key] != state[key]
            for key in (
                "generation_id",
                "user_id",
                "plan",
                "windows",
                "rejected_windows",
            )
        ):
            raise ValueError("Completed generation differs from pending work")
    else:
        manifest = {
            **state,
            "state": "completed",
            "completed_at": _now(),
            "record_count": sum(window["record_count"] for window in state["windows"]),
            "last_successful_sync_at": None,
        }
        manifest["last_full_extraction_at"] = state.get(
            "last_full_extraction_at",
            manifest["completed_at"] if manifest["plan"]["scope"] == "full" else None,
        )
        if state.get("operation") == "sync":
            manifest["last_successful_sync_at"] = manifest["completed_at"]
        _atomic_json(manifest_path, manifest)
    _atomic_json(
        directory / "current.json",
        {
            "schema_version": _SCHEMA_VERSION,
            "generation_id": state["generation_id"],
            "manifest_sha256": _sha256(manifest_path),
        },
    )
    # current.json is the commit point. Cleanup cannot invalidate a published history.
    try:
        (directory / "pending.json").unlink(missing_ok=True)
    except OSError:
        pass
    return UserSnapshot(generation, manifest)


def _collect_pending(
    directory: Path,
    state: dict,
    lastfm: LastFMClient,
    announce: Callable[[str], None],
) -> UserSnapshot:
    pending = directory / "pending.json"
    generation = _generation_directory(directory, state["generation_id"])
    page_size = state["plan"]["page_size"]
    software = _software()
    username = state["username"]
    activity = (
        "Synchronization" if state.get("operation") == "sync" else "History extraction"
    )
    announce(
        f"[{username}] {activity} | {_date_range(state['plan']['from_unix'], state['plan']['to_unix'])} UTC | "
        f"{sum(w['record_count'] for w in state['windows']):,} scrobbles already saved"
    )

    def rejected(report: WindowReport) -> None:
        nonlocal state
        updated = {
            **state,
            "rejected_windows": [
                *state["rejected_windows"],
                {
                    "observed_at": _now(),
                    "report": report.to_record(),
                    "software": software,
                },
            ],
        }
        _atomic_json(pending, updated)
        state = updated
        announce(
            f"[{username}] Verification failed | {_date_range(report.from_unix, report.to_unix)} UTC | "
            f"{'; '.join(report.violations)}"
        )

    for lower, upper in _missing_ranges(state):
        for result in iter_verified_scrobble_windows(
            lastfm=lastfm,
            from_unix=lower,
            to_unix=upper,
            page_size=page_size,
            on_rejected=rejected,
        ):
            checkpoint = _write_window(generation, result, software)
            updated = {
                **state,
                "windows": sorted(
                    [*state["windows"], checkpoint],
                    key=lambda item: item["from_unix"],
                    reverse=True,
                ),
            }
            # Check for overlap before saving progress.
            _missing_ranges(updated)
            _atomic_json(pending, updated)
            state = updated
            announce(
                f"[{username}] Saved {checkpoint['record_count']:,} scrobbles | "
                f"{_date_range(checkpoint['from_unix'], checkpoint['to_unix'])} UTC | "
                f"{sum(w['record_count'] for w in state['windows']):,} saved total for user | "
                f"{len(state['windows'])} periods verified"
            )
    snapshot = _publish(directory, state)
    announce(
        f"[{username}] {activity} complete | {snapshot.manifest['record_count']:,} scrobbles"
    )
    return snapshot


def acquire_user_history(
    *,
    lastfm: LastFMClient,
    paths: DataPaths = DEFAULT_MULTI_USER_PATHS,
    cutoff: datetime | None = None,
    from_unix: int | None = None,
    user_id: str | None = None,
    page_size: int = 200,
    notify: Callable[[str], None] | None = None,
) -> UserSnapshot:
    """Collect or resume a user's history at a fixed cutoff.

    Explicit start bounds produce range snapshots. Completed full histories are
    reused; synchronization is separate.
    """
    if cutoff is not None and (cutoff.tzinfo is None or cutoff.utcoffset() is None):
        raise ValueError("cutoff must be timezone-aware")
    if from_unix is not None and (type(from_unix) is not int or from_unix < 0):
        raise ValueError("from_unix must be a nonnegative integer")
    if type(page_size) is not int or not 1 <= page_size <= 200:
        raise ValueError("page_size must be between 1 and 200")
    if user_id is not None and (not isinstance(user_id, str) or not user_id.strip()):
        raise ValueError("user_id must be a nonempty Sonora identifier")
    username = lastfm.username
    directory = _user_directory(username, paths)
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".writer.lock"
    with writer_lock(lock):
        state = None
        announce = notify or (lambda _: None)
        try:
            current = _read_published(directory, username)
            if (
                current is not None
                and user_id is not None
                and current.user_id != user_id
            ):
                raise ValueError(
                    "Sonora user identity differs from the existing history"
                )
            if current is not None and current.is_full_history:
                pending_path = directory / "pending.json"
                if (
                    pending_path.exists()
                    and _read_json(pending_path).get("generation_id")
                    == current.manifest["generation_id"]
                ):
                    try:
                        pending_path.unlink()
                    except OSError:
                        pass
                announce(
                    f"[{username}] Reusing completed history | {current.manifest['record_count']:,} scrobbles"
                )
                return current
            if current is not None and from_unix is not None:
                plan = current.manifest["plan"]
                if from_unix != plan["from_unix"] or (
                    cutoff is not None and int(cutoff.timestamp()) != plan["to_unix"]
                ):
                    raise ValueError("A different range requires a separate data root")
                return current
            pending = directory / "pending.json"
            if pending.exists():
                state = _read_json(pending)
                generation = _generation_directory(directory, state["generation_id"])
                _validate_state(state, generation, username, completed=False)
                plan = state["plan"]
                if (
                    (cutoff is not None and int(cutoff.timestamp()) != plan["to_unix"])
                    or (from_unix is not None and from_unix != plan["from_unix"])
                    or (user_id is not None and state["user_id"] != user_id)
                    or page_size != plan["page_size"]
                ):
                    raise ValueError(
                        "Resume settings differ from the frozen acquisition plan"
                    )
            else:
                upper = int((cutoff or datetime.now(UTC)).timestamp())
                lower = (
                    lastfm.get_user_history_start_unix()
                    if from_unix is None
                    else from_unix
                )
                if not 0 <= lower <= upper:
                    raise ValueError(
                        "Full-history lower bound must not exceed the cutoff"
                    )
                generation_id = str(uuid4())
                generation = _generation_directory(directory, generation_id)
                (generation / "chunks").mkdir(parents=True)
                state = {
                    "schema_version": _SCHEMA_VERSION,
                    "state": "collecting",
                    "generation_id": generation_id,
                    "username": username.strip(),
                    "user_id": user_id
                    or (current.user_id if current else str(uuid4())),
                    "created_at": _now(),
                    "plan": {
                        "policy": _POLICY,
                        "page_size": page_size,
                        "from_unix": lower,
                        "to_unix": upper,
                        "scope": "full" if from_unix is None else "range",
                    },
                    "windows": [],
                    "rejected_windows": [],
                }
                _atomic_json(pending, state)
            return _collect_pending(directory, state, lastfm, announce)
        except BaseException as exc:
            # Diagnostic only: never rewrite pending/current state from a stale in-memory copy.
            failure = {
                "failed_at": _now(),
                "error_type": type(exc).__name__,
                "generation_id": state["generation_id"] if state else None,
                "provider_code": getattr(exc, "provider_code", None),
            }
            try:
                _atomic_json(directory / "last_failure.json", failure)
            except OSError:
                pass
            raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect a user's Last.fm listening history."
    )
    parser.add_argument(
        "--username", help="Last.fm username (default: LASTFM_USERNAME)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_MULTI_USER_PATHS.data_dir,
        help="Folder for the multi-user dataset (default: data/multi_user).",
    )
    parser.add_argument(
        "--to-unix",
        type=int,
        help="Inclusive end timestamp in UTC seconds; retained on resume.",
    )
    parser.add_argument(
        "--from-unix",
        type=int,
        help="Start timestamp in UTC seconds for a partial history.",
    )
    parser.add_argument(
        "--min-interval-secs",
        type=float,
        default=1.0,
        help="Minimum seconds between requests (default: 1).",
    )
    args = parser.parse_args()
    load_dotenv()
    key = os.getenv("LASTFM_API_KEY")
    username = args.username or os.getenv("LASTFM_USERNAME")
    if not key or not username:
        parser.error("Set LASTFM_API_KEY and LASTFM_USERNAME, or supply --username")
    http = HttpClient(user_agent="sonora", min_interval_secs=args.min_interval_secs)
    client = LastFMClient(
        api_key=key, username=username, user_agent="sonora", http=http
    )
    snapshot = acquire_user_history(
        lastfm=client,
        paths=DataPaths(args.data_dir),
        from_unix=args.from_unix,
        cutoff=datetime.fromtimestamp(args.to_unix, UTC)
        if args.to_unix is not None
        else None,
        notify=_print_progress,
    )
    print(
        f"History ready: {snapshot.manifest['record_count']:,} scrobbles. "
        f"Saved in {snapshot.directory}"
    )


if __name__ == "__main__":
    main()
