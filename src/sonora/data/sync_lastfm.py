import argparse
import os
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from lastfm_export.clients.http import HttpClient
from lastfm_export.clients.lastfm import LastFMClient

from sonora.data import acquire_lastfm as storage
from sonora.data.paths import DEFAULT_MULTI_USER_PATHS, DataPaths


def synchronize_user_history(
    *,
    lastfm: LastFMClient,
    paths: DataPaths = DEFAULT_MULTI_USER_PATHS,
    cutoff: datetime | None = None,
    overlap_days: int = 7,
    page_size: int = 200,
    notify: Callable[[str], None] | None = None,
) -> storage.UserSnapshot:
    """Replace recent history in a new snapshot, resuming saved windows on retry.

    Refresh at least overlap_days before the previous coverage end, rounded back
    to a UTC month boundary. Older historical edits require a full refresh.
    """
    if cutoff is not None and (cutoff.tzinfo is None or cutoff.utcoffset() is None):
        raise ValueError("cutoff must be timezone-aware")
    if type(overlap_days) is not int or overlap_days < 1:
        raise ValueError("overlap_days must be a positive integer")
    if type(page_size) is not int or not 1 <= page_size <= 200:
        raise ValueError("page_size must be between 1 and 200")
    directory = storage._user_directory(lastfm.username, paths)
    if not directory.exists():
        raise ValueError("Collect a full history before synchronizing")
    lock = directory / ".writer.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        current = storage._read_published(directory, lastfm.username)
        if current is None or not current.is_full_history:
            raise ValueError("Collect a full history before synchronizing")
        pending = directory / "pending.json"
        if pending.exists():
            state = storage._read_json(pending)
            if state.get("operation") != "sync":
                raise ValueError("Finish the pending acquisition before synchronizing")
            # Publication can succeed even if its acknowledgement or cleanup fails.
            if state["generation_id"] == current.manifest["generation_id"]:
                pending.unlink()
                return current
            generation = storage._generation_directory(
                directory, state["generation_id"]
            )
            storage._validate_state(state, generation, lastfm.username, completed=False)
            if (
                state["base_generation_id"] != current.manifest["generation_id"]
                or state["overlap_days"] != overlap_days
                or state["plan"]["page_size"] != page_size
                or (
                    cutoff is not None
                    and int(cutoff.timestamp()) != state["plan"]["to_unix"]
                )
            ):
                raise ValueError(
                    "Resume settings differ from the frozen synchronization plan"
                )
        else:
            previous = current.manifest
            plan = previous["plan"]
            upper = int((cutoff or datetime.now(UTC)).timestamp())
            if upper < plan["to_unix"]:
                raise ValueError(
                    "Synchronization cutoff precedes the existing coverage"
                )
            overlap_start = max(
                plan["from_unix"], plan["to_unix"] - overlap_days * 86_400 + 1
            )
            date = datetime.fromtimestamp(overlap_start, UTC)
            lower = max(
                plan["from_unix"],
                int(datetime(date.year, date.month, 1, tzinfo=UTC).timestamp()),
            )
            generation_id = str(uuid4())
            generation = storage._generation_directory(directory, generation_id)
            (generation / "chunks").mkdir(parents=True)
            retained = []
            for window in previous["windows"]:
                if window["to_unix"] < lower:
                    shutil.copyfile(
                        storage._chunk_path(current.directory, window["file"]),
                        storage._chunk_path(generation, window["file"]),
                    )
                    retained.append(window)
                elif window["from_unix"] < lower:
                    raise ValueError(
                        "Refresh boundary crosses an existing history window"
                    )
            state = {
                "schema_version": storage._SCHEMA_VERSION,
                "state": "collecting",
                "operation": "sync",
                "generation_id": generation_id,
                "base_generation_id": previous["generation_id"],
                "username": previous["username"],
                "user_id": current.user_id,
                "created_at": storage._now(),
                "last_full_extraction_at": previous["last_full_extraction_at"],
                "overlap_days": overlap_days,
                "refresh_from_unix": lower,
                "plan": {**plan, "to_unix": upper, "page_size": page_size},
                "windows": retained,
                "rejected_windows": [],
            }
            storage._atomic_json(pending, state)
        return storage._collect_pending(
            directory, state, lastfm, notify or (lambda _: None)
        )
    finally:
        lock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Update collected Last.fm histories.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--username", help="Last.fm username (default: LASTFM_USERNAME)."
    )
    group.add_argument("--all", action="store_true", help="Update all collected users.")
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_MULTI_USER_PATHS.data_dir
    )
    parser.add_argument(
        "--to-unix", type=int, help="Inclusive cutoff, retained on resume."
    )
    parser.add_argument("--overlap-days", type=int, default=7)
    parser.add_argument("--min-interval-secs", type=float, default=1.0)
    args = parser.parse_args()
    load_dotenv()
    key = os.getenv("LASTFM_API_KEY")
    username = args.username or os.getenv("LASTFM_USERNAME")
    if not key or (not args.all and not username):
        parser.error("Set LASTFM_API_KEY and supply a username or --all")
    paths = DataPaths(args.data_dir)
    usernames = (
        [
            snapshot.manifest["username"]
            for snapshot in storage.iter_completed_users(paths=paths)
        ]
        if args.all
        else [username]
    )
    http = HttpClient(user_agent="sonora", min_interval_secs=args.min_interval_secs)
    failed = False
    for username in usernames:
        try:
            snapshot = synchronize_user_history(
                lastfm=LastFMClient(
                    api_key=key, username=username, user_agent="sonora", http=http
                ),
                paths=paths,
                cutoff=datetime.fromtimestamp(args.to_unix, UTC)
                if args.to_unix is not None
                else None,
                overlap_days=args.overlap_days,
                notify=lambda message: print(message, flush=True),
            )
        except Exception as exc:
            if not args.all:
                raise
            failed = True
            print(f"Update failed for {username}: {type(exc).__name__}", flush=True)
            continue
        print(
            f"History updated for {username}: {snapshot.manifest['record_count']:,} scrobbles."
        )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
