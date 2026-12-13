import argparse
import math
import os
import random
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv
from lastfm_export.clients.http import HttpClient
from lastfm_export.clients.lastfm import LastFMClient
from lastfm_export.errors import HttpRequestError, LastFMRecentTracksAccessError

from sonora.data import acquire_lastfm as storage
from sonora.data.artist_identity import name_key
from sonora.data.locking import writer_lock
from sonora.data.paths import DEFAULT_MULTI_USER_PATHS, DataPaths


def _profile_unavailable(exc: Exception) -> bool:
    return isinstance(exc, LastFMRecentTracksAccessError) or (
        isinstance(exc, HttpRequestError)
        and not exc.fatal
        and not exc.retryable
        and (exc.provider_code in {6, 17} or exc.status_code == 404)
    )


def _failure_details(exc: BaseException, operation: str, username: str | None) -> dict:
    return {
        "observed_at": storage._now(),
        "operation": operation,
        "username": username,
        "error_type": type(exc).__name__,
        "provider_code": getattr(exc, "provider_code", None),
        "http_status": getattr(exc, "status_code", None),
    }


def _inconsistent_connections(exc: Exception) -> bool:
    return (
        isinstance(exc, HttpRequestError)
        and not exc.fatal
        and (exc.message or "").startswith("Invalid user.getFriends response:")
    )


def _fetch_connections(client: LastFMClient, announce: Callable[[str], None]) -> list:
    for attempt in range(3):
        try:
            return list(client.iter_user_friends())
        except HttpRequestError as exc:
            inconsistent = _inconsistent_connections(exc)
            if exc.fatal or not (exc.retryable or inconsistent) or attempt == 2:
                raise
            reason = "inconsistent pagination" if inconsistent else "request failed"
            announce(
                f"[{client.username}] Connections {reason} | retry {attempt + 2}/3 in {2 ** (attempt + 1)}s"
            )
            time.sleep(2 ** (attempt + 1))
    raise AssertionError("Connection retry budget exhausted")


def discover_users(
    *,
    client_for_user: Callable[[str], LastFMClient],
    seeds: Iterable[str],
    paths: DataPaths = DEFAULT_MULTI_USER_PATHS,
    max_users: int = 50,
    random_seed: int = 0,
    overlap_threshold: int = 10,
    max_similar_share: float = 0.2,
    cutoff: datetime | None = None,
    notify: Callable[[str], None] | None = None,
) -> dict:
    """Expand a resumable following graph using fixed campaign decisions.

    Seeds skip the parent comparison but follow eligibility and dataset rules.
    Only published full histories count toward max_users. Unavailable profiles
    are recorded and skipped; global API and storage failures stop the run.
    Retrying preserves candidate decisions and completed extractions.
    """
    if type(max_users) is not int or max_users < 1:
        raise ValueError("max_users must be a positive integer")
    if type(random_seed) is not int:
        raise ValueError("random_seed must be an integer")
    if type(overlap_threshold) is not int or not 1 <= overlap_threshold <= 20:
        raise ValueError("overlap_threshold must be between 1 and 20")
    if (
        isinstance(max_similar_share, bool)
        or not isinstance(max_similar_share, (int, float))
        or not math.isfinite(max_similar_share)
        or not 0 <= max_similar_share <= 1
    ):
        raise ValueError("max_similar_share must be between 0 and 1")
    if cutoff is not None and (cutoff.tzinfo is None or cutoff.utcoffset() is None):
        raise ValueError("cutoff must be timezone-aware")
    if isinstance(seeds, str):
        raise TypeError("seeds must be a collection of usernames")
    seed_names = {}
    for username in seeds:
        seed_names.setdefault(storage._username_key(username), username.strip())
    if not seed_names:
        raise ValueError("At least one seed is required")
    config = {
        "seeds": list(seed_names),
        "random_seed": random_seed,
        "overlap_threshold": overlap_threshold,
        "max_similar_share": max_similar_share,
        "artist_matching": "name_key_v1",
    }
    root = paths.raw_lastfm_dir
    root.mkdir(parents=True, exist_ok=True)
    path = root / "discovery.json"
    lock = root / "discovery.lock"
    with writer_lock(lock):
        announce = notify or (lambda _: None)
        if path.exists():
            state = storage._read_json(path)
            if state["schema_version"] != 1 or state["config"] != config:
                raise ValueError(
                    "Discovery campaign settings changed; use a separate data root"
                )
            if cutoff is not None and int(cutoff.timestamp()) != state["cutoff_unix"]:
                raise ValueError("Discovery cutoff differs from the frozen campaign")
        else:
            state = {
                "schema_version": 1,
                "config": config,
                "created_at": storage._now(),
                "cutoff_unix": int((cutoff or datetime.now(UTC)).timestamp()),
                "users": {},
                "stack": [],
                "seed_index": 0,
            }
        operation = "load_histories"
        active_username = None
        users = state["users"]

        def save() -> None:
            state["updated_at"] = storage._now()
            storage._atomic_json(path, state)

        def register(username: str, parent: str | None = None) -> str:
            key = storage._username_key(username)
            if key not in users:
                users[key] = {
                    "username": username.strip(),
                    "parent": None if key in seed_names else parent,
                    "discovered_at": storage._now(),
                    "entered": False,
                    "decision": None,
                    "extracted": False,
                    "top_artists": None,
                    "connections": None,
                    "cursor": 0,
                }
            return key

        def top_artists(key: str) -> set[str]:
            nonlocal operation, active_username
            node = users[key]
            if node["top_artists"] is None:
                operation, active_username = "top_artists", node["username"]
                seen = set()
                artists = []
                client = client_for_user(node["username"])
                for artist in client.iter_user_top_artists(
                    period="overall", page_size=20
                ):
                    identity = name_key(artist.artist_name)
                    if identity not in seen:
                        seen.add(identity)
                        artists.append(artist.to_record())
                    if len(artists) == 20:
                        break
                node["top_artists"] = artists
                node["top_artists_observed_at"] = storage._now()
                save()
            return {name_key(artist["artist_name"]) for artist in node["top_artists"]}

        try:
            announce("Discovery: checking completed histories before resuming")
            collected = {}
            for snapshot in storage.iter_completed_users(paths=paths):
                key = register(snapshot.manifest["username"])
                collected[key] = snapshot
                node = users[key]
                node["extracted"] = True
                node["user_id"] = snapshot.user_id
                if node["decision"] is None:
                    node["decision"] = "existing"
                announce(f"[{node['username']}] Completed history verified; reusing it")
            if any(
                node["extracted"] and key not in collected
                for key, node in users.items()
            ):
                raise ValueError("A previously collected history is missing")
            state["status"] = "running"
            state["max_users"] = max_users
            state["collected_users"] = len(collected)
            save()
            announce(
                f"Discovery progress: {len(collected)}/{max_users} users complete | cutoff {datetime.fromtimestamp(state['cutoff_unix'], UTC).isoformat()}"
            )
            if len(collected) < max_users:
                for key in collected:
                    top_artists(key)

            while len(collected) < max_users:
                if not state["stack"]:
                    seed_keys = list(seed_names)
                    if state["seed_index"] == len(seed_keys):
                        break
                    seed_key = seed_keys[state["seed_index"]]
                    state["seed_index"] += 1
                    key = register(seed_names[seed_key])
                    if not users[key]["entered"]:
                        users[key]["entered"] = True
                        state["stack"].append(key)
                    save()
                    continue
                key = state["stack"][-1]
                node = users[key]
                if node["decision"] is None:
                    try:
                        artists = top_artists(key)
                    except Exception as exc:
                        if not _profile_unavailable(exc):
                            raise
                        node["availability"] = "unavailable"
                        node["last_error"] = _failure_details(
                            exc, operation, node["username"]
                        )
                        state["stack"].pop()
                        save()
                        announce(
                            f"[{node['username']}] Profile unavailable; continuing other branches"
                        )
                        continue
                    parent = node["parent"]
                    local = (
                        len(artists & top_artists(parent))
                        if parent is not None
                        else None
                    )
                    passes_local = len(artists) == 20 and (
                        local is None or local < overlap_threshold
                    )
                    similar = (
                        sum(
                            len(artists & top_artists(other)) >= overlap_threshold
                            for other in collected
                        )
                        if passes_local
                        else None
                    )
                    total = len(collected)
                    share = (
                        (similar / total if total else 0.0) if passes_local else None
                    )
                    if len(artists) < 20:
                        reason = "fewer_than_20_artists"
                    elif local is not None and local >= overlap_threshold:
                        reason = "local_overlap"
                    elif share > max_similar_share:
                        reason = "dataset_overlap"
                    else:
                        reason = "accepted"
                    node.update(
                        decision="accepted" if reason == "accepted" else "rejected",
                        reason=reason,
                        evaluated_at=storage._now(),
                        local_overlap=local,
                        similar_users=similar,
                        compared_users=total,
                        similar_user_share=share,
                        compared_usernames=sorted(collected) if passes_local else [],
                    )
                    save()
                    if reason == "accepted":
                        detail = "Accepted"
                    elif reason == "fewer_than_20_artists":
                        detail = f"Rejected: only {len(artists)}/20 distinct artists"
                    elif reason == "local_overlap":
                        detail = f"Rejected: local overlap {local}/20 artists"
                    else:
                        detail = f"Rejected: highly similar to {similar}/{total} collected users ({share:.1%})"
                    announce(f"[{node['username']}] {detail}")
                if node["decision"] == "rejected":
                    state["stack"].pop()
                    save()
                    continue
                if not node["extracted"]:
                    operation, active_username = "extract_history", node["username"]
                    try:
                        snapshot = storage.acquire_user_history(
                            lastfm=client_for_user(node["username"]),
                            paths=paths,
                            cutoff=datetime.fromtimestamp(state["cutoff_unix"], UTC),
                            notify=announce,
                        )
                    except Exception as exc:
                        if not _profile_unavailable(exc):
                            raise
                        node["availability"] = "unavailable"
                        node["last_error"] = _failure_details(
                            exc, operation, node["username"]
                        )
                        state["stack"].pop()
                        save()
                        announce(
                            f"[{node['username']}] History unavailable; continuing other branches"
                        )
                        continue
                    collected[key] = snapshot
                    node.update(
                        extracted=True,
                        user_id=snapshot.user_id,
                        extracted_at=storage._now(),
                    )
                    state["collected_users"] = len(collected)
                    save()
                    announce(
                        f"[{node['username']}] Discovery progress: {len(collected)}/{max_users} users complete"
                    )
                    if len(collected) >= max_users:
                        break
                if node["connections"] is None:
                    operation, active_username = "connections", node["username"]
                    try:
                        friends = _fetch_connections(
                            client_for_user(node["username"]), announce
                        )
                        node["connections_status"] = "available"
                    except Exception as exc:
                        if not (
                            _profile_unavailable(exc) or _inconsistent_connections(exc)
                        ):
                            raise
                        friends = []
                        node["connections_status"] = "unavailable"
                        node["connections_unavailable_reason"] = (
                            "inconsistent_pagination"
                            if _inconsistent_connections(exc)
                            else "profile_unavailable"
                        )
                        node["last_error"] = _failure_details(
                            exc, operation, node["username"]
                        )
                        announce(
                            f"[{node['username']}] Connections unavailable ({node['connections_unavailable_reason'].replace('_', ' ')}); continuing other branches"
                        )
                    connections = set()
                    for friend in friends:
                        friend_key = register(friend.username, key)
                        connections.add(friend_key)
                    candidates = sorted(connections)
                    random.Random(f"{random_seed}:{key}").shuffle(candidates)
                    node["connections"] = candidates
                    node["connections_observed_at"] = storage._now()
                    save()
                    if node["connections_status"] == "available":
                        announce(
                            f"[{node['username']}] Found {len(candidates)} following accounts"
                        )
                while node["cursor"] < len(node["connections"]):
                    candidate = node["connections"][node["cursor"]]
                    node["cursor"] += 1
                    if not users[candidate]["entered"]:
                        users[candidate]["entered"] = True
                        state["stack"].append(candidate)
                        save()
                        break
                else:
                    state["stack"].pop()
                    save()
            state["status"] = (
                "target_reached" if len(collected) >= max_users else "exhausted"
            )
            save()
            return state
        except BaseException as exc:
            # Reload the durable state in case the last save succeeded before raising.
            try:
                saved = storage._read_json(path) if path.exists() else state
                saved["status"] = (
                    "interrupted"
                    if isinstance(exc, (KeyboardInterrupt, SystemExit))
                    else "failed"
                )
                saved["last_error"] = _failure_details(exc, operation, active_username)
                saved["updated_at"] = storage._now()
                storage._atomic_json(path, saved)
            except OSError:
                pass
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover and collect Last.fm users.")
    parser.add_argument("--seeds", nargs="+", required=True)
    parser.add_argument("--max-users", type=int, default=50)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--overlap-threshold", type=int, default=10)
    parser.add_argument("--max-similar-share", type=float, default=0.2)
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_MULTI_USER_PATHS.data_dir
    )
    parser.add_argument("--min-interval-secs", type=float, default=1.0)
    args = parser.parse_args()
    load_dotenv()
    key = os.getenv("LASTFM_API_KEY")
    if not key:
        parser.error("Set LASTFM_API_KEY")
    http = HttpClient(user_agent="sonora", min_interval_secs=args.min_interval_secs)

    def client(username: str) -> LastFMClient:
        return LastFMClient(
            api_key=key, username=username, user_agent="sonora", http=http
        )

    state = discover_users(
        client_for_user=client,
        seeds=args.seeds,
        paths=DataPaths(args.data_dir),
        max_users=args.max_users,
        random_seed=args.random_seed,
        overlap_threshold=args.overlap_threshold,
        max_similar_share=args.max_similar_share,
        notify=storage._print_progress,
    )
    storage._print_progress(
        f"Discovery {state['status'].replace('_', ' ')} | {state['collected_users']}/{state['max_users']} users complete"
    )


if __name__ == "__main__":
    main()
