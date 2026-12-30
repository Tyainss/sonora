"""Collect overall Last.fm artist rankings in a persistent random order."""

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import polars as pl
import requests
from dotenv import load_dotenv
from lastfm_export.clients.http import HttpClient
from lastfm_export.clients.lastfm import LastFMClient
from lastfm_export.errors import HttpRequestError

from sonora.data import acquire_lastfm as storage
from sonora.data.locking import writer_lock
from sonora.data.paths import DEFAULT_MULTI_USER_PATHS, DataPaths

SCHEMA = {
    "artist_name": pl.String,
    "playcount": pl.Int64,
    "rank": pl.Int64,
    "mbid": pl.String,
}
PAGE_SIZE = 500


class BudgetSpent(Exception):
    """Stop before issuing a request beyond the run limit."""


class RankingSession(requests.Session):
    """Count each transport attempt, including retries and recovery pages."""

    def __init__(self, limit, log):
        super().__init__()
        self.limit = limit
        self.log = log
        self.attempts = 0
        self.user_id = None
        self.page = None

    def request(self, method, url, **kwargs):
        if self.attempts >= self.limit:
            raise BudgetSpent
        params = kwargs["params"]
        self.page = params["page"]
        self.attempts += 1
        entry = {
            "attempt": self.attempts,
            "user_id": self.user_id,
            "page": params["page"],
            "size": params["limit"],
            "at": storage._now(),
        }
        # Redirects would bypass the attempt counter.
        kwargs["allow_redirects"] = False
        try:
            response = super().request(method, url, **kwargs)
            entry["status"] = response.status_code
            return response
        finally:
            with self.log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry) + "\n")


class RankingHttp(HttpClient):
    def get_response(self, *args, **kwargs):
        return super().get_response(*args, stop_on_long_retry_after=True, **kwargs)


def _directory(paths, username):
    key = storage._username_key(username)
    return (
        paths.raw_artist_rankings / "users" / hashlib.sha256(key.encode()).hexdigest()
    )


def _campaign(paths):
    file = paths.raw_artist_rankings / "campaign.json"
    if file.exists():
        campaign = storage._read_json(file)
        if campaign["schema_version"] != 1:
            raise ValueError("Unsupported ranking campaign")
        return campaign
    source = paths.raw_lastfm_dir / "discovery.json"
    raw = source.read_bytes()
    discovery = json.loads(raw)
    if discovery["schema_version"] != 1:
        raise ValueError("Unsupported discovery campaign")
    names = {}
    for key, node in discovery["users"].items():
        name = node["username"].strip()
        if key != storage._username_key(name):
            raise ValueError("Discovery identity mismatch")
        if not node["entered"] and not node["extracted"]:
            names[key] = name
    order = [names[k] for k in sorted(names)]
    random.Random(42).shuffle(order)
    campaign = {
        "schema_version": 1,
        "seed": 42,
        "order": order,
        "discovery_sha256": hashlib.sha256(raw).hexdigest(),
        "created_at": storage._now(),
    }
    storage._atomic_json(file, campaign)
    return campaign


def _collect(client, directory, record):
    notices = []
    try:
        artists = client.collect_user_ranking(
            "top_artists",
            period="overall",
            page_size=PAGE_SIZE,
            integrity_policy="strict",
            on_warning=notices.append,
        )
    except HttpRequestError as exc:
        if (
            exc.fatal
            or exc.retryable
            or exc.status_code == 429
            or exc.provider_code == 29
        ):
            raise
        record.update(provider_code=exc.provider_code, http_status=exc.status_code)
        if exc.provider_code in (6, 17) or exc.status_code == 404:
            return "unavailable"
        if (exc.message or "").startswith("Invalid user.getTopArtists response:"):
            record["issue"] = exc.message
            return "review"
        raise
    record["notices"] = notices
    if not artists:
        return "empty"
    frame = pl.DataFrame([a.to_record() for a in artists], schema=SCHEMA)
    record.update(rows=frame.height, plays=frame["playcount"].sum())
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / "artists.parquet"
    frame.write_parquet(file)
    record["sha256"] = storage._sha256(file)
    if frame["artist_name"].n_unique() != frame.height:
        record["issue"] = "Repeated artist name"
        return "review"
    if any(
        not a.artist_name.strip() or a.rank != i or a.playcount <= 0
        for i, a in enumerate(artists, 1)
    ):
        record["issue"] = "Blank name, missing rank or invalid play count"
        return "review"
    return "recovered" if notices else "complete"


def acquire(
    *,
    api_key: str,
    max_attempts: int,
    retry_deferred: bool = False,
    paths: DataPaths = DEFAULT_MULTI_USER_PATHS,
    notify=storage._print_progress,
):
    if type(max_attempts) is not int or max_attempts < 1 or not api_key.strip():
        raise ValueError("A positive attempt budget and API key are required")
    root = paths.raw_artist_rankings
    root.mkdir(parents=True, exist_ok=True)
    run_id = str(uuid4())
    run = root / "runs" / run_id
    with writer_lock(root / ".writer.lock"):
        campaign = _campaign(paths)
        run.mkdir(parents=True)
        counts = Counter()
        summary = {
            "run_id": run_id,
            "started_at": storage._now(),
            "budget": max_attempts,
            "retry_deferred": retry_deferred,
            "outcomes": counts,
            "status": "interrupted",
        }
        with RankingSession(max_attempts, run / "requests.ndjson") as session:
            http = RankingHttp(
                session=session, user_agent="sonora", min_interval_secs=1
            )
            previous_deferred = False
            try:
                for name in campaign["order"]:
                    if session.attempts >= max_attempts:
                        raise BudgetSpent
                    directory = _directory(paths, name)
                    manifest = directory / "manifest.json"
                    if manifest.exists():
                        continue
                    deferred = directory / "deferred.json"
                    if deferred.exists() != retry_deferred:
                        continue
                    if (storage._user_directory(name, paths) / "current.json").exists():
                        continue
                    start = session.attempts
                    session.user_id = (
                        storage._read_json(deferred)["user_id"]
                        if retry_deferred
                        else str(uuid4())
                    )
                    record = {
                        "schema_version": 1,
                        "run_id": run_id,
                        "user_id": session.user_id,
                        "username": name,
                        "started_at": storage._now(),
                        "lastfm_export": version("lastfm-export"),
                        "period": "overall",
                        "page_size": PAGE_SIZE,
                        "integrity_policy": "strict",
                    }
                    client = LastFMClient(
                        api_key=api_key, username=name, user_agent="sonora", http=http
                    )
                    try:
                        outcome = _collect(client, directory, record)
                    except HttpRequestError as exc:
                        # Allow one isolated server failure. A second consecutive
                        # failure may indicate a broader Last.fm outage.
                        if (
                            previous_deferred
                            or exc.fatal
                            or not exc.retryable
                            or exc.status_code != 500
                            or exc.attempts <= 1
                            or exc.provider_code in {11, 29}
                        ):
                            raise
                        outcome = "deferred"
                        record.update(
                            http_status=exc.status_code,
                            provider_code=exc.provider_code,
                            failed_page=session.page,
                        )
                    previous_deferred = outcome == "deferred"
                    record.update(
                        status=outcome,
                        attempts=session.attempts - start,
                        finished_at=storage._now(),
                    )
                    directory.mkdir(parents=True, exist_ok=True)
                    # The manifest commits a whole user. Uncommitted files are ignored.
                    storage._atomic_json(
                        deferred if previous_deferred else manifest, record
                    )
                    counts[outcome] += 1
                    notify(
                        f"{session.attempts}/{max_attempts} attempts | {dict(counts)}"
                    )
                summary["status"] = "exhausted"
            except HttpRequestError as exc:
                summary.update(
                    http_status=exc.status_code,
                    provider_code=exc.provider_code,
                    unfinished_user_id=session.user_id,
                )
                notify(
                    f"Stopped after {session.attempts}/{max_attempts} attempts. See {run}"
                )
                raise
            except BudgetSpent:
                summary["status"] = "budget"
            finally:
                summary.update(attempts=session.attempts, finished_at=storage._now())
                storage._atomic_json(run / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retry-deferred",
        action="store_true",
        help="Retry only deferred rankings from page one, skipping finished accounts",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        required=True,
        help="HTTP attempts for this invocation, including retries",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_MULTI_USER_PATHS.data_dir
    )
    args = parser.parse_args()
    load_dotenv()
    key = os.getenv("LASTFM_API_KEY")
    if not key:
        parser.error("Set LASTFM_API_KEY")
    print(
        json.dumps(
            acquire(
                api_key=key,
                max_attempts=args.max_attempts,
                retry_deferred=args.retry_deferred,
                paths=DataPaths(args.data_dir),
            )
        )
    )


if __name__ == "__main__":
    main()
