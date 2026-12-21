"""Benchmark artist exports. The command line runs only the offline pilot audit."""

import argparse
import json
import math
import random
import time
from datetime import UTC, datetime
from importlib.metadata import version
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from uuid import UUID

import polars as pl
from lastfm_export.clients.lastfm import LastFMClient
from lastfm_export.errors import HttpRequestError
from lastfm_export.models import UserTopArtist

from sonora.data.artist_export_analysis import audit_pilot, select_sample
from sonora.data.benchmark_lastfm import (
    BenchmarkHttpClient,
    _request_stats,
    _write_json,
)
from sonora.data.paths import DEFAULT_MULTI_USER_PATHS

PAGE_SIZE = 500
_SCHEMA = {
    "artist_name": pl.String,
    "playcount": pl.Int64,
    "rank": pl.Int64,
    "mbid": pl.String,
}


class AttemptLimitReached(RuntimeError):
    """The run has spent its entire HTTP budget, including retries."""


class ArtistBenchmarkHttp(BenchmarkHttpClient):
    """Share one recorder, request budget and pacing across users."""

    def __init__(self, *, log: Path, attempts: int = 120):
        super().__init__(log=log)
        self.remaining = attempts
        self.pages = []

    def _count_attempt(self):
        if self.remaining <= 0:
            raise AttemptLimitReached
        self.remaining -= 1

    def get_response(self, *args, **kwargs):
        response = super().get_response(
            *args,
            **kwargs,
            before_request=self._count_attempt,
            stop_on_long_retry_after=True,
        )
        payload = response.payload
        block = payload.get("topartists") if isinstance(payload, dict) else None
        if isinstance(block, dict):
            attrs = block.get("@attr")
            items = block.get("artist")
            self.pages.append(
                {
                    "requested_page": kwargs["params"]["page"],
                    "rows": len(items)
                    if isinstance(items, list)
                    else int(isinstance(items, dict)),
                    **(
                        {
                            k: attrs.get(k)
                            for k in ("page", "perPage", "totalPages", "total")
                        }
                        if isinstance(attrs, dict)
                        else {}
                    ),
                }
            )
        return response


def _ndjson(artists, include_raw):
    for artist in artists:
        row = artist.to_record(include_raw=include_raw)
        yield (json.dumps(row, ensure_ascii=False) + "\n").encode()


def _frame(artists):
    return pl.DataFrame([a.to_record() for a in artists], schema=_SCHEMA)


def benchmark_user(client: LastFMClient, *, out: Path) -> dict:
    """Drain one overall ranking into a fresh directory. The caller supplies the client."""
    http = client.http
    if not isinstance(http, ArtistBenchmarkHttp):
        raise TypeError("Expected ArtistBenchmarkHttp")
    out.mkdir()
    http.recorder.strategy = out.name
    http.pages = []
    report = {
        "started_at": datetime.now(UTC).isoformat(),
        "period": "overall",
        "page_size": PAGE_SIZE,
        "package": version("lastfm-export"),
        "pages": http.pages,
        "status": "failed",
    }
    start = time.perf_counter()
    try:
        try:
            # The diagnostic benchmark needs the original rows for comparison.
            warnings = []
            artists = list(
                client.iter_user_top_artists(
                    period="overall",
                    page_size=PAGE_SIZE,
                    integrity_policy="warn",
                    on_warning=warnings.append,
                )
            )
            report["warnings"] = warnings
        finally:
            report["collection_seconds"] = time.perf_counter() - start
        repeats = len(artists) - len({a.artist_name for a in artists})
        rank_gaps = sum(
            a.rank is not None and a.rank != i for i, a in enumerate(artists, 1)
        )
        increases = sum(b.playcount > a.playcount for a, b in pairwise(artists))
        zeros = sum(a.playcount == 0 for a in artists)
        for include_raw, name in [(True, "raw"), (False, "normalized")]:
            with (out / f"{name}.ndjson").open("xb") as stream:
                stream.writelines(_ndjson(artists, include_raw))
        _frame(artists).write_parquet(out / "artists.parquet")
        report.update(
            status="review"
            if repeats or rank_gaps or increases or zeros
            else "collected",
            records=len(artists),
            plays=sum(a.playcount for a in artists),
            duplicate_names=repeats,
            rank_gaps=rank_gaps,
            playcount_increases=increases,
            zero_counts=zeros,
            bytes={p.name: p.stat().st_size for p in out.iterdir()},
        )
    except (HttpRequestError, AttemptLimitReached) as exc:
        report.update(
            error_type=type(exc).__name__,
            provider_code=getattr(exc, "provider_code", None),
        )
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - start
        report.update(_request_stats(http.recorder.log, out.name))
        _write_json(out / "report.json", report)
    return report


def _synthetic_sizes(count: int, singles: int, rng: random.Random) -> dict:
    """Illustrative payloads only. Measure each encoding independently in memory."""
    artists = []
    for rank in range(1, count + 1):
        name = rng.randbytes(8).hex()
        mbid = str(UUID(int=rng.getrandbits(128))) if rng.random() < 0.5 else None
        plays = 1 if rank > count - singles else 1 + (count - singles) // rank
        raw = {
            "name": name,
            "playcount": str(plays),
            "mbid": mbid or "",
            "@attr": {"rank": str(rank)},
            "url": f"https://www.last.fm/music/{name}",
            "streamable": "0",
            "image": [
                {"size": size, "#text": "https://example.invalid/" + "x" * 50}
                for size in ("small", "medium", "large", "extralarge", "mega")
            ],
        }
        artists.append(UserTopArtist(name, plays, rank, mbid, raw))
    buffer = BytesIO()
    _frame(artists).write_parquet(buffer)
    # Measure interactions separately from shared artist and alias tables.
    identity = random.Random(count)
    pairs = BytesIO()
    pl.DataFrame(
        {
            "user_id": str(UUID(int=identity.getrandbits(128))),
            "artist_id": [str(UUID(int=identity.getrandbits(128))) for _ in artists],
            "listens": [a.playcount for a in artists],
        }
    ).write_parquet(pairs)
    return {
        "synthetic_raw_bytes": sum(map(len, _ndjson(artists, True))),
        "synthetic_normalized_bytes": sum(map(len, _ndjson(artists, False))),
        "synthetic_parquet_bytes": buffer.tell(),
        "synthetic_pair_bytes": pairs.tell(),
    }


def project_costs(profiles: pl.DataFrame) -> pl.DataFrame:
    """Scale per-user costs, keeping the large-library sensitivity case separate."""
    rows = []
    for scenario, population in [
        ("pilot", profiles),
        (
            "largest_quarter",
            profiles.top_k(math.ceil(profiles.height / 4), by=["artists", "user_id"]),
        ),
    ]:
        for users in (100, 500, 1000, 5000, 10000):
            requests = math.ceil(users * population["estimated_pages"].mean())
            rows.append(
                {
                    "scenario": scenario,
                    "users": users,
                    "ranking_requests": requests,
                    "hours_at_1s": requests / 3600,
                    "hours_at_2s": requests * 2 / 3600,
                    **{
                        key: round(users * population[key].mean())
                        for key in (
                            "synthetic_raw_bytes",
                            "synthetic_normalized_bytes",
                            "synthetic_parquet_bytes",
                            "synthetic_pair_bytes",
                            "raw_bytes",
                            "original_pages",
                        )
                    },
                }
            )
    return pl.DataFrame(rows)


def run_offline(evaluation: Path, out: Path):
    if out.resolve().is_relative_to(DEFAULT_MULTI_USER_PATHS.data_dir.resolve()):
        raise ValueError("Choose an output outside the multi-user data directory")
    if out.exists():
        raise FileExistsError(out)
    users, inventory = audit_pilot(DEFAULT_MULTI_USER_PATHS, evaluation)
    rng = random.Random(42)
    sizes = pl.DataFrame(
        [
            _synthetic_sizes(count, singles, rng)
            for count, singles in users.select(
                "artists", "single_listen_artists"
            ).iter_rows()
        ]
    )
    profiles = users.hstack(sizes).with_columns(
        ((pl.col("artists") + PAGE_SIZE - 1) // PAGE_SIZE).alias("estimated_pages")
    )
    out.mkdir(parents=True, exist_ok=False)
    profiles.write_parquet(out / "profiles.parquet")
    select_sample(profiles).write_parquet(out / "sample.parquet")
    project_costs(profiles).write_parquet(out / "projections.parquet")
    _write_json(
        out / "inventory.json",
        {
            **inventory,
            "mode": "offline",
            "page_size": PAGE_SIZE,
            "seed": 42,
            "package": version("lastfm-export"),
            "polars": pl.__version__,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run_offline(args.evaluation, args.out)
