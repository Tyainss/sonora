from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import polars as pl

from sonora.data import acquire_lastfm as storage
from sonora.data.artist_identity import name_key
from sonora.data.curate_multi_user import MultiUserDataset
from sonora.data.paths import DEFAULT_MULTI_USER_PATHS, DataPaths


def discovery_summary(state: dict) -> dict:
    nodes = list(state.get("users", {}).values())
    evaluated = sum(node.get("decision") in {"accepted", "rejected"} for node in nodes)
    rejected = sum(node.get("decision") == "rejected" for node in nodes)
    return {
        "status": state.get("status", "not_started"),
        "target": state.get("max_users", 50),
        "discovered": len(nodes),
        "evaluated": evaluated,
        "accepted": sum(node.get("decision") == "accepted" for node in nodes),
        "rejected": rejected,
        "rejection_share": rejected / evaluated if evaluated else None,
        "collected": state.get("collected_users", 0),
    }


def rejection_counts(state: dict) -> pl.DataFrame:
    counts = Counter(
        node["reason"]
        for node in state.get("users", {}).values()
        if node.get("decision") == "rejected"
    )
    return pl.DataFrame(
        sorted(counts.items()),
        schema={"reason": pl.String, "users": pl.Int64},
        orient="row",
    )


def top_artist_overlaps(state: dict) -> pl.DataFrame:
    collected = {
        node["username"]: {name_key(a["artist_name"]) for a in node["top_artists"]}
        for node in state.get("users", {}).values()
        if node.get("extracted") and node.get("top_artists") is not None
    }
    rows = [
        (left, right, len(collected[left] & collected[right]))
        for left, right in combinations(sorted(collected), 2)
    ]
    return pl.DataFrame(
        rows,
        schema={
            "username_left": pl.String,
            "username_right": pl.String,
            "shared_top_artists": pl.Int64,
        },
        orient="row",
    )


def _optional_json(path: Path) -> dict | None:
    try:
        return storage._read_json(path)
    except FileNotFoundError:
        return None


def acquisition_progress(
    *, paths: DataPaths = DEFAULT_MULTI_USER_PATHS
) -> pl.DataFrame:
    """Read reported extraction state without scanning histories or changing them."""
    rows = []
    for directory in sorted(paths.raw_lastfm_users_dir.glob("*")):
        if not directory.is_dir():
            continue
        current = None
        if (directory / "current.json").is_file():
            pointer = storage._read_json(directory / "current.json")
            generation = storage._generation_directory(
                directory, pointer["generation_id"]
            )
            if (
                storage._sha256(generation / "manifest.json")
                != pointer["manifest_sha256"]
            ):
                raise ValueError("History manifest checksum differs")
            current = storage._read_json(generation / "manifest.json")
        pending = _optional_json(directory / "pending.json")
        failure = _optional_json(directory / "last_failure.json") or {}
        # A committed generation may still have a pending file awaiting cleanup.
        if current and pending and current["generation_id"] == pending["generation_id"]:
            pending = None
        active = pending or current
        if active is None:
            continue
        rows.append(
            {
                "username": active["username"],
                "status": "syncing"
                if pending and pending.get("operation") == "sync"
                else "collecting"
                if pending
                else "completed",
                "published_listens": current["record_count"] if current else 0,
                "saved_windows": len(active["windows"]),
                "saved_listens": sum(w["record_count"] for w in active["windows"]),
                "rejected_windows": len(active["rejected_windows"]),
                "last_full_extraction_at": current.get("last_full_extraction_at")
                if current
                else None,
                "last_successful_sync_at": current.get("last_successful_sync_at")
                if current
                else None,
                "last_failure_at": failure.get("failed_at"),
                "last_failure_type": failure.get("error_type"),
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            "username": pl.String,
            "status": pl.String,
            "published_listens": pl.Int64,
            "saved_windows": pl.Int64,
            "saved_listens": pl.Int64,
            "rejected_windows": pl.Int64,
            "last_full_extraction_at": pl.String,
            "last_successful_sync_at": pl.String,
            "last_failure_at": pl.String,
            "last_failure_type": pl.String,
        },
    )


@dataclass(frozen=True, slots=True)
class PilotAnalysis:
    summary: dict
    activity: pl.DataFrame
    artists: pl.DataFrame
    listener_distribution: pl.DataFrame
    metadata: pl.DataFrame


def analyze_listening_events(
    events: pl.DataFrame,
    *,
    users: pl.DataFrame,
    clean: pl.DataFrame,
    artists: pl.DataFrame,
) -> PilotAnalysis:
    """Describe a pinned dataset without treating repeated listens as invalid."""
    if users["user_id"].n_unique() != users.height:
        raise ValueError("User IDs must be unique")
    if events.height != clean.height:
        raise ValueError("Clean and curated listening-event counts differ")
    if events.filter(~pl.col("user_id").is_in(users["user_id"].implode())).height:
        raise ValueError("Listening events reference unknown users")
    counts = events.group_by("user_id", "artist_id").agg(pl.len().alias("listens"))
    activity = (
        users.join(
            events.group_by("user_id").agg(
                pl.len().alias("listens"),
                pl.col("artist_id").n_unique().alias("artists"),
                pl.col("listened_at").dt.date().n_unique().alias("active_days"),
                pl.col("listened_at").min().alias("first_listen"),
                pl.col("listened_at").max().alias("last_listen"),
            ),
            on="user_id",
            how="left",
            validate="1:1",
        )
        .with_columns(
            pl.col("listens", "artists", "active_days").fill_null(0),
        )
        .with_columns(
            (pl.col("listens") / events.height if events.height else pl.lit(0.0)).alias(
                "listen_share"
            ),
        )
        .sort("listens", descending=True)
    )
    artist_stats = (
        counts.group_by("artist_id")
        .agg(
            pl.len().alias("listeners"),
            pl.col("listens").sum(),
            (pl.col("listens").max() / pl.col("listens").sum()).alias(
                "largest_listener_share"
            ),
        )
        .join(artists, on="artist_id", how="left", validate="1:1")
        .sort("listeners", "listens", descending=True)
    )
    if artist_stats["canonical_name"].null_count():
        raise ValueError("Listening events reference unknown artists")
    distribution = (
        artist_stats.group_by("listeners")
        .agg(pl.len().alias("artists"))
        .sort("listeners")
    )
    shared = artist_stats.filter(pl.col("listeners") >= 2).height
    metadata = pl.DataFrame(
        {
            "column": clean.columns,
            "missing": [clean[column].null_count() for column in clean.columns],
        }
    ).with_columns(
        (
            pl.col("missing") / clean.height
            if clean.height
            else pl.lit(None, dtype=pl.Float64)
        ).alias("missing_share"),
    )
    return PilotAnalysis(
        summary={
            "users": users.height,
            "active_users": activity.filter(pl.col("listens") > 0).height,
            "listens": events.height,
            "artists": artist_stats.height,
            "shared_artists": shared,
            "shared_artist_share": shared / artist_stats.height
            if artist_stats.height
            else None,
            "largest_user_listen_share": activity["listen_share"].max(),
            "repeated_clean_rows": clean.height - clean.unique().height,
            "repeated_curated_rows": events.height - events.unique().height,
        },
        activity=activity,
        artists=artist_stats,
        listener_distribution=distribution,
        metadata=metadata,
    )


def analyze_dataset(dataset: MultiUserDataset) -> PilotAnalysis:
    users = pl.DataFrame(
        [
            {"user_id": source["user_id"], "username": source["username"]}
            for source in dataset.manifest["sources"]
        ],
        schema={"user_id": pl.String, "username": pl.String},
    )
    return analyze_listening_events(
        pl.read_parquet(dataset.paths.curated_listening_events),
        users=users,
        clean=pl.read_parquet(dataset.paths.listening_events_clean),
        artists=pl.read_parquet(dataset.paths.curated_artists),
    )
