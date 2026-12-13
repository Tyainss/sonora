"""Dated listening interactions from a pinned multi-user snapshot."""

import hashlib
import json
from pathlib import Path

import polars as pl

from sonora.data.paths import DataPaths


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_interactions(paths: DataPaths) -> tuple[pl.DataFrame, dict]:
    manifest_path = paths.data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["schema_version"] != 2:
        raise ValueError("Expected multi-user snapshot schema 2")
    hashes = {}
    for table in ("curated_artists", "curated_listening_events"):
        hashes[table] = digest(getattr(paths, table))
        if hashes[table] != manifest["tables"][table]["sha256"]:
            raise ValueError(f"Checksum mismatch for {table}")
    artists = pl.read_parquet(paths.curated_artists, columns=["artist_id"])
    if artists["artist_id"].null_count() or artists.n_unique() != artists.height:
        raise ValueError("Invalid canonical artist IDs")
    events = pl.scan_parquet(paths.curated_listening_events)
    if events.collect_schema()["listened_at"] != pl.Datetime("us", "UTC"):
        raise ValueError("Expected UTC listening timestamps")
    pairs = (
        events.group_by("user_id", "artist_id")
        .agg(
            pl.len().alias("listens"),
            pl.col("listened_at").dt.date().n_unique().alias("active_days"),
            pl.col("listened_at").null_count().alias("undated"),
        )
        .collect()
    )
    if (
        pairs.is_empty()
        or pairs["undated"].sum()
        or pairs["listens"].sum() != manifest["record_count"]
    ):
        raise ValueError("Invalid dated listening history")
    if pairs.join(artists, on="artist_id", how="anti").height:
        raise ValueError("Unknown artist ID")
    expected = {
        s["user_id"]: s["record_count"] - s["undated_record_count"]
        for s in manifest["sources"]
    }
    observed = dict(pairs.group_by("user_id").agg(pl.col("listens").sum()).iter_rows())
    if (
        len(expected) != len(manifest["sources"])
        or None in expected
        or observed != {u: n for u, n in expected.items() if n}
    ):
        raise ValueError("User histories differ from manifest")
    return pairs.drop("undated"), {
        "generation_id": manifest["generation_id"],
        "manifest_sha256": digest(manifest_path),
        "source_sha256": hashes,
    }


def eligible_queries(pairs: pl.DataFrame) -> pl.DataFrame:
    """Rank the full history before applying the ten-listen minimum."""
    rank = pl.col("listens").rank(method="min", descending=True).over("user_id")
    cutoff = (pl.len().over("user_id") + 4) // 5
    return (
        pairs.filter((rank <= cutoff) & (pl.col("listens") >= 10))
        .select("user_id", "artist_id")
        .sort("user_id", "artist_id")
    )
