"""Publish user-artist counts from verified overall rankings, without API calls."""

import argparse
from pathlib import Path
from uuid import uuid4

import polars as pl

from sonora.data import acquire_lastfm as storage
from sonora.data.acquire_artist_rankings import SCHEMA, _directory
from sonora.data.curate_artists import _validate_artist_tables
from sonora.data.curate_multi_user import MultiUserDataset, read_multi_user_dataset
from sonora.data.locking import writer_lock
from sonora.data.paths import DEFAULT_MULTI_USER_PATHS, DataPaths

TABLES = ("curated_artists", "curated_artist_aliases", "curated_user_artists")


def read_artist_rankings(*, paths=DEFAULT_MULTI_USER_PATHS):
    root = paths.artist_rankings
    pointer = root / "current.json"
    if not pointer.exists():
        return None
    current = storage._read_json(pointer)
    directory = storage._generation_directory(root, current["generation_id"])
    file = directory / "manifest.json"
    if storage._sha256(file) != current["manifest_sha256"]:
        raise ValueError("Ranking manifest checksum mismatch")
    manifest = storage._read_json(file)
    dataset = MultiUserDataset(directory, manifest)
    if (
        manifest["generation_id"] != current["generation_id"]
        or manifest["schema_version"] != 1
    ):
        raise ValueError("Invalid ranking dataset identity")
    for name in TABLES:
        if (
            storage._sha256(getattr(dataset.paths, name))
            != manifest["tables"][name]["sha256"]
        ):
            raise ValueError(f"Checksum mismatch for {name}")
    return dataset


def _sources(paths, detailed):
    known = {storage._username_key(s["username"]) for s in detailed.manifest["sources"]}
    ids = {s["user_id"] for s in detailed.manifest["sources"]}
    for file in sorted((paths.raw_artist_rankings / "users").glob("*/manifest.json")):
        m = storage._read_json(file)
        if m["status"] in {"empty", "unavailable", "review"}:
            continue
        name = m["username"]
        key = storage._username_key(name)
        if (
            m["status"] not in {"complete", "recovered"}
            or m["period"] != "overall"
            or m["schema_version"] != 1
            or m["integrity_policy"] != "strict"
            or _directory(paths, name) != file.parent
            or key in known
            or m["user_id"] in ids
        ):
            raise ValueError("Conflicting ranking source")
        known.add(key)
        ids.add(m["user_id"])
        data = file.parent / "artists.parquet"
        if storage._sha256(data) != m["sha256"]:
            raise ValueError("Ranking checksum mismatch")
        yield (
            data,
            {
                "user_id": m["user_id"],
                "manifest_sha256": storage._sha256(file),
                "directory": file.parent.name,
                "rows": m["rows"],
                "plays": m["plays"],
            },
        )


def _read(data, source):
    frame = pl.read_parquet(data)
    if (
        dict(frame.schema) != SCHEMA
        or not frame.height
        or frame.height != source["rows"]
        or frame["playcount"].sum() != source["plays"]
        or frame["playcount"].min() < 1
        or not frame["playcount"].is_sorted(descending=True)
        or frame["artist_name"].n_unique() != frame.height
        or any(frame.drop("mbid").null_count().row(0))
        or frame["artist_name"].str.strip_chars().eq("").any()
        or not frame["rank"].equals(pl.Series(range(1, frame.height + 1)))
    ):
        raise ValueError("Invalid ranking contents")
    return frame.select(
        pl.lit(source["user_id"]).alias("user_id"),
        pl.col("artist_name").alias("observed_artist_name"),
        "playcount",
    )


def _identities(rows, detailed, previous):
    artists = pl.read_parquet(detailed.paths.curated_artists)
    aliases = pl.read_parquet(detailed.paths.curated_artist_aliases)
    if previous:
        old = pl.read_parquet(previous.paths.curated_artists)
        artists = pl.concat([artists, old.join(artists, on="artist_id", how="anti")])
        aliases = pl.concat(
            [aliases, pl.read_parquet(previous.paths.curated_artist_aliases)]
        ).unique()
    _validate_artist_tables(artists, aliases)
    names = (
        rows.select("observed_artist_name")
        .unique()
        .join(aliases, on="observed_artist_name", how="anti")
    )
    new = names.with_columns(
        pl.Series(
            "artist_id", [str(uuid4()) for _ in range(names.height)], dtype=pl.String
        )
    )
    aliases = pl.concat([aliases, new]).sort("observed_artist_name")
    artists = pl.concat(
        [
            artists,
            new.select(
                "artist_id", pl.col("observed_artist_name").alias("canonical_name")
            ),
        ]
    ).sort("artist_id")
    _validate_artist_tables(artists, aliases)
    return artists, aliases


def build_artist_rankings(*, paths=DEFAULT_MULTI_USER_PATHS):
    root = paths.artist_rankings
    root.mkdir(parents=True, exist_ok=True)
    with writer_lock(root / ".writer.lock"):
        detailed = read_multi_user_dataset(paths=paths)
        if detailed is None:
            raise ValueError("A published detailed dataset is required")
        previous = read_artist_rankings(paths=paths)
        inputs = list(_sources(paths, detailed))
        if not inputs:
            raise ValueError("No complete rankings")
        sources = [s for _, s in inputs]
        identity = storage._sha256(detailed.directory / "manifest.json")
        if previous:
            old = previous.manifest["sources"]
            if not {s["manifest_sha256"] for s in old} <= {
                s["manifest_sha256"] for s in sources
            }:
                raise ValueError("A previously published ranking is missing or changed")
            if old == sources and previous.manifest["identity_source"] == identity:
                return previous
        rows = pl.concat([_read(data, s) for data, s in inputs])
        artists, aliases = _identities(rows, detailed, previous)
        pairs = (
            rows.join(aliases, on="observed_artist_name", how="left", validate="m:1")
            .group_by("user_id", "artist_id")
            .agg(pl.col("playcount").sum().alias("listens"))
            .sort("user_id", "artist_id")
        )
        totals = dict(
            pairs.group_by("user_id").agg(pl.col("listens").sum()).iter_rows()
        )
        if pairs["artist_id"].null_count() or totals != {
            s["user_id"]: s["plays"] for s in sources
        }:
            raise ValueError("Ranking totals changed during curation")
        generation = str(uuid4())
        directory = storage._generation_directory(root, generation)
        destination = DataPaths(directory)
        destination.curated_dir.mkdir(parents=True)
        tables = {}
        for name, frame in zip(TABLES, (artists, aliases, pairs), strict=True):
            file = getattr(destination, name)
            frame.write_parquet(file)
            tables[name] = {"sha256": storage._sha256(file)}
        manifest = {
            "schema_version": 1,
            "generation_id": generation,
            "created_at": storage._now(),
            "identity_source": identity,
            "sources": sources,
            "tables": tables,
            "record_count": pairs.height,
        }
        storage._atomic_json(directory / "manifest.json", manifest)
        storage._atomic_json(
            root / "current.json",
            {
                "schema_version": 1,
                "generation_id": generation,
                "manifest_sha256": storage._sha256(directory / "manifest.json"),
            },
        )
        return MultiUserDataset(directory, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_MULTI_USER_PATHS.data_dir
    )
    dataset = build_artist_rankings(paths=DataPaths(parser.parse_args().data_dir))
    print(
        f"{len(dataset.manifest['sources'])} users | {dataset.manifest['record_count']:,} interactions | {dataset.directory}"
    )


if __name__ == "__main__":
    main()
