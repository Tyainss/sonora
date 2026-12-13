import argparse
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import polars as pl

from sonora.data import acquire_lastfm as storage
from sonora.data.clean_listening_events import (
    _validate_clean_events,
    clean_listening_events,
)
from sonora.data.curate_artists import build_curated_artist_tables
from sonora.data.curate_listening_events import build_curated_listening_events
from sonora.data.curate_tracks import build_curated_track_tables
from sonora.data.locking import writer_lock
from sonora.data.paths import DEFAULT_DATA_PATHS, DEFAULT_MULTI_USER_PATHS, DataPaths

_RAW_SCHEMA = {
    "artist_name": pl.String,
    "track_name": pl.String,
    "album_name": pl.String,
    "timestamp_unix": pl.Int64,
    "mbid": pl.String,
    "raw": pl.Struct(
        {
            "artist": pl.Struct({"mbid": pl.String}),
            "album": pl.Struct({"mbid": pl.String}),
        }
    ),
}
_IDENTITY_TABLES = (
    "curated_artists",
    "curated_artist_aliases",
    "curated_tracks",
    "curated_track_aliases",
)
_TABLES = ("listening_events_clean", *_IDENTITY_TABLES, "curated_listening_events")
_ALL_TABLES = (*_TABLES, "undated_listening_events")
_DATED_HISTORY_START = int(datetime(2002, 1, 1, tzinfo=UTC).timestamp())
_UNDATED_SCHEMA = {
    "user_id": pl.String,
    "artist_name": pl.String,
    "track_name": pl.String,
    "album_name": pl.String,
    "mbid": pl.String,
    "timestamp_unix": pl.Int64,
    "listened_at": pl.Datetime("us", "UTC"),
    "date_status": pl.String,
}


@dataclass(frozen=True, slots=True)
class MultiUserDataset:
    directory: Path
    manifest: dict

    @property
    def paths(self) -> DataPaths:
        return DataPaths(self.directory)


def read_multi_user_dataset(
    *,
    paths: DataPaths = DEFAULT_MULTI_USER_PATHS,
) -> MultiUserDataset | None:
    root = paths.data_dir / "datasets"
    pointer_path = root / "current.json"
    if not pointer_path.exists():
        return None
    pointer = storage._read_json(pointer_path)
    if pointer["schema_version"] not in {1, 2}:
        raise ValueError("Unsupported multi-user dataset schema")
    directory = storage._generation_directory(root, pointer["generation_id"])
    if storage._sha256(directory / "manifest.json") != pointer["manifest_sha256"]:
        raise ValueError("Dataset manifest checksum differs")
    manifest = storage._read_json(directory / "manifest.json")
    if (
        manifest["schema_version"] != pointer["schema_version"]
        or manifest["generation_id"] != pointer["generation_id"]
    ):
        raise ValueError("Dataset identity differs")
    dataset = MultiUserDataset(directory, manifest)
    for name in _ALL_TABLES if manifest["schema_version"] == 2 else _TABLES:
        if (
            storage._sha256(getattr(dataset.paths, name))
            != manifest["tables"][name]["sha256"]
        ):
            raise ValueError(f"Dataset table checksum differs: {name}")
    return dataset


def _build_clean_events(
    snapshots: list[storage.UserSnapshot], paths: DataPaths
) -> tuple[int, dict[str, int]]:
    paths.interim_dir.mkdir(parents=True)
    count = 0
    undated_counts = {}
    undated_batches = []
    with TemporaryDirectory(dir=paths.interim_dir) as temporary:
        batches = []
        for snapshot in snapshots:
            user_count = 0
            undated_count = 0
            for window, file in zip(
                snapshot.manifest["windows"], snapshot.files, strict=True
            ):
                if not file.stat().st_size:
                    if window["record_count"]:
                        raise ValueError(
                            "Empty history chunk has a nonzero record count"
                        )
                    continue
                raw = pl.read_ndjson(file, schema=_RAW_SCHEMA)
                if raw.height != window["record_count"]:
                    raise ValueError("History chunk record count differs")
                undated = raw.filter(pl.col("timestamp_unix") < _DATED_HISTORY_START)
                if not undated.is_empty():
                    undated_batches.append(
                        undated.with_columns(
                            pl.lit(snapshot.user_id).alias("user_id"),
                            pl.lit(None, dtype=pl.Datetime("us", "UTC")).alias(
                                "listened_at"
                            ),
                            pl.lit("before_lastfm_start").alias("date_status"),
                        ).select(list(_UNDATED_SCHEMA))
                    )
                    undated_count += undated.height
                    raw = raw.filter(pl.col("timestamp_unix") >= _DATED_HISTORY_START)
                if raw.is_empty():
                    continue
                cleaned = clean_listening_events(
                    raw.lazy(),
                    user_id=snapshot.user_id,
                    deduplicate=False,
                ).collect()
                _validate_clean_events(cleaned)
                batch = Path(temporary) / f"{len(batches)}.parquet"
                cleaned.write_parquet(batch)
                batches.append(batch)
                user_count += cleaned.height
            if user_count + undated_count != snapshot.manifest["record_count"]:
                raise ValueError("User history record count differs")
            count += user_count
            undated_counts[snapshot.user_id] = undated_count
        if not count:
            raise ValueError("Collected histories contain no listening events")
        pl.concat([pl.scan_parquet(batch) for batch in batches]).sink_parquet(
            paths.listening_events_clean
        )
    paths.curated_dir.mkdir(parents=True, exist_ok=True)
    undated = (
        pl.concat(undated_batches)
        if undated_batches
        else pl.DataFrame(schema=_UNDATED_SCHEMA)
    )
    undated.write_parquet(paths.undated_listening_events)
    return count, undated_counts


def _canonical_identity_source(paths: DataPaths | None) -> dict | None:
    if paths is None:
        return None
    return {name: storage._sha256(getattr(paths, name)) for name in _IDENTITY_TABLES}


def _extend_identity_tables(
    previous: DataPaths, canonical: DataPaths, destination: DataPaths
) -> None:
    """Combine compatible identity mappings without replacing established IDs."""
    keys = {
        "curated_artists": ["artist_id"],
        "curated_artist_aliases": ["observed_artist_name"],
        "curated_tracks": ["track_id"],
        "curated_track_aliases": ["artist_id", "observed_track_name"],
    }
    for name, key in keys.items():
        current = pl.read_parquet(getattr(canonical, name))
        existing = pl.read_parquet(getattr(previous, name))
        combined = pl.concat([current, existing])
        mappings = (
            combined.drop("canonical_name")
            if "canonical_name" in combined.columns
            else combined
        )
        if mappings.unique().select(pl.struct(key).is_duplicated().any()).item():
            raise ValueError(
                f"Conflicting canonical identities in {name}; resolve the conflict "
                "or explicitly rebuild with rebase_identities=True"
            )
        combined.unique(subset=key, keep="first", maintain_order=True).write_parquet(
            getattr(destination, name)
        )


def build_multi_user_dataset(
    *,
    paths: DataPaths = DEFAULT_MULTI_USER_PATHS,
    identity_paths: DataPaths | None = DEFAULT_DATA_PATHS,
    rebase_identities: bool = False,
) -> MultiUserDataset:
    """Curate pinned full histories together and atomically publish all tables.

    Duplicate listens are preserved. Existing curation rules are reused, with
    canonical IDs seeded from the shared identity tables and carried forward
    from compatible multi-user snapshots.
    """
    root = paths.data_dir / "datasets"
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".writer.lock"
    with writer_lock(lock):
        previous = read_multi_user_dataset(paths=paths)
        snapshots = list(storage.iter_completed_users(paths=paths))
        if not snapshots:
            raise ValueError("No completed full histories are available")
        if len({snapshot.user_id for snapshot in snapshots}) != len(snapshots):
            raise ValueError("Collected users must have distinct Sonora user IDs")
        canonical_source = _canonical_identity_source(identity_paths)
        previous_source = (
            previous.manifest.get("canonical_identity_source") if previous else None
        )
        if (
            previous_source is not None
            and canonical_source is None
            and not rebase_identities
        ):
            raise ValueError(
                "Cannot remove the canonical identity source without rebasing"
            )
        use_previous = (
            previous is not None
            and not rebase_identities
            and (previous_source is not None or canonical_source is None)
        )
        seed_paths = previous.paths if use_previous else identity_paths
        generation_id = str(uuid4())
        directory = storage._generation_directory(root, generation_id)
        build_paths = DataPaths(directory)
        record_count, undated_counts = _build_clean_events(snapshots, build_paths)
        if use_previous and canonical_source != previous_source:
            assert identity_paths is not None
            _extend_identity_tables(previous.paths, identity_paths, build_paths)
        elif seed_paths is not None:
            for name in _IDENTITY_TABLES:
                shutil.copyfile(getattr(seed_paths, name), getattr(build_paths, name))
        if _canonical_identity_source(identity_paths) != canonical_source:
            raise ValueError("Canonical identity source changed during build")
        if (
            not use_previous
            and _canonical_identity_source(
                build_paths if seed_paths is not None else None
            )
            != canonical_source
        ):
            raise ValueError("Canonical identity source changed during build")
        build_curated_artist_tables(paths=build_paths, keep_unmatchable_names=True)
        build_curated_track_tables(paths=build_paths)
        build_curated_listening_events(paths=build_paths)
        if (
            pl.scan_parquet(build_paths.curated_listening_events)
            .select(pl.len())
            .collect()
            .item()
            != record_count
        ):
            raise ValueError("Curation changed the listening-event count")
        manifest = {
            "schema_version": 2,
            "generation_id": generation_id,
            "created_at": storage._now(),
            "record_count": record_count,
            "undated_record_count": sum(undated_counts.values()),
            "dated_history_min_unix": _DATED_HISTORY_START,
            "deduplicate": False,
            "canonical_identity_source": canonical_source,
            "identity_source": {
                "generation_id": previous.manifest["generation_id"],
                "manifest_sha256": storage._sha256(
                    previous.directory / "manifest.json"
                ),
            }
            if use_previous
            else None,
            "sources": [
                {
                    "username": snapshot.manifest["username"],
                    "user_id": snapshot.user_id,
                    "generation_id": snapshot.manifest["generation_id"],
                    "manifest_sha256": storage._sha256(
                        snapshot.directory / "manifest.json"
                    ),
                    "record_count": snapshot.manifest["record_count"],
                    "undated_record_count": undated_counts[snapshot.user_id],
                    "coverage": snapshot.manifest["plan"],
                }
                for snapshot in snapshots
            ],
            "software": {
                "sonora": version("sonora"),
                "lastfm_export": version("lastfm-export"),
                "polars": pl.__version__,
                "builder_sha256": storage._sha256(Path(__file__)),
            },
            "tables": {
                name: {"sha256": storage._sha256(getattr(build_paths, name))}
                for name in _ALL_TABLES
            },
        }
        storage._atomic_json(directory / "manifest.json", manifest)
        storage._atomic_json(
            root / "current.json",
            {
                "schema_version": 2,
                "generation_id": generation_id,
                "manifest_sha256": storage._sha256(directory / "manifest.json"),
            },
        )
        return MultiUserDataset(directory, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the multi-user listening dataset."
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_MULTI_USER_PATHS.data_dir
    )
    parser.add_argument(
        "--identity-data-dir", type=Path, default=DEFAULT_DATA_PATHS.data_dir
    )
    parser.add_argument("--rebase-identities", action="store_true")
    args = parser.parse_args()
    dataset = build_multi_user_dataset(
        paths=DataPaths(args.data_dir),
        identity_paths=DataPaths(args.identity_data_dir),
        rebase_identities=args.rebase_identities,
    )
    print(
        f"Dataset ready: {dataset.manifest['record_count']:,} dated listens, "
        f"{dataset.manifest['undated_record_count']:,} undated records in {dataset.directory}"
    )


if __name__ == "__main__":
    main()
