"""Offline accounting for full histories and comparisons with artist rankings."""

import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import polars as pl

from sonora.data import acquire_lastfm as storage
from sonora.data.paths import DataPaths


def _bytes(directory: Path) -> int:
    with os.scandir(directory) as entries:
        return sum(
            _bytes(Path(entry.path)) if entry.is_dir() else entry.stat().st_size
            for entry in entries
        )


def _artist_counts(evaluation: Path, manifest_hash: str) -> dict:
    run = json.loads((evaluation / "run.json").read_bytes())
    if (
        run["manifest_sha256"] != manifest_hash
        or run["query_min"] < 2
        or run["recall_min"] != 2
    ):
        raise ValueError("Expected an evaluation of this pilot with repeat queries")
    # Full-view targets exclude the query, which itself always has repeat plays.
    counts = (
        pl.read_parquet(
            evaluation / "query_metrics.parquet",
            columns=["user_id", "view", "targets", "repeat_targets"],
        )
        .filter(pl.col("view") == "full")
        .drop("view")
        .unique()
    )
    if counts["user_id"].n_unique() != counts.height:
        raise ValueError("Inconsistent library sizes across queries")
    return {
        user: (targets + 1, targets - repeats)
        for user, targets, repeats in counts.iter_rows()
    }


def _history(source: dict, paths: DataPaths, dated_start: int) -> dict:
    directory = storage._user_directory(source["username"], paths)
    generation = storage._generation_directory(directory, source["generation_id"])
    path = generation / "manifest.json"
    if storage._sha256(path) != source["manifest_sha256"]:
        raise ValueError("Pilot source manifest checksum differs")
    history = storage._read_json(path)
    windows = history["windows"]
    if (
        history["user_id"] != source["user_id"]
        or history["generation_id"] != source["generation_id"]
        or history["state"] != "completed"
        or history["plan"]["scope"] != "full"
        or storage._missing_ranges(history)
        or history["record_count"] != source["record_count"]
        or sum(w["record_count"] for w in windows) != source["record_count"]
    ):
        raise ValueError("History does not match the pilot")
    with os.scandir(generation / "chunks") as entries:
        sizes = {entry.name: entry.stat().st_size for entry in entries}
    filenames = {w["file"] for w in windows}
    if len(filenames) != len(windows) or not filenames <= sizes.keys():
        raise ValueError("Missing or repeated chunk file")

    # A sync copies older windows. Its runtime covers only the refresh.
    original = history
    while original.get("operation") == "sync":
        parent = storage._generation_directory(
            directory, original["base_generation_id"]
        )
        previous = storage._read_json(parent / "manifest.json")
        if (
            previous["user_id"] != history["user_id"]
            or previous["generation_id"] != parent.name
            or previous["state"] != "completed"
            or previous["plan"]["to_unix"] > original["plan"]["to_unix"]
            or previous["created_at"] >= original["created_at"]
        ):
            raise ValueError("Invalid acquisition lineage")
        original = previous
    start = datetime.fromisoformat(original["created_at"])
    end = datetime.fromisoformat(original["completed_at"])
    # Monthly checkpoints separate quarantined pre-2002 records from dated plays.
    dated = [w for w in windows if w["record_count"] and w["from_unix"] >= dated_start]
    if (
        not dated
        or sum(w["record_count"] for w in dated)
        != source["record_count"] - source["undated_record_count"]
    ):
        raise ValueError("Cannot infer dated history span from window metadata")
    first = min(w["min_timestamp_unix"] for w in dated)
    last = max(w["max_timestamp_unix"] for w in dated)
    return {
        "user_id": history["user_id"],
        "span_days": (last - first) // 86400,
        "idle_days_at_cutoff": (history["plan"]["to_unix"] - last) // 86400,
        "cutoff_unix": history["plan"]["to_unix"],
        "dated": source["record_count"] - source["undated_record_count"],
        "undated": source["undated_record_count"],
        "windows": len(windows),
        "raw_bytes": sum(sizes[name] for name in filenames),
        "manifest_bytes": path.stat().st_size,
        "synced": history is not original,
        "original_records": original["record_count"],
        "original_pages": sum(w["report"]["page_count"] for w in original["windows"]),
        "original_rejected_pages": sum(
            w["report"]["page_count"] for w in original["rejected_windows"]
        ),
        "original_start": start,
        "original_end": end,
        "elapsed_seconds": (end - start).total_seconds(),
        "versions": sorted({w["software"]["lastfm_export_version"] for w in windows}),
    }


def audit_pilot(paths: DataPaths, evaluation: Path) -> tuple[pl.DataFrame, dict]:
    """Read manifests, file sizes and saved evaluation counts only."""
    root = paths.data_dir
    snapshot = root / "pilot_snapshot"
    manifest = snapshot / "manifest.json"
    pilot = storage._read_json(manifest)
    digest = storage._sha256(manifest)
    counts = _artist_counts(evaluation, digest)
    rows = []
    for source in pilot["sources"]:
        row = _history(source, paths, pilot["dated_history_min_unix"])
        if row["user_id"] not in counts:
            raise ValueError("Missing or duplicate user in pilot comparison")
        artists, singles = counts.pop(row["user_id"])
        if not 0 <= singles <= artists <= row["dated"]:
            raise ValueError("Invalid artist counts")
        rows.append(dict(row, artists=artists, single_listen_artists=singles))
    users = pl.DataFrame(rows).sort("user_id")
    if (
        counts
        or users["dated"].sum() != pilot["record_count"]
        or users["undated"].sum() != pilot["undated_record_count"]
    ):
        raise ValueError("Evaluation and snapshot populations differ")

    generations = root / "datasets" / "generations"
    totals = Counter()
    for folder in generations.iterdir():
        if folder.name == pilot["generation_id"]:
            category = "working_copy"
        elif (folder / "manifest.json").is_file():
            category = "other_complete"
        else:
            category = "incomplete"
        totals[category] += _bytes(folder)
    selected = {s["generation_id"] for s in pilot["sources"]}
    other_chunks = sum(
        _bytes(folder)
        for folder in paths.raw_lastfm_users_dir.glob("*/generations/*/chunks")
        if folder.parent.name not in selected
    )
    return users, {
        "generation_id": pilot["generation_id"],
        "manifest_sha256": digest,
        "evaluation_sha256": storage._sha256(evaluation / "query_metrics.parquet"),
        "snapshot_bytes": {
            p.relative_to(snapshot).as_posix(): p.stat().st_size
            for p in sorted(snapshot.rglob("*"))
            if p.is_file()
        },
        "dataset_generation_bytes": dict(totals),
        "other_raw_chunk_bytes": other_chunks,
        "pending_histories": len(
            list(paths.raw_lastfm_users_dir.glob("*/pending.json"))
        ),
        "discovery_bytes": (paths.raw_lastfm_dir / "discovery.json").stat().st_size
        + _bytes(paths.raw_lastfm_dir / "pilot"),
    }


def select_sample(profiles: pl.DataFrame) -> pl.DataFrame:
    """Choose contrasting pilot histories without consulting new rankings."""
    pool = profiles.sort("user_id").to_dicts()
    chosen = []
    medians = {c: profiles[c].median() for c in ("artists", "dated", "span_days")}

    def pick(label, score, eligible=lambda r: True):
        candidates = [r for r in pool if eligible(r)]
        if not candidates:
            raise ValueError(f"No pilot candidate for {label}")
        row = min(candidates, key=score)
        pool.remove(row)
        chosen.append({"profile": label, **row})

    pick("Smallest library", lambda r: r["artists"])
    pick("Largest library", lambda r: -r["artists"])
    pick(
        "Long history with undated plays",
        lambda r: -r["span_days"],
        lambda r: r["undated"] > 0,
    )
    pick(
        "Just over one page",
        lambda r: r["artists"],
        lambda r: r["estimated_pages"] == 2,
    )
    pick("Many plays per artist", lambda r: -r["dated"] / r["artists"])
    pick(
        "Broad library",
        lambda r: r["dated"] / r["artists"],
        lambda r: r["artists"] >= medians["artists"],
    )

    def distance(row):
        return sum(abs(row[c] - m) / max(m, 1) for c, m in medians.items())

    pick(
        "Typical, recent at cutoff",
        distance,
        lambda r: r["idle_days_at_cutoff"] <= 7,
    )
    pick(
        "Typical, inactive at cutoff",
        distance,
        lambda r: r["idle_days_at_cutoff"] >= 30,
    )
    return pl.DataFrame(chosen).select(
        "profile",
        "user_id",
        "dated",
        "undated",
        "artists",
        "span_days",
        "idle_days_at_cutoff",
        "estimated_pages",
    )


def compare_history(
    user_id: str,
    clean: pl.DataFrame,
    undated: pl.DataFrame,
    exported: pl.DataFrame,
    aliases: dict[str, str],
) -> dict:
    """Keep the dated baseline separate. A ranking has no historical cutoff."""
    user = pl.col("user_id") == user_id
    dated = clean.filter(user).select(
        "artist_name", pl.col("artist_mbid").alias("mbid")
    )
    if dated.is_empty():
        raise ValueError("No dated history for this user")
    # The undated table's mbid is a track identifier.
    extra = undated.filter(user).select(
        "artist_name", pl.lit(None, dtype=pl.String).alias("mbid")
    )
    results = {}
    for label, events in (
        ("dated", dated),
        ("including_undated", pl.concat([dated, extra])),
    ):
        counts = events.group_by("artist_name", "mbid").len(name="playcount")
        results[label] = {
            "observed": compare_artists(counts, exported),
            "canonical": compare_artists(counts, exported, aliases),
        }
    return results


def compare_artists(
    reference: pl.DataFrame,
    exported: pl.DataFrame,
    aliases: dict[str, str] | None = None,
) -> dict:
    """Compare one user's counts. Unmapped names cannot collide with canonical IDs."""

    def grouped(frame):
        plays = Counter()
        ids = defaultdict(set)
        missing = 0
        for name, count, mbid in frame.select(
            "artist_name", "playcount", "mbid"
        ).iter_rows():
            if not name or type(count) is not int or count < 1:
                raise ValueError("Expected named artists with positive counts")
            key = (
                ("id", aliases[name]) if aliases and name in aliases else ("name", name)
            )
            plays[key] += count
            if mbid:
                ids[key].add(mbid)
            else:
                missing += count
        return plays, ids, missing

    expected, old_ids, old_missing = grouped(reference)
    observed, new_ids, new_missing = grouped(exported)
    shared = expected.keys() & observed.keys()
    comparable = [a for a in shared if old_ids[a] and new_ids[a]]
    coverage = {}
    for label, low, high in (
        ("1", 1, 1),
        ("2-4", 2, 4),
        ("5-9", 5, 9),
        ("10+", 10, math.inf),
    ):
        group = [a for a, n in expected.items() if low <= n <= high]
        coverage[label] = {
            "artists": len(group),
            "found": sum(a in observed for a in group),
            "exact": sum(observed[a] == expected[a] for a in group),
        }
    return {
        "reference_plays": expected.total(),
        "exported_plays": observed.total(),
        "missing_artists": len(expected.keys() - observed.keys()),
        "additional_artists": len(observed.keys() - expected.keys()),
        "changed_shared": sum(expected[a] != observed[a] for a in shared),
        "absolute_play_difference": (expected - observed).total()
        + (observed - expected).total(),
        "reference_plays_without_mbid": old_missing,
        "exported_plays_without_mbid": new_missing,
        "comparable_mbids": len(comparable),
        "conflicting_mbids": sum(old_ids[a].isdisjoint(new_ids[a]) for a in comparable),
        "ambiguous_mbids": sum(len(old_ids[a] | new_ids[a]) > 1 for a in shared),
        "coverage": coverage,
    }
