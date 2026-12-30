"""Rebuild the live ranking comparison from saved exports, without API calls."""

import argparse
import json
import math
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import polars as pl

from sonora.data.artist_export_analysis import compare_history
from sonora.data.benchmark_lastfm import _request_stats, _sha256, _write_json
from sonora.data.paths import DEFAULT_MULTI_USER_PATHS, DataPaths


def read_ranking(directory: Path, log: Path):
    report = json.loads((directory / "report.json").read_bytes())
    if report["status"] not in {"collected", "review"} or report["period"] != "overall":
        raise ValueError("Missing complete overall ranking")
    pages = report["pages"]
    n = report["records"]
    size = report["page_size"]
    if len(pages) != max(1, math.ceil(n / size)) or any(
        int(page["page"]) != i
        or page["requested_page"] != i
        or int(page["totalPages"]) != len(pages)
        or int(page["total"]) != n
        or int(page["perPage"]) != size
        or page["rows"] != min(size, n - size * (i - 1))
        for i, page in enumerate(pages, 1)
    ):
        raise ValueError("Inconsistent page metadata")
    stats = _request_stats(log, directory.name)
    if stats["logical_requests"] != len(pages) or any(
        report[k] != v for k, v in stats.items()
    ):
        raise ValueError("Request log differs from report")
    frame = pl.read_parquet(directory / "artists.parquet")
    if frame.height != n or frame["playcount"].sum() != report["plays"]:
        raise ValueError("Ranking differs from report")
    for name in ("normalized.ndjson", "raw.ndjson"):
        records = pl.read_ndjson(directory / name, schema=frame.schema)
        if not frame.equals(records):
            raise ValueError("Export formats differ")
    if any(
        (directory / name).stat().st_size != length
        for name, length in report["bytes"].items()
    ):
        raise ValueError("Export size changed")
    return report, frame


def interactions(user_id, ranking, aliases):
    # Use temporary IDs for unknown names only to measure the cost of storing pairs.
    keys = [
        aliases.get(name) or str(uuid5(NAMESPACE_URL, name))
        for name in ranking["artist_name"]
    ]
    return (
        ranking.with_columns(artist_id=pl.Series(keys))
        .group_by("artist_id", maintain_order=True)
        .agg(pl.col("playcount").sum().alias("listens"))
        .select(pl.lit(user_id).alias("user_id"), "artist_id", "listens")
    )


def projections(profiles, measured):
    """Apply observed ranking expansion, seconds per request and bytes per row."""
    records = measured["records"].sum()
    ratio = records / measured["artists"].sum()
    requests = measured["wire_requests"].sum()
    seconds = measured["collection_seconds"].sum() / requests
    per_page = measured["page_size"].unique().item()
    rows = []
    for scenario, population in [
        ("pilot", profiles),
        (
            "largest_quarter",
            profiles.top_k(math.ceil(profiles.height / 4), by=["artists", "user_id"]),
        ),
    ]:
        sizes = population["artists"] * ratio
        pages = (sizes / per_page).ceil().mean()
        for users in (100, 500, 1000, 5000, 10000):
            attempts = math.ceil(
                users * pages * requests / measured["logical_requests"].sum()
            )
            rows.append(
                dict(
                    scenario=scenario,
                    users=users,
                    requests=attempts,
                    hours=attempts * seconds / 3600,
                    **{
                        k: round(users * sizes.mean() * measured[k].sum() / records)
                        for k in (
                            "raw_bytes",
                            "normalized_bytes",
                            "ranking_bytes",
                            "pair_bytes",
                        )
                    },
                )
            )
    return pl.DataFrame(rows)


def check_pagination(first, second, known):
    """Compare name sets rather than rank order within equal play counts."""

    def stats(table):
        names = set(table["artist_name"])
        return {
            "rows": table.height,
            "plays": table["playcount"].sum(),
            "unique_names": len(names),
            "repeats": table.height - len(names),
            "repeated_singles": table.filter(pl.col("playcount") == 1)
            .select(pl.len() - pl.col("artist_name").n_unique())
            .item(),
        }

    a = set(first["artist_name"])
    b = set(second["artist_name"])
    return {
        "original": stats(first),
        "repeat": stats(second),
        "only_original": len(a - b),
        "only_repeat": len(b - a),
        "recovered_known_names": len((b - a) & known),
        "lost_known_names": len((a - b) & known),
    }


def analyze(pilot: Path, live: Path, output: Path):
    paths = DataPaths(DEFAULT_MULTI_USER_PATHS.data_dir / "pilot_snapshot")
    manifest = paths.data_dir / "manifest.json"
    inventory = json.loads((pilot / "inventory.json").read_bytes())
    meta = json.loads(manifest.read_bytes())
    if _sha256(manifest) != inventory["manifest_sha256"]:
        raise ValueError("Wrong pilot snapshot")
    for name in (
        "curated_artist_aliases",
        "listening_events_clean",
        "undated_listening_events",
        "curated_listening_events",
    ):
        if _sha256(getattr(paths, name)) != meta["tables"][name]["sha256"]:
            raise ValueError(f"Checksum mismatch: {name}")
    sample = pl.read_parquet(pilot / "sample.parquet")
    profiles = pl.read_parquet(pilot / "profiles.parquet")
    selected = pl.col("user_id").is_in(sample["user_id"].implode())
    clean = (
        pl.scan_parquet(paths.listening_events_clean)
        .filter(selected)
        .select("user_id", "artist_name", "artist_mbid")
        .collect()
    )
    undated = pl.read_parquet(paths.undated_listening_events).filter(selected)
    aliases = dict(
        pl.read_parquet(paths.curated_artist_aliases)
        .select("observed_artist_name", "artist_id")
        .iter_rows()
    )
    curated = (
        pl.scan_parquet(paths.curated_listening_events)
        .filter(selected)
        .group_by("user_id", "artist_id")
        .len(name="listens")
        .collect()
    )
    if output.resolve().is_relative_to(DEFAULT_MULTI_USER_PATHS.data_dir.resolve()):
        raise ValueError("Choose an output outside the pilot")
    output.mkdir()
    rows = []
    for row in sample.iter_rows(named=True):
        uid = row["user_id"]
        report, ranking = read_ranking(live / uid, live / "requests.ndjson")
        details = compare_history(uid, clean, undated, ranking, aliases)
        _write_json(output / f"{uid}.json", details)
        pairs = interactions(uid, ranking, aliases)
        pairs.write_parquet(output / f"{uid}.parquet")
        reference = curated.filter(pl.col("user_id") == uid)
        comparison = reference.join(pairs, on="artist_id", how="left", suffix="_new")
        dated = details["dated"]["canonical"]
        if (
            reference.height != row["artists"]
            or reference["listens"].sum() != row["dated"]
            or dated["missing_artists"] != comparison["listens_new"].null_count()
            or details["including_undated"]["canonical"]["reference_plays"]
            != row["dated"] + row["undated"]
            or pairs["listens"].sum() != report["plays"]
        ):
            raise ValueError("Reference counts disagree")
        rows.append(
            {
                **row,
                **{
                    k: report[k]
                    for k in (
                        "records",
                        "plays",
                        "wire_requests",
                        "logical_requests",
                        "retry_requests",
                        "collection_seconds",
                        "elapsed_seconds",
                        "network_seconds",
                        "duplicate_names",
                        "rank_gaps",
                        "playcount_increases",
                        "zero_counts",
                        "page_size",
                        "started_at",
                    )
                },
                "raw_bytes": report["bytes"]["raw.ndjson"],
                "normalized_bytes": report["bytes"]["normalized.ndjson"],
                "ranking_bytes": report["bytes"]["artists.parquet"],
                "pair_bytes": (output / f"{uid}.parquet").stat().st_size,
                "pairs": pairs.height,
                "lower": comparison.filter(
                    pl.col("listens_new") < pl.col("listens")
                ).height,
                "higher": comparison.filter(
                    pl.col("listens_new") > pl.col("listens")
                ).height,
                **{k: v for k, v in dated.items() if k != "coverage"},
                "missing_names": details["dated"]["observed"]["missing_artists"],
                "additional_names": details["dated"]["observed"]["additional_artists"],
                **{
                    f"{band}_{key}": value
                    for band, group in dated["coverage"].items()
                    for key, value in group.items()
                },
            }
        )
    for folder in (live / "check250").glob("*/report.json"):
        uid = folder.parent.name
        original = pl.read_parquet(live / uid / "artists.parquet")
        retry, second = read_ranking(
            folder.parent, folder.parent.parent / "requests.ndjson"
        )
        known = set(clean.filter(pl.col("user_id") == uid)["artist_name"])
        diagnostic = check_pagination(original, second, known)
        diagnostic["comparison"] = compare_history(uid, clean, undated, second, aliases)
        diagnostic["wire_requests"] = retry["wire_requests"]
        diagnostic["collection_seconds"] = retry["collection_seconds"]
        boundary = live / "boundary462"
        prefix = pl.read_parquet(boundary / "prefix.parquet")
        # Only the ranks around the start of the one-play tie differ here.
        if not (
            prefix.height == 5082
            and prefix[:4616].equals(original[:4616])
            and prefix[5000:].equals(original[5000:5082])
            and prefix[4750:].equals(second[4750:5082])
            and second[5000:].equals(original[5000:])
        ):
            raise ValueError("The diagnostic overlaps do not match")
        combined = pl.concat([prefix[:5000], original[5000:]])
        diagnostic["boundary_requests"] = _request_stats(
            boundary / "requests.ndjson", ""
        )
        diagnostic["boundary"] = check_pagination(original, combined, known)
        diagnostic["boundary_comparison"] = compare_history(
            uid, clean, undated, combined, aliases
        )["dated"]["canonical"]
        _write_json(output / "pagination.json", diagnostic)
    measured = pl.DataFrame(rows)
    measured.write_parquet(output / "measured.parquet")
    projections(profiles, measured).write_parquet(output / "projections.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pilot", "live", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    analyze(**vars(parser.parse_args()))
