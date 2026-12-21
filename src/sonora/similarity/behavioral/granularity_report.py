"""Paired comparisons for saved listening granularity runs."""

import argparse
import json
from pathlib import Path

import polars as pl

from sonora.data.paths import DEFAULT_MULTI_USER_PATHS, DataPaths
from sonora.similarity.behavioral.dataset import digest, load_interactions
from sonora.similarity.behavioral.diagnostics import recommendation_support
from sonora.similarity.behavioral.granularity import (
    BENCHMARK,
    OUTPUT,
    loss_counts,
    scenarios,
)
from sonora.similarity.behavioral.metrics import summarize
from sonora.similarity.behavioral.splits import prepare_evaluation
from sonora.similarity.behavioral.stability import agreement


def fixed_groups(reference, metrics):
    """Keep original audience bands even when a query loses all its listeners."""
    keys = ["fold", "user_id", "query"]
    fixed = reference.select(*keys, "group", "targets", "repeat_targets")
    if not fixed.drop("group").equals(
        metrics.select(*keys, "targets", "repeat_targets")
    ):
        raise ValueError("Held-out queries or full-history targets changed")
    return metrics.with_columns(fixed["group"])


def fold_coverage(data):
    rows = []
    for fold in range(5):
        training = data.training(fold)
        listeners = training.group_by("artist_id").len()["len"]
        profiles = training.group_by("user_id").len()["len"]
        rows.append(
            {
                "fold": fold,
                "users": len(profiles),
                "interactions": training.height,
                "artists": len(listeners),
                "multiple": (listeners >= 2).sum(),
                "mean_listeners": listeners.mean(),
                "median_artists": profiles.median(),
            }
        )
    return pl.DataFrame(rows)


def same_fold(reference, current, queries):
    """Compare complete lists once per distinct held-out artist and fold."""
    keys = ["fold", "query"]
    paired = reference.join(queries.select(keys).unique(), on=keys).join(
        current, on=keys, how="left", suffix="_new", validate="1:1"
    )
    scores = [
        dict(agreement(a[:10], b[:10])).get(10)
        for a, b in paired.select("ranking", "ranking_new").iter_rows()
        if b
    ]
    valid = [s for s in scores if s is not None]
    return {
        "lists": paired.height,
        "common_lists": len(valid),
        "overlap": pl.Series([s[0] for s in valid], dtype=pl.Float64).mean(),
        "rbo": pl.Series([s[1] for s in valid], dtype=pl.Float64).mean(),
    }


def support_stats(sample, rankings, reference):
    """Separate evidence for the original recommendations from the new top ten."""
    shown = recommendation_support(sample, rankings, 10)
    fixed = (
        shown
        if reference is rankings
        else recommendation_support(sample, reference, 10)
    )
    return {
        "positions": shown.height,
        "shared": shown["shared"].mean(),
        "median_shared": shown["shared"].median(),
        "one_shared": (shown["shared"] == 1).mean(),
        "original_positions": fixed.height,
        "retained_shared": fixed["shared"].mean(),
        "no_shared": (fixed["shared"] == 0).sum(),
    }


def paired_stability(base, path):
    """Average over the same valid fold pairs per artist, then over artists."""
    keys = ["query", "left_fold", "right_fold"]

    def read(directory):
        return pl.read_parquet(directory / "comparisons.parquet").filter(
            (pl.col("k") == 10) & pl.col("rbo").is_not_null()
        )

    paired = (
        read(base)
        .select(*keys, "group", "overlap", "rbo")
        .join(
            read(path).select(*keys, "overlap", "rbo"),
            on=keys,
            suffix="_new",
            validate="1:1",
        )
    )
    scores = ["overlap", "overlap_new", "rbo", "rbo_new"]
    return (
        pl.concat([paired, paired.with_columns(group=pl.lit("all"))])
        .group_by("group", "query")
        .agg(pl.len().alias("pairs"), pl.col(scores).mean())
        .group_by("group")
        .agg(pl.len().alias("artists"), pl.col("pairs").sum(), pl.col(scores).mean())
        .sort("group")
    )


def quality(path):
    return (
        pl.read_parquet(path / "query_metrics.parquet")
        .filter((pl.col("view") == "full") & (pl.col("k") == 10))
        .sort("fold", "user_id", "query")
    )


def report(root, name, sample):
    path = root / name
    # Compare complete representations against counts. Compare removals against
    # the same method fitted on all interactions.
    baseline = name.removesuffix("_repeat") if name.endswith("_repeat") else "counts"
    base = root / baseline
    original = quality(base)
    current = fixed_groups(original, quality(path))
    users, summary = summarize(current)
    reference = summarize(original)[0].filter(pl.col("group") == "all")
    changes = (
        users.filter(pl.col("group") == "all")
        .join(reference, on="user_id", suffix="_base", validate="1:1")
        .select(
            "user_id",
            (pl.col("ndcg_log_listens") - pl.col("ndcg_log_listens_base")).alias(
                "change"
            ),
        )
    )
    rankings = pl.read_parquet(path / "rankings.parquet")
    previous = rankings if base == path else pl.read_parquet(base / "rankings.parquet")
    overall = (pl.col("k") == 10) & (pl.col("group") == "all")
    available = (
        pl.read_parquet(path / "summary.parquet")
        .filter(overall & (pl.col("view") == "available"))
        .row(0, named=True)
    )
    stability = (
        pl.read_parquet(path / "stability.parquet").filter(overall).row(0, named=True)
    )
    matched = None
    if not name.startswith("popularity"):
        matched = (
            pl.read_parquet(path / "matched.parquet")
            .filter(overall & (pl.col("view") == "full"))["delta_ndcg_log_listens"]
            .item()
        )
    details = dict(
        available_queries=current["available"].sum(),
        available_ndcg=available["ndcg_log_listens"],
        matched_gain=matched,
        fold_overlap=stability["overlap"],
        fold_rbo=stability["rbo"],
        valid_pairs=stability["valid"],
        stable_artists=stability["artists"],
        **same_fold(previous, rankings, current),
        **support_stats(sample, rankings, previous),
    )
    return {
        "quality": summary,
        "changes": changes,
        "coverage": fold_coverage(sample),
        "agreement": paired_stability(base, path),
        "details": pl.DataFrame(
            [details], schema_overrides={"matched_gain": pl.Float64}
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    pairs, metadata = load_interactions(
        DataPaths(DEFAULT_MULTI_USER_PATHS.data_dir / "pilot_snapshot")
    )
    data = prepare_evaluation(pairs)
    losses = loss_counts(pairs, pl.read_parquet(BENCHMARK))
    cases = {name: sample for name, sample, _ in scenarios(data, losses)}
    for name in args.cases or cases:
        sample = cases[name]
        path = args.root / name
        run = json.loads((path / "run.json").read_bytes())
        if (
            run["manifest_sha256"] != metadata["manifest_sha256"]
            or run["benchmark_sha256"] != digest(BENCHMARK)
            or run["case"] != name
            or run["losses"] != losses
            or run["polars"] != pl.__version__
            or not data.assignments.equals(
                pl.read_parquet(path / "assignments.parquet")
            )
        ):
            raise ValueError(f"Inconsistent source or folds for {name}")
        tables = report(args.root, name, sample)
        output = path / "analysis"
        output.mkdir(exist_ok=False)
        for key, table in tables.items():
            table.with_columns(case=pl.lit(name)).write_parquet(
                output / f"{key}.parquet"
            )
        print(
            name,
            tables["quality"]
            .filter(pl.col("group") == "all")["ndcg_log_listens"]
            .item(),
            flush=True,
        )


if __name__ == "__main__":
    main()
