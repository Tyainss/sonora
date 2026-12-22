"""Paired comparisons on unchanged pilot queries and histories."""

import argparse
import json
from pathlib import Path

import polars as pl

from sonora.similarity.behavioral.dataset import digest
from sonora.similarity.behavioral.diagnostics import recommendation_support
from sonora.similarity.behavioral.expansion import METHODS, OUTPUT, RANKINGS, inputs
from sonora.similarity.behavioral.granularity_report import (
    fixed_groups,
    paired_stability,
    quality,
    same_fold,
)
from sonora.similarity.behavioral.metrics import summarize

KEYS = ["fold", "user_id", "query"]
EXAMPLES = ["Joe Satriani", "Slow J", "Kamasi Washington", "Carly Rae Jepsen"]


def coverage(samples):
    rows = []
    for fold in range(5):
        original = samples["pilot"].training(fold).group_by("artist_id").len()
        for name, data in samples.items():
            train = data.training(fold)
            counts = train.group_by("artist_id").len()
            if name == "fixed" and not counts["artist_id"].sort().equals(
                original["artist_id"].sort()
            ):
                raise ValueError("Fixed catalogue changed")
            joined = counts.join(original, on="artist_id", how="left", suffix="_old")
            rows.append(
                {
                    "sample": name,
                    "fold": fold,
                    "users": train["user_id"].n_unique(),
                    "artists": counts.height,
                    "multiple": (counts["len"] >= 2).sum(),
                    "five": (counts["len"] >= 5).sum(),
                    "ten": (counts["len"] >= 10).sum(),
                    "second": joined.filter(
                        (pl.col("len_old") == 1) & (pl.col("len") >= 2)
                    ).height,
                    "new_shared": joined.filter(
                        pl.col("len_old").is_null() & (pl.col("len") >= 2)
                    ).height,
                }
            )
    return pl.DataFrame(rows)


def contributions(old, fixed, new):
    """Keep the original per-user denominator for all three additive effects."""
    if (
        not old["returned"].equals(fixed["returned"])
        or (old["returned"] & ~new["returned"]).any()
    ):
        raise ValueError("Unexpected change in served queries")
    rows = []
    for metric in ("ndcg_log_listens", "recall"):
        before, middle, after = [x[metric] for x in (old, fixed, new)]
        change = after - before
        rows.append(
            old.select(
                "user_id",
                pl.lit(metric).alias("metric"),
                (middle - before).alias("evidence"),
                pl.when(pl.col("returned"))
                .then(after - middle)
                .otherwise(0.0)
                .alias("catalogue"),
                pl.when(pl.col("returned"))
                .then(0.0)
                .otherwise(change)
                .alias("new_queries"),
                change.alias("total"),
            )
            .filter(pl.col("total").is_not_null())
            .group_by("metric", "user_id")
            .mean()
        )
    return pl.concat(rows).sort("metric", "user_id")


def scores(old, current):
    tables = []
    for label, mask in (
        ("all", pl.lit(True)),
        ("both", old["returned"] & current["returned"]),
        ("new", ~old["returned"] & current["returned"]),
    ):
        subset = current.filter(mask)
        if subset.height:
            tables.append(summarize(subset)[1].with_columns(subset=pl.lit(label)))
    return pl.concat(tables)


def evidence(data, rankings, old, sample, method, names):
    shown = (
        recommendation_support(data, rankings, 10)
        .drop("group")
        .join(old.select(*KEYS, "group"), on=KEYS, validate="m:1")
    )
    stats = (
        pl.concat(
            [
                shown,
                shown.with_columns(group=pl.lit("all")),
                shown.filter(pl.col("group") != "0").with_columns(group=pl.lit("both")),
            ]
        )
        .group_by("group")
        .agg(
            pl.len().alias("positions"),
            pl.col("artist_id").n_unique().alias("distinct"),
            pl.col("shared").mean(),
            pl.col("shared").median().alias("median"),
            (pl.col("shared") == 1).mean().alias("single"),
            (pl.col("shared") == 0).mean().alias("none"),
            pl.col("listeners").median().alias("listeners"),
        )
        .with_columns(sample=pl.lit(sample), method=pl.lit(method))
    )
    examples = (
        shown.filter((pl.col("fold") == 0) & (pl.col("rank") <= 5))
        .join(
            names.rename({"artist_id": "query", "canonical_name": "artist"}), on="query"
        )
        .filter(pl.col("artist").is_in(EXAMPLES) | (pl.col("group") == "0"))
        .join(names, on="artist_id")
        .select("query", "artist", "rank", "canonical_name", "shared", "listeners")
        .unique()
        .with_columns(sample=pl.lit(sample), method=pl.lit(method))
    )
    return stats, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    root = parser.parse_args().root
    samples, meta = inputs()
    manifest = json.loads((RANKINGS.data_dir / "manifest.json").read_bytes())
    if (
        digest(RANKINGS.curated_artists)
        != manifest["tables"]["curated_artists"]["sha256"]
    ):
        raise ValueError("Artist checksum mismatch")
    names = pl.read_parquet(
        RANKINGS.curated_artists, columns=["artist_id", "canonical_name"]
    )
    tables = {
        key: []
        for key in ["quality", "changes", "details", "stability", "support", "examples"]
    }
    reference = quality(root / "pilot_counts")
    for method in METHODS:
        print(method, flush=True)
        base = root / f"pilot_{method}"
        original = pl.read_parquet(base / "rankings.parquet")
        cases = {}
        for sample, data in samples.items():
            path = root / f"{sample}_{method}"
            run = json.loads((path / "run.json").read_bytes())
            if (
                run["case"] != path.name
                or any(
                    run[key] != meta[key]
                    for key in ("seed", "manifest_sha256", "ranking_manifest")
                )
                or not data.assignments.equals(
                    pl.read_parquet(path / "assignments.parquet")
                )
            ):
                raise ValueError(f"Inconsistent inputs for {path.name}")
            current = cases[sample] = fixed_groups(reference, quality(path))
            labels = {"sample": pl.lit(sample), "method": pl.lit(method)}
            tables["quality"].append(scores(reference, current).with_columns(**labels))
            rankings = pl.read_parquet(path / "rankings.parquet")
            overall = (pl.col("k") == 10) & (pl.col("group") == "all")
            summary = pl.read_parquet(path / "summary.parquet").filter(overall)
            matched = (
                None
                if method == "popularity"
                else pl.read_parquet(path / "matched.parquet")
                .filter(overall & (pl.col("view") == "full"))["delta_ndcg_log_listens"]
                .item()
            )
            details = dict(
                available=current["available"].sum(),
                served=current["returned"].sum(),
                complete=current["complete"].sum(),
                matched=matched,
                available_score=summary.filter(pl.col("view") == "available")[
                    "ndcg_log_listens"
                ].item(),
                valid=pl.read_parquet(path / "stability.parquet")
                .filter(overall)["valid"]
                .item(),
                **same_fold(original, rankings, current),
            )
            tables["details"].append(
                pl.DataFrame(
                    [details], schema_overrides={"matched": pl.Float64}
                ).with_columns(**labels)
            )
            if sample == "expanded":
                tables["stability"].append(
                    paired_stability(base, path).with_columns(**labels)
                )
            if sample != "fixed":
                stats, examples = evidence(
                    data, rankings, reference, sample, method, names
                )
                tables["support"].append(stats)
                tables["examples"].append(examples)
                if sample == "expanded":
                    tables["support"].append(
                        evidence(
                            data,
                            original,
                            reference,
                            "original_rescored",
                            method,
                            names,
                        )[0]
                    )
        tables["changes"].append(
            contributions(
                cases["pilot"], cases["fixed"], cases["expanded"]
            ).with_columns(method=pl.lit(method))
        )
    output = root / "analysis"
    output.mkdir(exist_ok=False)
    coverage(samples).write_parquet(output / "coverage.parquet")
    for key, frames in tables.items():
        pl.concat(frames).write_parquet(output / f"{key}.parquet")


if __name__ == "__main__":
    main()
