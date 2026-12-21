"""Score frozen screening decisions against untouched pilot targets."""

import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl

from sonora.similarity.behavioral.evaluate import evaluate
from sonora.similarity.behavioral.screening import BUDGETS, OUTPUT, pilot
from sonora.similarity.behavioral.weighted import fit_weighted


def coverage(data, runs):
    rows = []
    for fold in range(5):
        training = data.training(fold)
        held = data.assignments.filter(pl.col("fold") == fold)
        queries = data.queries.join(held, on="user_id")
        # Count eligible queries equally within user, then users equally.
        weights = queries.with_columns(
            (1 / pl.len().over("user_id") / held.height).alias("w")
        )
        artists, ix = np.unique(training["artist_id"].to_numpy(), return_inverse=True)
        w = dict(weights.group_by("artist_id").agg(pl.col("w").sum()).iter_rows())
        importance = np.array([w.get(a, 0) for a in artists])
        users = training["user_id"].to_numpy()
        libraries = {u: ix[users == u] for u in np.unique(users)}
        for r in runs.filter(pl.col("fold") == fold).iter_rows(named=True):
            selected = r.pop("selected")
            support = np.zeros(len(artists), dtype=int)
            for u in selected[:16]:
                support[libraries[u]] += 1
            base = importance[support > 0].sum()
            for u in selected[16:]:
                support[libraries[u]] += 1
            rows.append(
                dict(
                    **r,
                    served=importance[support > 0].sum() - base,
                    supported=importance[support >= 2].sum(),
                )
            )
    return pl.DataFrame(rows)


def restricted(data, selected):
    def restrict(training):
        missing = set(data.assignments["user_id"]) - set(training["user_id"])
        fold = (
            data.assignments.filter(pl.col("user_id").is_in(missing))["fold"]
            .unique()
            .item()
        )
        keep = selected[fold]
        if not set(keep) <= set(training["user_id"]):
            raise ValueError("Selected user outside training")
        return training.filter(pl.col("user_id").is_in(keep))

    return replace(data, restrict=restrict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    root = parser.parse_args().root
    data, _ = pilot()
    if not data.assignments.equals(pl.read_parquet(root / "assignments.parquet")):
        raise ValueError("Changed assignments")
    runs = pl.read_parquet(root / "runs.parquet")
    coverage(data, runs).write_parquet(root / "coverage.parquet")
    results = []
    for policy in ("direct", "coverage500"):
        selection = runs.filter(
            (pl.col("seed") == 0)
            & (pl.col("budget") == max(BUDGETS))
            & (pl.col("policy") == policy)
        )
        sample = restricted(
            data, dict(selection.select("fold", "selected").iter_rows())
        )
        result = evaluate(sample, partial(fit_weighted, column="listens"))
        summary = result.summary.filter(
            (pl.col("view") == "full")
            & (pl.col("group") == "all")
            & (pl.col("k") == 10)
        )
        stability = result.stability.filter(
            (pl.col("group") == "all") & (pl.col("k") == 10)
        )
        results.append(
            summary.with_columns(
                pl.lit(policy).alias("policy"), stability["rbo"], stability["valid"]
            )
        )
        print(
            policy,
            summary.select("ndcg_log_listens", "recall", "available").row(0),
            flush=True,
        )
    pl.concat(results).write_parquet(root / "quality.parquet")


if __name__ == "__main__":
    main()
