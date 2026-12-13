"""Ranking agreement conditional on two complete recommendation lists."""

from itertools import combinations

import polars as pl

from sonora.similarity.behavioral.metrics import CUTOFFS
from sonora.similarity.behavioral.splits import support_group

PERSISTENCE = 0.9


def agreement(left, right):
    """Normalize Webber et al.'s geometric prefix weights over observed depths."""
    a, b = set(), set()
    weighted = weight = 0.0
    for depth, (x, y) in enumerate(zip(left, right), 1):
        a.add(x)
        b.add(y)
        overlap = len(a & b) / depth
        w = PERSISTENCE ** (depth - 1)
        weighted += w * overlap
        weight += w
        if depth in CUTOFFS:
            yield depth, (overlap, weighted / weight)


def compare_folds(queries, supports, rankings):
    def comparisons():
        for i, j in combinations(sorted(rankings), 2):
            for q in queries:
                n = min(supports[i].get(q, 0), supports[j].get(q, 0))
                left, right = rankings[i].get(q, ()), rankings[j].get(q, ())
                scores = dict(agreement(left, right))
                for k in CUTOFFS:
                    yield (
                        q,
                        i,
                        j,
                        support_group(n),
                        k,
                        n > 0,
                        bool(left and right),
                        *scores.get(k, (None, None)),
                    )

    pairs = pl.DataFrame(
        comparisons(),
        schema={
            "query": pl.String,
            "left_fold": pl.Int64,
            "right_fold": pl.Int64,
            "group": pl.String,
            "k": pl.Int64,
            "available": pl.Boolean,
            "returned": pl.Boolean,
            "overlap": pl.Float64,
            "rbo": pl.Float64,
        },
        orient="row",
    )
    artists = (
        pl.concat([pairs, pairs.with_columns(pl.lit("all").alias("group"))])
        .group_by("group", "k", "query")
        .agg(
            pl.len().alias("pairs"),
            pl.col("available", "returned").sum(),
            pl.col("overlap").count().alias("valid"),
            pl.col("overlap", "rbo").mean(),
        )
        .sort("group", "k", "query")
    )
    summary = (
        artists.group_by("group", "k")
        .agg(
            pl.col("pairs", "available", "returned", "valid").sum(),
            pl.col("overlap").count().alias("artists"),
            pl.col("overlap", "rbo").mean(),
        )
        .sort("group", "k")
    )
    return pairs, summary
