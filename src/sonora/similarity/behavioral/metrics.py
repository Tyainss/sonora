"""Direct-gain ranking metrics and equal-user summaries."""

import math

import polars as pl

from sonora.similarity.behavioral.splits import support_group

CUTOFFS = (5, 10, 20)
DISCOUNTS = tuple(1 / math.log2(i + 2) for i in range(max(CUTOFFS)))
GAINS = ("log_listens", "log_days", "listens")
METRICS = (*("ndcg_" + g for g in GAINS), "recall")
COVERAGE = ("available", "returned", "complete", "relevant_coverage")


def dcg_prefix(values):
    total = 0.0
    result = {}
    for i, discount in enumerate(DISCOUNTS, 1):
        if i <= len(values):
            total += values[i - 1] * discount
        if i in CUTOFFS:
            result[i] = total
    return result


def score_user(user, fold, history, queries, support, rankings):
    """Yield both views for one user. History maps artist to listens and days."""
    gains = {
        a: (math.log1p(n), math.log1p(days), n) for a, (n, days) in history.items()
    }
    available = history.keys() & support.keys()
    for view, artists in (("available", available), ("full", history.keys())):
        repeated = sum(history[a][0] >= 2 for a in artists)
        best = [
            sorted(((gains[a][j], a) for a in artists), reverse=True)[
                : max(CUTOFFS) + 1
            ]
            for j in range(len(GAINS))
        ]
        for q in queries:
            n = support.get(q, 0)
            ranked = rankings.get(q, ())
            eligible = view == "full" or n > 0
            relevant = repeated - int(q in artists and history[q][0] >= 2)
            coverage = (
                (len(available) - int(n > 0)) / (len(history) - 1)
                if len(history) > 1
                else None
            )
            scores = {}
            for j, g in enumerate(GAINS):
                ideal = dcg_prefix([v for v, a in best[j] if a != q])
                actual = dcg_prefix([gains.get(a, (0, 0, 0))[j] for a in ranked])
                scores["ndcg_" + g] = {
                    k: actual[k] / ideal[k] if eligible and ideal[k] else None
                    for k in CUTOFFS
                }
            for k in CUTOFFS:
                hits = sum(history.get(a, (0, 0))[0] >= 2 for a in ranked[:k])
                yield dict(
                    user_id=user,
                    fold=fold,
                    query=q,
                    support=n,
                    group=support_group(n),
                    view=view,
                    k=k,
                    available=n > 0,
                    returned=bool(ranked),
                    complete=len(ranked) >= k,
                    relevant_coverage=coverage,
                    targets=len(artists) - int(q in artists),
                    repeat_targets=relevant,
                    **{metric: values[k] for metric, values in scores.items()},
                    recall=hits / relevant if eligible and relevant else None,
                )


def summarize(rows: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Coverage includes all eligible queries, even those without a score."""
    keys = ["view", "k", "group"]
    values = [*METRICS, *COVERAGE]
    counts = [m + "_queries" for m in METRICS]
    expanded = pl.concat([rows, rows.with_columns(pl.lit("all").alias("group"))])
    users = (
        expanded.group_by("user_id", *keys)
        .agg(
            pl.len().alias("queries"),
            pl.col(values).mean(),
            pl.col(METRICS).count().name.suffix("_queries"),
        )
        .sort(*keys, "user_id")
    )
    summary = (
        users.group_by(*keys)
        .agg(
            pl.len().alias("users"),
            pl.col("queries", *counts).sum(),
            pl.col(values).mean(),
            pl.col(METRICS).count().name.suffix("_users"),
        )
        .sort(keys)
    )
    return users, summary
