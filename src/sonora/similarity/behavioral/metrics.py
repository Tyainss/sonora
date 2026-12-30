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


def _expected_positions(gains, support, sizes):
    """Uniform draws without replacement have the same marginal mean at each rank."""
    totals = {count: [0.0] * len(METRICS) for count in sizes}
    for artist, values in gains.items():
        if artist in support:
            total = totals[support[artist]]
            for i, value in enumerate(values):
                total[i] += value

    # Unheard artists contribute zero but still count in the denominator.
    means = {
        count: tuple(value / sizes[count] for value in total)
        for count, total in totals.items()
    }

    def positions(query, ranked):
        count = support.get(query)
        if not ranked:
            return []
        # A singleton group containing only the query cannot occur in its ranking.
        same = None
        if sizes[count] > 1:
            same = tuple(
                (value - own) / (sizes[count] - 1)
                for value, own in zip(totals[count], gains[query])
            )
        return [same if support[a] == count else means[support[a]] for a in ranked]

    return positions


def score_user(user, fold, history, queries, support, rankings, *, matched_sizes=None):
    """Yield both views for one user. History maps artist to listens and days."""
    gains = {
        a: (math.log1p(n), math.log1p(days), n, int(n >= 2))
        for a, (n, days) in history.items()
    }
    if matched_sizes is not None:
        expected = _expected_positions(gains, support, matched_sizes)
    available = history.keys() & support.keys()
    for view, artists in (("available", available), ("full", history.keys())):
        repeated = sum(gains[a][-1] for a in artists)
        best = [
            sorted(((gains[a][j], a) for a in artists), reverse=True)[
                : max(CUTOFFS) + 1
            ]
            for j in range(len(GAINS))
        ]
        for q in queries:
            n = support.get(q, 0)
            ranked = rankings.get(q, ())
            positions = (
                expected(q, ranked)
                if matched_sizes is not None
                else [gains.get(a, (0, 0, 0, 0)) for a in ranked]
            )
            eligible = view == "full" or n > 0
            relevant = repeated - (gains[q][-1] if q in artists else 0)
            coverage = (
                (len(available) - int(n > 0)) / (len(history) - 1)
                if len(history) > 1
                else None
            )
            scores = {}
            for j, g in enumerate(GAINS):
                ideal = dcg_prefix([v for v, a in best[j] if a != q])
                actual = dcg_prefix([position[j] for position in positions])
                scores["ndcg_" + g] = {
                    k: actual[k] / ideal[k] if eligible and ideal[k] else None
                    for k in CUTOFFS
                }
            for k in CUTOFFS:
                hits = sum(position[-1] for position in positions[:k])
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
