"""Evaluate shared artist rankings against individual held-out histories."""

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import polars as pl

from sonora.similarity.behavioral.metrics import CUTOFFS, METRICS, score_user, summarize
from sonora.similarity.behavioral.splits import EvaluationData, listener_support
from sonora.similarity.behavioral.stability import compare_folds

Rankings = Mapping[str, Sequence[str]]
Ranker = Callable[[list[str], int], Rankings]


@dataclass(frozen=True)
class EvaluationResult:
    assignments: pl.DataFrame
    rankings: pl.DataFrame
    query_metrics: pl.DataFrame
    user_metrics: pl.DataFrame
    summary: pl.DataFrame
    comparisons: pl.DataFrame
    stability: pl.DataFrame

    def export(self, directory: Path, metadata: dict) -> None:
        directory.mkdir(parents=True, exist_ok=False)
        for field in fields(self):
            getattr(self, field.name).write_parquet(directory / f"{field.name}.parquet")
        (directory / "run.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


def evaluate(
    data: EvaluationData,
    fit: Callable[[pl.DataFrame], Ranker],
    *,
    stability: bool = True,
) -> EvaluationResult:
    """Fit on training rows only. Rank each requested artist independently."""
    return _evaluate(
        data,
        lambda fold, training, queries: fit(training)(queries, max(CUTOFFS)),
        stability=stability,
    )


def evaluate_rankings(
    data: EvaluationData, rankings: Mapping[int, Rankings]
) -> EvaluationResult:
    """Score precomputed rankings. An explicit empty list indicates abstention."""
    if set(rankings) != set(range(5)):
        raise ValueError("Expected five ranking folds")
    return _evaluate(data, lambda fold, training, queries: rankings[fold])


def _evaluate(data, generate, *, stability=True):
    if data.queries.is_empty():
        raise ValueError("No eligible queries")
    queries = sorted(set(data.queries["artist_id"]))
    supports, rankings = {}, {}
    for fold in range(5):
        training = data.training(fold)
        support = supports[fold] = listener_support(training)
        required = [q for q in queries if q in support]
        output = generate(fold, training, required.copy())
        if set(output) != set(required):
            raise ValueError(f"Incorrect query coverage in fold {fold}")
        rankings[fold] = {}
        for q in required:
            ranked = output[q]
            if (
                isinstance(ranked, str)
                or len(ranked) > max(CUTOFFS)
                or len(set(ranked)) != len(ranked)
                or q in ranked
                or any(a not in support for a in ranked)
            ):
                raise ValueError(f"Invalid ranking for {q} in fold {fold}")
            rankings[fold][q] = list(ranked)
    metrics = _score_queries(data, supports, rankings)
    users, summary = summarize(metrics)
    pairs, fold_stability = (
        compare_folds(queries, supports, rankings)
        if stability
        else (pl.DataFrame(), pl.DataFrame())
    )
    ranked = pl.DataFrame(
        ((f, q, r) for f, items in rankings.items() for q, r in items.items()),
        schema={"fold": pl.Int64, "query": pl.String, "ranking": pl.List(pl.String)},
        orient="row",
    )
    return EvaluationResult(
        data.assignments, ranked, metrics, users, summary, pairs, fold_stability
    )


def _score_queries(data, supports, rankings, *, matched=False):
    sizes = {f: Counter(s.values()) for f, s in supports.items()} if matched else {}
    histories = {
        u: {
            a: (n, d)
            for a, n, d in frame.select(
                "artist_id", "listens", "active_days"
            ).iter_rows()
        }
        for (u,), frame in data.interactions.partition_by(
            "user_id", as_dict=True
        ).items()
    }
    assignments = dict(data.assignments.iter_rows())

    def rows():
        for user, selected in (
            data.queries.group_by("user_id", maintain_order=True)
            .agg("artist_id")
            .iter_rows()
        ):
            fold = assignments[user]
            yield from score_user(
                user,
                fold,
                histories[user],
                selected,
                supports[fold],
                rankings[fold],
                matched_sizes=sizes.get(fold),
            )

    return pl.from_dicts(
        rows(),
        schema_overrides={m: pl.Float64 for m in (*METRICS, "relevant_coverage")},
    )


def compare_popularity_matched(
    data: EvaluationData, result: EvaluationResult
) -> pl.DataFrame:
    """Compare a fitted ranking with exact listener-count matches at each position."""
    if not result.assignments.equals(data.assignments):
        raise ValueError("Expected the same user folds")
    supports = {
        f: listener_support(data.training(f)) for f in data.assignments["fold"].unique()
    }
    rankings = {f: {} for f in supports}
    for fold, query, ranked in result.rankings.iter_rows():
        rankings[fold][query] = ranked
    rows = _score_queries(data, supports, rankings, matched=True)
    _, expected = summarize(rows)
    keys = ["view", "k", "group"]
    return result.summary.join(
        expected.select(*keys, pl.col(METRICS).name.prefix("expected_")),
        on=keys,
        validate="1:1",
        maintain_order="left",
    ).with_columns(
        (pl.col(m) - pl.col("expected_" + m)).alias("delta_" + m) for m in METRICS
    )
