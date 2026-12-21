"""Shared user folds and training catalogues."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polars as pl

from sonora.similarity.behavioral.dataset import eligible_queries


@dataclass(frozen=True)
class EvaluationData:
    interactions: pl.DataFrame
    assignments: pl.DataFrame
    queries: pl.DataFrame
    seed: int
    restrict: Callable[[pl.DataFrame], pl.DataFrame] | None = None

    def training(self, fold: int) -> pl.DataFrame:
        rows = self.interactions.join(
            self.assignments.filter(pl.col("fold") == fold), on="user_id", how="anti"
        )
        return rows if self.restrict is None else self.restrict(rows)


def prepare_evaluation(interactions: pl.DataFrame, *, seed: int = 42) -> EvaluationData:
    pairs = interactions.select("user_id", "artist_id", "listens", "active_days").sort(
        "user_id", "artist_id"
    )
    if (
        any(pairs.null_count().row(0))
        or pairs.n_unique(["user_id", "artist_id"]) != pairs.height
    ):
        raise ValueError("Expected unique non-null interactions")
    if (
        any(not pairs.schema[c].is_integer() for c in ("listens", "active_days"))
        or pairs.filter(
            (pl.col("active_days") < 1) | (pl.col("active_days") > pl.col("listens"))
        ).height
    ):
        raise ValueError("Invalid listening counts")
    users = (
        pairs.group_by("user_id")
        .agg(pl.col("listens").sum())
        .sort("listens", "user_id")["user_id"]
        .to_list()
    )
    if len(users) < 5:
        raise ValueError("At least five active users required")
    rng = np.random.default_rng(seed)
    rows = [
        (str(user), fold)
        for i in range(0, len(users), 5)
        for fold, user in enumerate(rng.permutation(users[i : i + 5]))
    ]
    assignments = pl.DataFrame(
        rows, schema={"user_id": pl.String, "fold": pl.Int64}, orient="row"
    ).sort("user_id")
    return EvaluationData(pairs, assignments, eligible_queries(pairs), seed)


def listener_support(training: pl.DataFrame) -> dict[str, int]:
    """Each training interaction represents one distinct listener per artist."""
    return dict(training.group_by("artist_id").len().iter_rows())


def support_group(n: int) -> str:
    if n < 2:
        return str(n)
    if n < 5:
        return "2-4"
    return "5-9" if n < 10 else "10+"
