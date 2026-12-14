"""Rank artists by the overlap of their training audiences."""

from typing import Literal

import numpy as np
import polars as pl

from sonora.similarity.behavioral.evaluate import Ranker

Measure = Literal["cosine", "jaccard", "lift"]


def _top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Input is in canonical ID order. Keep that order even for ties at K."""
    if len(scores) <= k:
        return np.argsort(-scores, kind="stable")
    cutoff = np.partition(scores, -k)[-k]
    above = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero(scores == cutoff)[: k - len(above)]
    return np.concatenate((above[np.argsort(-scores[above], kind="stable")], tied))


def fit_binary(training: pl.DataFrame, *, measure: Measure) -> Ranker:
    """Use every unique user-artist pair supplied by the behavioral evaluator."""
    if measure not in ("cosine", "jaccard", "lift"):
        raise ValueError(f"Unknown measure: {measure}")

    audiences = dict(
        training.group_by("artist_id").agg(pl.col("user_id").sort()).iter_rows()
    )
    artists = sorted(audiences)
    support = np.array([len(audiences[a]) for a in artists])
    positions = {a: i for i, a in enumerate(artists)}
    histories = {
        user: np.array([positions[a] for a in heard])
        for user, heard in training.group_by("user_id").agg("artist_id").iter_rows()
    }

    def neighbors(listeners, k):
        # Only count artists heard by at least one of these listeners.
        heard = np.concatenate([histories[u] for u in listeners])
        counts = np.bincount(heard)
        candidates = np.flatnonzero(counts)
        shared = counts[candidates]
        other = support[candidates]
        if measure == "cosine":
            # Squaring preserves the order and avoids rounding apart exact ties.
            scores = shared**2 / (len(listeners) * other)
        elif measure == "jaccard":
            scores = shared / (len(listeners) + other - shared)
        else:
            scores = shared * len(histories) / (len(listeners) * other)
        return [artists[i] for i in candidates[_top_indices(scores, k)]]

    def rank(queries: list[str], top_k: int) -> dict[str, list[str]]:
        # Identical audiences have the same ordering before self-exclusion.
        cache = {}
        output = {}
        for q in queries:
            listeners = tuple(audiences.get(q, ()))
            if not listeners:
                output[q] = []
                continue
            if listeners not in cache:
                cache[listeners] = neighbors(listeners, top_k + 1)
            output[q] = [a for a in cache[listeners] if a != q][:top_k]
        return output

    return rank
