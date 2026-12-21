"""Artist cosine with log-weighted listening histories."""

from typing import Literal

import numpy as np
import polars as pl

from sonora.similarity.behavioral.binary import _top_indices
from sonora.similarity.behavioral.evaluate import Ranker


def fit_weighted(
    training: pl.DataFrame, *, column: Literal["listens", "active_days"]
) -> Ranker:
    """Compare unit-length artist vectors over listeners, using only shared listeners."""
    if column not in ("listens", "active_days"):
        raise ValueError(f"Unknown weight: {column}")
    ordered = training.sort("user_id", "artist_id")
    artists, index = np.unique(ordered["artist_id"].to_numpy(), return_inverse=True)
    weights = np.log1p(ordered[column].to_numpy().astype(float))
    weights /= np.sqrt(np.bincount(index, weights=weights**2))[index]

    # The same listener cannot contribute twice to an artist.
    histories = []
    audiences = [[] for _ in artists]
    start = 0
    for size in ordered.group_by("user_id", maintain_order=True).len()["len"]:
        end = start + size
        user = len(histories)
        histories.append((index[start:end], weights[start:end]))
        for i, weight in zip(index[start:end], weights[start:end]):
            audiences[i].append((user, weight))
        start = end
    positions = {a: i for i, a in enumerate(artists)}

    def rank(queries, top_k):
        scores = np.zeros(len(artists))
        output = {}
        # Single-listener queries have the same ordering before self-exclusion.
        single = {}
        for q in queries:
            if q not in positions:
                output[q] = []
                continue
            audience = audiences[positions[q]]
            first = audience[0][0]
            if len(audience) == 1 and first in single:
                ranked = single[first]
            else:
                scores.fill(0)
                for user, weight in audience:
                    indices, values = histories[user]
                    scores[indices] += weight * values
                candidates = np.flatnonzero(scores)
                best = _top_indices(scores[candidates], top_k + 1)
                ranked = artists[candidates[best]].tolist()
                if len(audience) == 1:
                    single[first] = ranked
            output[q] = [a for a in ranked if a != q][:top_k]
        return output

    return rank
