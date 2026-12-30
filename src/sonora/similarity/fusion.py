"""Combine artist similarity rankings and scores."""

import numpy as np


def reciprocal_rank_fusion(
    rankings: list[list[str]], *, k: int = 60, top_k: int = 10
) -> list[str]:
    """Rank artists by the sum of reciprocal ranks across input lists."""
    if k < 1 or top_k < 1:
        raise ValueError("k and top_k must be positive")

    scores: dict[str, float] = {}
    for ranking in rankings:
        if len(ranking) != len(set(ranking)):
            raise ValueError("Each ranking must contain unique artist IDs")
        for rank, artist_id in enumerate(ranking, start=1):
            scores[artist_id] = scores.get(artist_id, 0.0) + 1 / (k + rank)

    return sorted(scores, key=lambda artist_id: -scores[artist_id])[:top_k]


def interleave(first: list[str], second: list[str], *, top_k: int = 10) -> list[str]:
    """Take turns choosing the next unseen artist, even after a duplicate."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    sources = iter(first), iter(second)
    selected = {}
    while len(selected) < top_k:
        before = len(selected)
        for source in sources:
            for artist in source:
                if artist not in selected:
                    selected[artist] = None
                    break
            if len(selected) == top_k:
                break
        if before == len(selected):
            break
    return list(selected)


def standardized_scores(scores: dict[str, float]) -> dict[str, float]:
    """Standardize the observed scores for one query. A constant signal is neutral."""
    values = np.asarray(list(scores.values()), dtype=np.float64)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Expected finite scores")
    if np.ptp(values) == 0:
        return dict.fromkeys(scores, 0.0)
    return dict(
        zip(scores, ((values - values.mean()) / values.std()).tolist(), strict=True)
    )


def weighted_scores(
    tags: dict[str, float], cosine: dict[str, float]
) -> dict[str, float]:
    """Average two standardized scores. Missing evidence contributes zero."""
    a, b = standardized_scores(tags), standardized_scores(cosine)
    return {i: (a.get(i, 0.0) + b.get(i, 0.0)) / 2 for i in sorted(a.keys() | b.keys())}
