"""Reference ranking by distinct training listeners."""

import polars as pl

from sonora.similarity.behavioral.splits import listener_support


def fit_popularity(training: pl.DataFrame):
    support = listener_support(training)
    order = sorted(support, key=lambda a: (-support[a], a))

    def rank(queries: list[str], top_k: int) -> dict[str, list[str]]:
        head = order[: top_k + 1]
        return {q: [a for a in head if a != q][:top_k] for q in queries}

    return rank
