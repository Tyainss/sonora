"""Training evidence behind recommendations shown for held-out queries."""

import polars as pl

from sonora.similarity.behavioral.splits import EvaluationData, support_group


def recommendation_support(
    data: EvaluationData, rankings: pl.DataFrame, k: int
) -> pl.DataFrame:
    """Count support for each shown position, including pairs lost after filtering."""
    queries = data.queries.join(data.assignments, on="user_id").rename(
        {"artist_id": "query"}
    )
    shown = rankings.join(queries, on=["fold", "query"])

    def rows():
        for (fold,), frame in shown.partition_by("fold", as_dict=True).items():
            listeners = {
                artist: set(users)
                for artist, users in data.training(fold)
                .group_by("artist_id")
                .agg("user_id")
                .iter_rows()
            }
            for user, query, ranked in frame.select(
                "user_id", "query", "ranking"
            ).iter_rows():
                audience = listeners.get(query, set())
                for rank, artist in enumerate(ranked[:k], 1):
                    other = listeners.get(artist, set())
                    yield (
                        fold,
                        user,
                        query,
                        support_group(len(audience)),
                        rank,
                        artist,
                        len(other),
                        len(audience & other),
                    )

    return pl.DataFrame(
        rows(),
        schema={
            "fold": pl.Int64,
            "user_id": pl.String,
            "query": pl.String,
            "group": pl.String,
            "rank": pl.Int64,
            "artist_id": pl.String,
            "listeners": pl.Int64,
            "shared": pl.Int64,
        },
        orient="row",
    ).sort("fold", "user_id", "query", "rank")
