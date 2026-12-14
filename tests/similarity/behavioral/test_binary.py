from fractions import Fraction
from functools import partial

import polars as pl
import pytest

from sonora.similarity.behavioral.binary import fit_binary
from sonora.similarity.behavioral.diagnostics import recommendation_support
from sonora.similarity.behavioral.evaluate import evaluate
from sonora.similarity.behavioral.splits import prepare_evaluation


def interactions(audiences):
    return pl.DataFrame(
        [
            (str(u), a, 20 if a == "query" else 1, 1)
            for a, users in audiences.items()
            for u in users
        ],
        schema=["user_id", "artist_id", "listens", "active_days"],
        orient="row",
    )


@pytest.mark.parametrize("measure", ["cosine", "jaccard", "lift"])
def test_rankings_against_exact_set_scores(measure):
    audiences = {
        "query": {1, 2, 3, 4},
        "twin": {1, 2, 3, 4},
        "z": {1, 2, 5, 6},
        "a": {1},
        "c": {1, 2, 3, 5, 6, 7, 8},
        "b": {1, 2},
        "isolated": {9},
    }
    training = interactions(audiences)
    rank = fit_binary(training, measure=measure)
    reversed_rank = fit_binary(training.reverse(), measure=measure)

    for q, users in audiences.items():
        scores = {}
        for artist, other in audiences.items():
            shared = len(users & other)
            if artist != q and shared:
                product = len(users) * len(other)
                scores[artist] = {
                    "cosine": Fraction(shared**2, product),
                    "jaccard": Fraction(shared, len(users | other)),
                    "lift": Fraction(shared * 9, product),
                }[measure]
        expected = sorted(scores, key=lambda a: (-scores[a], a))
        for k in (1, 2, 3, 4, 20):
            assert rank(list(audiences), k)[q] == expected[:k]
            assert reversed_rank([q], k)[q] == expected[:k]
    assert rank(["unknown"], 10) == {"unknown": []}


@pytest.mark.parametrize("measure", ["cosine", "jaccard", "lift"])
def test_one_offs_ties_and_short_lists_across_folds(measure):
    data = prepare_evaluation(
        interactions({"query": range(10), **{f"solo{i}": [i] for i in range(10)}})
    )
    result = evaluate(data, partial(fit_binary, measure=measure))
    for fold, query, ranking in result.rankings.iter_rows():
        assert query == "query"
        assert ranking == sorted(set(data.training(fold)["artist_id"]) - {query})
        assert len(ranking) == 8
    assert not result.query_metrics.filter(pl.col("k") == 10)["complete"].any()
    assert result.stability.filter(pl.col("k") == 10)["valid"].sum() == 0


def test_recommendation_support_uses_only_training_users_and_returned_positions():
    data = prepare_evaluation(
        interactions({"query": range(10), "common": range(10), "rare": [0, 1, 2]})
    )
    rankings = pl.DataFrame(
        {"fold": range(5), "query": ["query"] * 5, "ranking": [["rare", "common"]] * 5}
    )
    shown = recommendation_support(data, rankings, 1)
    assert shown.height == 10
    for row in shown.iter_rows(named=True):
        held = set(data.assignments.filter(pl.col("fold") == row["fold"])["user_id"])
        assert row["user_id"] in held
        assert row["artist_id"] == "rare"
        assert row["listeners"] == row["shared"] == len({"0", "1", "2"} - held)
    assert recommendation_support(data, rankings.clear(), 10).is_empty()
