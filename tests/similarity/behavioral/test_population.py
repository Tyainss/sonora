import polars as pl
import pytest
from polars.testing import assert_frame_equal

from sonora.similarity.behavioral import expansion, population
from sonora.similarity.behavioral.evaluate import evaluate
from sonora.similarity.behavioral.population_report import changes
from sonora.similarity.behavioral.splits import prepare_evaluation


def test_nested_population_keeps_earlier_profiles():
    previous = pl.DataFrame({"user_id": ["x"], "artist_id": ["a"], "listens": [1]})
    current = pl.concat([previous, previous.with_columns(user_id=pl.lit("y"))])
    population.check_nested(previous, current)
    with pytest.raises(ValueError, match="changed"):
        population.check_nested(previous, current.with_columns(listens=pl.lit(2)))
    with pytest.raises(ValueError, match="changed"):
        population.check_nested(previous, current.tail(1))


def test_fixed_catalogue_uses_preceding_fold_and_preserves_holdouts():
    pilot = prepare_evaluation(
        pl.DataFrame(
            [(str(i), artist, 20, 2) for i in range(10) for artist in ("q", str(i))],
            schema=["user_id", "artist_id", "listens", "active_days"],
            orient="row",
        )
    )
    extra = pl.DataFrame(
        {"user_id": ["x", "x"], "artist_id": ["q", "old"], "listens": [1, 1]}
    )
    more = pl.concat(
        [
            extra,
            extra.with_columns(
                user_id=pl.lit("y"), artist_id=pl.Series(["old", "new"])
            ),
        ]
    )
    previous = expansion.expanded(pilot, extra)
    current = expansion.expanded(pilot, more)
    fixed = population.fixed_catalogue(pilot, previous, current)
    assert fixed.queries is pilot.queries
    assert fixed.interactions is pilot.interactions
    for fold in range(5):
        training = fixed.training(fold)
        assert set(training["artist_id"]) == set(previous.training(fold)["artist_id"])
        assert training.filter(pl.col("artist_id") == "old").height == 2
        held = pilot.assignments.filter(pl.col("fold") == fold)["user_id"]
        assert not set(training["user_id"]) & set(held)
    full = evaluate(current, expansion.METHODS["binary"])
    reduced = evaluate(current, expansion.METHODS["binary"], stability=False)
    assert_frame_equal(full.rankings, reduced.rankings)
    assert_frame_equal(full.query_metrics, reduced.query_metrics)
    assert_frame_equal(full.summary, reduced.summary)
    assert reduced.stability.is_empty()


def test_additive_changes_include_unserved_queries():
    def frame(scores, served):
        return pl.DataFrame(
            {
                "user_id": ["u", "u", "v"],
                "returned": served,
                "ndcg_log_listens": scores,
                "recall": scores,
            }
        )

    old = frame([0.2, 0.0, 0.4], [True, False, True])
    middle = frame([0.4, 0.0, 0.3], [True, False, True])
    new = frame([0.3, 0.6, 0.3], [True, True, True])
    result = changes(old, middle, new, 70, 500)
    for row in result.iter_rows(named=True):
        assert row["improved"] == row["declined"] == 1
        assert row["total"] == pytest.approx(0.125)
        assert row["total"] == pytest.approx(
            row["evidence"] + row["catalogue"] + row["new_queries"]
        )


def test_restricted_ranking_reuses_only_surviving_lists():
    training = pl.DataFrame(
        {"user_id": ["u"] * 5, "artist_id": ["a", "b", "c", "d", "e"]}
    )
    rank = expansion.METHODS["binary"]
    queries = ["a", "b"]
    full = rank(
        pl.concat([training, training.head(1).with_columns(artist_id=pl.lit("0"))])
    )(queries, 2)
    assert population.restrict_ranker(full)(training)(queries, 2) == rank(training)(
        queries, 2
    )
    assert population.restrict_ranker(rank(training)(queries, 2))(training)(
        queries, 2
    ) == rank(training)(queries, 2)
