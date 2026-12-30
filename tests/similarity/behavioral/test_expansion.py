import polars as pl
import pytest

from sonora.similarity.behavioral.evaluate import evaluate
from sonora.similarity.behavioral.expansion import METHODS, expanded
from sonora.similarity.behavioral.expansion_report import contributions, scores
from sonora.similarity.behavioral.splits import prepare_evaluation


def sample():
    data = prepare_evaluation(
        pl.DataFrame(
            [
                (str(i), a, n, 2)
                for i in range(10)
                for a, n in [("q", 20), ("a", 2), (str(i), 20)]
            ],
            schema=["user_id", "artist_id", "listens", "active_days"],
            orient="row",
        )
    )
    extra = pl.DataFrame(
        {"user_id": ["x"] * 3, "artist_id": ["q", "new", "0"], "listens": [10, 1, 1]}
    )
    return data, extra


@pytest.mark.parametrize("method", METHODS)
def test_expanded_training(method):
    data, extra = sample()
    full = expanded(data, extra)
    fixed = expanded(data, extra, fixed=True)
    for case in [full, fixed]:
        assert case.interactions is data.interactions
        assert case.queries is data.queries
        assert case.assignments is data.assignments
        for f in range(5):
            train = case.training(f)
            assert set(train["user_id"]) == set(data.training(f)["user_id"]) | {"x"}
            assert "active_days" not in train.columns
            catalogue = set(data.training(f)["artist_id"])
            assert set(train["artist_id"]) == (
                catalogue if case is fixed else catalogue | set(extra["artist_id"])
            )
        result = evaluate(case, METHODS[method])
        zero = result.query_metrics.filter(
            (pl.col("query") == "0") & (pl.col("view") == "full")
        )
        assert zero["support"].unique().to_list() == [int(case is full)]
        assert zero["targets"].unique().to_list() == [2]
        assert ("new" in result.rankings["ranking"].explode(empty_as_null=False)) == (
            case is full
        )


def test_reject_overlap_and_duplicates():
    data, extra = sample()
    with pytest.raises(ValueError, match="pilot"):
        expanded(data, extra.with_columns(user_id=pl.lit("0")))
    with pytest.raises(ValueError, match="Invalid"):
        expanded(data, pl.concat([extra, extra]))


def test_changes_use_original_denominators():
    def frame(values, served):
        return pl.DataFrame(
            {
                "user_id": ["a", "a", "b"],
                "returned": served,
                "ndcg_log_listens": values,
                "recall": values,
            }
        )

    before = frame([0.2, 0.0, 0.4], [True, False, True])
    middle = frame([0.4, 0.0, 0.4], [True, False, True])
    after = frame([0.3, 0.6, 0.4], [True, True, True])
    result = contributions(before, middle, after)
    assert result.select("evidence", "catalogue", "new_queries", "total").mean().row(
        0
    ) == pytest.approx((0.05, -0.025, 0.15, 0.175))
    with pytest.raises(ValueError, match="served"):
        contributions(after, middle, before)


def test_common_and_new_scores():
    data, extra = sample()

    def rows(case):
        return evaluate(case, METHODS["popularity"]).query_metrics.filter(
            (pl.col("view") == "full") & (pl.col("k") == 10)
        )

    old = rows(data)
    new = rows(expanded(data, extra)).with_columns(old["group"])
    result = scores(old, new).filter(pl.col("group") == "all")
    assert dict(result.select("subset", "queries").iter_rows()) == {
        "all": 20,
        "both": 10,
        "new": 1,
    }
