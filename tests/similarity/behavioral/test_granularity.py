import math
from dataclasses import replace

import polars as pl
import pytest

from sonora.similarity.behavioral.baselines import fit_popularity
from sonora.similarity.behavioral.binary import fit_binary
from sonora.similarity.behavioral.evaluate import compare_popularity_matched, evaluate
from sonora.similarity.behavioral.granularity import loss_counts, scenarios
from sonora.similarity.behavioral.granularity_report import (
    fixed_groups,
    paired_stability,
    same_fold,
    support_stats,
)
from sonora.similarity.behavioral.splits import prepare_evaluation
from sonora.similarity.behavioral.weighted import fit_weighted


def frame(rows):
    return pl.DataFrame(
        rows, schema=["user_id", "artist_id", "listens", "active_days"], orient="row"
    )


@pytest.mark.parametrize("column", ["listens", "active_days"])
def test_cosine_against_direct_vectors(column):
    rows = frame(
        [
            ("1", "q", 20, 2),
            ("2", "q", 4, 4),
            ("1", "a", 9, 1),
            ("2", "a", 2, 2),
            ("3", "a", 1, 1),
            ("1", "b", 2, 2),
            ("2", "b", 7, 1),
            ("1", "c", 1, 1),
            ("1", "d", 10, 2),
            ("4", "alone", 3, 1),
        ]
    )
    vectors = {}
    for u, a, n in rows.select("user_id", "artist_id", column).iter_rows():
        vectors.setdefault(a, [0.0] * 4)[int(u) - 1] = math.log1p(n)
    rank = fit_weighted(rows.reverse(), column=column)
    for q, x in vectors.items():
        scores = {}
        for a, y in vectors.items():
            dot = sum(i * j for i, j in zip(x, y))
            if dot and q != a:
                scores[a] = round(dot / (math.hypot(*x) * math.hypot(*y)), 12)
        expected = sorted(scores, key=lambda a: (-scores[a], a))
        for k in (1, 2, 20):
            assert rank(list(vectors), k)[q] == expected[:k]
    assert rank(["unknown"], 10) == {"unknown": []}


def test_uniform_weights_match_binary_with_ties():
    rows = frame([(str(i), a, 1, 1) for i in range(5) for a in ["q", "a", "b", str(i)]])
    queries = ["q", "a", "0", "b"]
    assert fit_weighted(rows, column="listens")(queries, 2) == fit_binary(
        rows, measure="cosine"
    )(queries, 2)


def sample():
    return prepare_evaluation(
        frame(
            [
                (str(i), a, n, d)
                for i in range(10)
                for a, n, d in [
                    (f"q{i}", 20, 3),
                    (f"q{(i + 1) % 10}", 1, 1),
                    ("common", 3, 2),
                ]
                + [(str(j), 1, 1) for j in range(6)]
            ]
        )
    )


def test_restrictions_preserve_eligibility_and_full_targets():
    data = sample()
    restricted = replace(data, restrict=lambda x: x.filter(pl.col("listens") > 1))
    original = evaluate(data, fit_popularity)
    result = evaluate(restricted, fit_popularity)
    full = pl.col("view") == "full"
    columns = ["user_id", "query", "fold", "k", "targets", "repeat_targets"]
    assert (
        original.query_metrics.filter(full)
        .select(columns)
        .equals(result.query_metrics.filter(full).select(columns))
    )
    assert original.query_metrics["available"].any()
    assert not result.query_metrics["available"].any()
    # The union of query artists is still ranked in other folds for stability.
    assert result.rankings.join(result.query_metrics, on=["fold", "query"]).is_empty()
    assert result.query_metrics.filter(full)["ndcg_log_listens"].max() == 0
    assert compare_popularity_matched(restricted, result)["expected_recall"].max() == 0


def test_matched_budgets_and_training_only_losses():
    data = sample()
    losses = {"0": 5, "3": 2}
    cases = {name: sample for name, sample, _ in scenarios(data, losses)}
    for fold in range(5):
        original = data.training(fold)
        users = set(original["user_id"])
        for scenario in ("concentrated", "dispersed"):
            case = cases[scenario + "_0"]
            rows = case.training(fold)
            assert rows.equals(case.training(fold))
            assert case.queries.equals(data.queries)
            assert case.interactions.equals(data.interactions)
            removed = original.join(rows, on=["user_id", "artist_id"], how="anti")
            assert set(rows["user_id"]) == users
            assert removed.height == sum(losses.get(u, 0) for u in users)
            assert (removed["listens"] == 1).all()
            if scenario == "concentrated":
                assert dict(removed.group_by("user_id").len().iter_rows()) == {
                    u: n for u, n in losses.items() if u in users
                }
    assert any(
        not cases["concentrated_0"]
        .training(i)
        .equals(cases["concentrated_1"].training(i))
        for i in range(5)
    )


def test_benchmark_counts_must_match():
    measured = pl.DataFrame({"user_id": ["0"], "1_artists": [7], "1_found": [4]})
    pairs = sample().interactions
    assert loss_counts(pairs, measured) == {"0": 3}
    with pytest.raises(ValueError, match="Benchmark"):
        loss_counts(pairs, measured.with_columns(pl.lit(8).alias("1_artists")))


def test_original_groups_and_lost_connections():
    data = sample()
    case = replace(data, restrict=lambda x: x.filter(pl.col("listens") > 1))
    original = evaluate(data, fit_popularity)
    filtered = evaluate(case, fit_popularity)
    before = original.query_metrics.filter(
        (pl.col("view") == "full") & (pl.col("k") == 10)
    )
    after = filtered.query_metrics.filter(
        (pl.col("view") == "full") & (pl.col("k") == 10)
    )
    fixed = fixed_groups(before, after)
    assert fixed["group"].equals(before["group"])
    assert fixed["support"].max() == 0
    with pytest.raises(ValueError, match="Held-out"):
        fixed_groups(before, after.reverse())
    stats = support_stats(case, filtered.rankings, original.rankings)
    assert stats["positions"] == 0
    assert stats["no_shared"] == stats["original_positions"] > 0
    assert stats["retained_shared"] == 0


def test_same_fold_agreement_excludes_unavailable_and_short_lists():
    old = pl.DataFrame(
        {"fold": [0] * 4, "query": list("abcd"), "ranking": [list("0123456789")] * 4}
    )
    new = old.head(2).with_columns(ranking=pl.Series([list("0123456789"), ["x"]]))
    queries = pl.DataFrame({"fold": [0] * 4, "query": list("aabc")})
    stats = same_fold(old, new, queries)
    assert stats == {"lists": 3, "common_lists": 1, "overlap": 1.0, "rbo": 1.0}


def test_paired_stability_uses_common_pairs_and_equal_artists(tmp_path):
    base = tmp_path / "base"
    current = tmp_path / "current"
    base.mkdir()
    current.mkdir()
    rows = pl.DataFrame(
        {
            "query": ["a", "a", "b", "b"],
            "left_fold": [0, 0, 0, 1],
            "right_fold": [1, 2, 1, 2],
            "group": ["2-4"] * 4,
            "k": [10] * 4,
            "rbo": [1.0, 1.0, 0.0, 1.0],
            "overlap": [1.0, 1.0, 0.0, 1.0],
        }
    )
    rows.write_parquet(base / "comparisons.parquet")
    rows.head(3).with_columns(group=pl.lit("1"), rbo=pl.lit(0.25)).write_parquet(
        current / "comparisons.parquet"
    )
    pairs = paired_stability(base, current)
    assert set(pairs["group"]) == {"2-4", "all"}
    assert pairs["pairs"].to_list() == [3, 3]
    assert pairs["rbo"].to_list() == [0.5, 0.5]
    assert pairs["rbo_new"].to_list() == [0.25, 0.25]
