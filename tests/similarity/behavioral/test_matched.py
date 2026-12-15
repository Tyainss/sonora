from collections import Counter
from itertools import permutations, product
from statistics import mean

import polars as pl
import pytest

from sonora.similarity.behavioral.binary import fit_binary
from sonora.similarity.behavioral.evaluate import compare_popularity_matched, evaluate
from sonora.similarity.behavioral.metrics import METRICS, score_user
from sonora.similarity.behavioral.splits import prepare_evaluation


def test_expectation_matches_every_legal_ranking():
    # q shares the first pool. c and e are unheard, f is the only artist at 7.
    support = {"q": 2, "a": 2, "b": 2, "c": 2, "d": 3, "e": 3, "f": 7}
    history = {
        "q": (20, 6),
        "a": (10, 2),
        "b": (1, 1),
        "d": (4, 3),
        "f": (3, 1),
        "missing": (40, 4),
    }

    def score(ranking, sizes=None):
        return list(
            score_user(
                "u", 0, history, ["q"], support, {"q": ranking}, matched_sizes=sizes
            )
        )

    # Interleave the pools across the cutoff at five.
    exact = [
        score([a, d, b, "f", e, c])
        for (a, b, c), (d, e) in product(permutations("abc"), permutations("de"))
    ]
    for i, row in enumerate(score("adbfec", Counter(support.values()))):
        for metric in METRICS:
            assert row[metric] == pytest.approx(mean(r[i][metric] for r in exact))
        assert row["complete"] == (row["k"] == 5)


def test_matched_missing_empty_and_undefined():
    support = {"q": 1, "x": 2}
    for query, ranking in [("q", {"q": []}), ("missing", {})]:
        history = {query: (20, 3), "x": (1, 1)}
        rows = list(
            score_user(
                "u",
                0,
                history,
                [query],
                support,
                ranking,
                matched_sizes=Counter(support.values()),
            )
        )
        assert rows[0]["ndcg_log_listens"] == (0 if query == "q" else None)
        assert rows[-1]["ndcg_log_listens"] == 0
        assert all(r["recall"] is None and not r["returned"] for r in rows)

    undefined = list(
        score_user(
            "u",
            0,
            {"q": (20, 3)},
            ["q"],
            support,
            {"q": ["x"]},
            matched_sizes=Counter(support.values()),
        )
    )
    assert all(r[m] is None for r in undefined for m in METRICS)


def test_matched_summary_preserves_macro_averages_and_coverage():
    # Both available candidates have the same audience size. When the query
    # is also in this group the two remaining artists exhaust the pool.
    pairs = pl.DataFrame(
        [
            (str(i), a, n, 1)
            for i in range(10)
            for a, n in [
                ("q", 20),
                ("a", 20 if i == 0 else 2),
                ("b", 1),
                (f"solo{i}", 20),
            ]
        ],
        schema=["user_id", "artist_id", "listens", "active_days"],
        orient="row",
    )
    data = prepare_evaluation(pairs)
    result = evaluate(data, lambda training: fit_binary(training, measure="cosine"))
    comparison = compare_popularity_matched(data, result)
    assert comparison.select(result.summary.columns).equals(result.summary)
    for row in comparison.iter_rows(named=True):
        for m in METRICS:
            if row[m] is None:
                assert row["expected_" + m] is None and row["delta_" + m] is None
            else:
                assert row["delta_" + m] == pytest.approx(row[m] - row["expected_" + m])
    # Each user's two common targets always appear, whichever order is drawn.
    recall = comparison.filter((pl.col("group") == "all") & (pl.col("view") == "full"))
    # One repeat hit out of two targets per served query. Each user has one
    # missing solo query, alongside two served queries for user 0 and one otherwise.
    assert recall["expected_recall"].to_list() == pytest.approx(
        [0.1 * (1 / 3) + 0.9 * (1 / 4)] * 3
    )
