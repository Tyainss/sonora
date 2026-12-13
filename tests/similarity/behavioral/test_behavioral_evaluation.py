import json
import math
from datetime import UTC, datetime

import polars as pl
import pytest

from sonora.data.paths import DataPaths
from sonora.similarity.behavioral.baselines import fit_popularity
from sonora.similarity.behavioral.dataset import (
    digest,
    eligible_queries,
    load_interactions,
)
from sonora.similarity.behavioral.evaluate import evaluate, evaluate_rankings
from sonora.similarity.behavioral.metrics import score_user, summarize
from sonora.similarity.behavioral.splits import prepare_evaluation
from sonora.similarity.behavioral.stability import agreement, compare_folds


def frame(rows):
    return pl.DataFrame(
        rows, schema=["user_id", "artist_id", "listens", "active_days"], orient="row"
    )


def test_snapshot(tmp_path):
    p = DataPaths(tmp_path)
    p.curated_dir.mkdir()
    pl.DataFrame({"artist_id": ["a"]}).write_parquet(p.curated_artists)
    pl.DataFrame(
        {
            "user_id": ["u"] * 3,
            "artist_id": ["a"] * 3,
            "listened_at": [datetime(2020, 1, d, tzinfo=UTC) for d in (1, 1, 2)],
        }
    ).write_parquet(p.curated_listening_events)
    m = {
        "schema_version": 2,
        "generation_id": "id",
        "record_count": 3,
        "sources": [{"user_id": "u", "record_count": 4, "undated_record_count": 1}],
        "tables": {
            k: {"sha256": digest(getattr(p, k))}
            for k in ("curated_artists", "curated_listening_events")
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    assert load_interactions(p)[0].rows() == [("u", "a", 3, 2)]
    p.curated_artists.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Checksum"):
        load_interactions(p)


def test_queries():
    pairs = frame(
        [("u", str(i), n, 1) for i, n in enumerate([20, 10, 10, 9, 2, 1])]
        + [("v", "x", 9, 1)]
    )
    assert eligible_queries(pairs)["artist_id"].to_list() == ["0", "1", "2"]


def sample():
    return frame(
        [
            (str(i), a, n, 1)
            for i in range(11)
            for a, n in [("q", 20), ("a", 2), ("b", 1), ("solo" + str(i), 20)]
        ]
    )


def test_pipeline(tmp_path):
    data = prepare_evaluation(sample())
    assert data.assignments.equals(prepare_evaluation(sample().reverse()).assignments)
    assert sorted(data.assignments.group_by("fold").len()["len"]) == [2, 2, 2, 2, 3]
    assert data.assignments["user_id"].n_unique() == 11
    calls = []

    def fit(training):
        f = len(calls)
        held = set(data.assignments.filter(pl.col("fold") == f)["user_id"])
        assert set(training["user_id"]) == set(map(str, range(11))) - held
        calls.append(f)
        return fit_popularity(training)

    result = evaluate(data, fit)
    assert len(calls) == 5
    assert result.rankings.filter(pl.col("query") == "q")["ranking"][0].to_list()[
        :2
    ] == ["a", "b"]
    pre = {f: {} for f in calls}
    for f, q, r in result.rankings.iter_rows():
        pre[f][q] = r
    assert evaluate_rankings(data, pre).query_metrics.equals(result.query_metrics)
    result.export(tmp_path / "run", {})
    assert pl.read_parquet(tmp_path / "run/summary.parquet").equals(result.summary)
    for invalid in [["q"], ["a", "a"], ["unknown"]]:
        pre[0]["q"] = invalid
        with pytest.raises(ValueError, match="Invalid ranking"):
            evaluate_rankings(data, pre)
    del pre[0]["q"]
    with pytest.raises(ValueError, match="coverage"):
        evaluate_rankings(data, pre)


def test_metrics():
    history = {"q": (20, 1), "a": (2, 2), "b": (1, 1), "missing": (9, 3)}
    rows = list(
        score_user("u", 0, history, ["q"], {"q": 1, "a": 1, "b": 1}, {"q": ["x", "a"]})
    )
    available, full = rows[1], rows[4]
    discount = 1 / math.log2(3)
    assert available["ndcg_log_listens"] == pytest.approx(
        math.log(3) * discount / (math.log(3) + math.log(2) * discount)
    )
    assert full["ndcg_listens"] == pytest.approx(
        2 * discount / (9 + 2 * discount + 0.5)
    )
    assert full["ndcg_log_days"] == pytest.approx(
        math.log(3)
        * discount
        / (math.log(4) + math.log(3) * discount + math.log(2) * 0.5)
    )
    assert available["recall"] == 1 and full["recall"] == 0.5
    assert not full["complete"] and full["relevant_coverage"] == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "support,expected", [({}, None), ({"q": 1}, None), ({"q": 1, "a": 1}, 0.0)]
)
def test_unserved(support, expected):
    rows = list(score_user("u", 0, {"q": (10, 1), "a": (1, 1)}, ["q"], support, {}))
    assert rows[0]["ndcg_listens"] == expected
    assert rows[-1]["ndcg_listens"] == 0
    assert rows[-1]["recall"] is None
    assert all(
        r["ndcg_listens"] is None
        for r in score_user("u", 0, {"q": (10, 1)}, ["q"], support, {})
    )


def test_macro():
    rows = []
    for u, queries, ranked in [("u", ["q", "a"], {}), ("v", ["q"], {"q": ["a"]})]:
        rows.extend(
            score_user(
                u, 0, {"q": (10, 2), "a": (10, 2)}, queries, {"q": 1, "a": 2}, ranked
            )
        )
    summary = summarize(pl.DataFrame(rows))[1]
    assert (
        summary.filter(pl.col("group") == "all")["ndcg_listens"].to_list() == [0.5] * 6
    )


def test_ideal_replaces_query_at_depth_twenty():
    history = {str(i): (30 - i, 1) for i in range(21)}
    ranked = [str(i) for i in range(1, 21)]
    rows = list(
        score_user("u", 0, history, ["0"], dict.fromkeys(history, 1), {"0": ranked})
    )
    assert all(row["ndcg_log_listens"] == 1 for row in rows)
    assert rows[-1]["recall"] == 1


def test_empty_lists_are_retained():
    data = prepare_evaluation(sample())
    result = evaluate(
        data, lambda training: lambda queries, k: {q: [] for q in queries}
    )
    assert result.rankings.height > 0
    assert result.query_metrics["ndcg_listens"].max() == 0
    assert result.stability["valid"].sum() == 0
    assert result.stability["rbo"].null_count() == result.stability.height


def test_invalid_interactions():
    pairs = sample()
    with pytest.raises(ValueError, match="unique"):
        prepare_evaluation(pl.concat([pairs, pairs.head(1)]))
    with pytest.raises(ValueError, match="counts"):
        prepare_evaluation(pairs.with_columns(pl.lit(0).alias("active_days")))
    with pytest.raises(ValueError, match="five"):
        prepare_evaluation(pairs.head(4))


def test_stability():
    a = list("abcde")
    assert dict(agreement(a, a))[5] == (1, 1)
    assert dict(agreement(a, list("12345")))[5] == (0, 0)
    overlap, rbo = dict(agreement(a, a[::-1]))[5]
    assert overlap == 1 and 0 < rbo < 1
    assert dict(agreement(a, list("bacde")))[5][1] == pytest.approx(
        1 - 1 / sum(0.9**i for i in range(5))
    )
    _, summary = compare_folds(
        ["q"], [{"q": 1}] * 3 + [{}], {0: {"q": a}, 1: {"q": a}, 2: {"q": ["a"]}, 3: {}}
    )
    row = summary.filter((pl.col("group") == "all") & (pl.col("k") == 5)).row(
        0, named=True
    )
    assert (
        row["pairs"],
        row["available"],
        row["returned"],
        row["valid"],
        row["rbo"],
    ) == (6, 3, 3, 1, 1)
