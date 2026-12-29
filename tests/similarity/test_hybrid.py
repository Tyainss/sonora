import numpy as np
import polars as pl
import pytest

from sonora.similarity import fusion, hybrid


def test_interleaving_skips_duplicates_within_a_turn():
    a, b = list("abcd"), list("aecd")
    assert fusion.interleave(a, b) == list("aebcd")
    assert fusion.interleave(b, a, top_k=4) == list("abec")
    assert fusion.interleave([], b, top_k=2) == list("ae")
    assert fusion.interleave(a, a) == a
    assert fusion.interleave([], []) == []
    with pytest.raises(ValueError):
        fusion.interleave(a, b, top_k=0)


def test_weighted_scores_use_observed_values_and_neutral_missing_scores():
    tags = {"a": 0.6, "b": 0.7, "c": 0.8}
    cosine = {"a": 0.0, "b": 0.2, "c": 0.4, "d": 0.8}
    scores = fusion.weighted_scores(tags, cosine)
    assert scores["a"] == pytest.approx(
        (-np.sqrt(1.5) - 0.35 / np.std(list(cosine.values()))) / 2
    )
    assert scores["d"] == pytest.approx(0.45 / np.std(list(cosine.values())) / 2)
    assert scores == pytest.approx(
        fusion.weighted_scores({k: 100 * v + 3 for k, v in tags.items()}, cosine)
    )
    assert fusion.standardized_scores({"a": 0.3, "b": 0.3}) == {"a": 0.0, "b": 0.0}
    with pytest.raises(ValueError):
        fusion.standardized_scores({"a": float("nan")})


def test_full_lists_can_promote_a_candidate_beyond_both_top_tens():
    tags = [f"a{i}" for i in range(10)] + ["shared"] + [f"b{i}" for i in range(10)]
    cosine = tags[11:] + ["shared"]
    scores = dict.fromkeys(tags, 0.0)
    result = hybrid.combine(tags, cosine, scores, scores)
    assert result[hybrid.TAGS] == tags[:10]
    assert result[hybrid.AUDIENCE] == cosine[:10]
    assert "shared" in result[hybrid.RRF]
    assert result[hybrid.WEIGHTED] == sorted(tags)[:10]
    assert all(len(set(items)) == 10 for items in result.values())


def test_rank_excludes_query_and_keeps_real_zero_distinct_from_missing():
    ids = list("abcdefghijklmn")
    pairs = pl.DataFrame({"artist_id": ids[:-1], "user_id": ["u"] * 12 + ["v"]})
    tags = pl.DataFrame({"artist_id": ids, "canonical_name": ids})
    emb = pl.DataFrame(
        {
            "artist_id": ids[:-2] + ["n"],
            "tags_sha256": ids[:-2] + ["n"],
            "model_revision": ids[:-2] + ["n"],
            "encoder_version": ids[:-2] + ["n"],
            "embedding": pl.Series(
                [[1.0] + [0.0] * 1023] * 13, dtype=pl.Array(pl.Float32, 1024)
            ),
        }
    )
    rankings, raw = hybrid.rank(["a"], set(ids), pairs, emb, tags)
    assert all("a" not in method["a"] for method in rankings.values())
    assert raw.filter(pl.col("candidate") == "m").select("tags", "cosine").row(0) == (
        None,
        0.0,
    )
    assert raw.filter(pl.col("candidate") == "n").select("tags", "cosine").row(0) == (
        1.0,
        None,
    )
    assert raw.height == 13


def test_retention_and_paired_differences():
    sets = {
        "Human": {
            "references": [
                {"artist_id": "q", "matches": [{"artist_id": i} for i in "abcd"]}
            ]
        }
    }
    rankings = {m: {"q": list("ac")} for m in hybrid.METHODS}
    rankings[hybrid.TAGS]["q"] = list("ab")
    rankings[hybrid.AUDIENCE]["q"] = list("ac")
    rankings[hybrid.RRF]["q"] = list("cd")
    ret = hybrid.retention(sets, rankings, {i: i for i in "qabcd"})
    assert ret["Source"].to_list() == ["Both", "Tags only", "Cosine only", "Neither"]
    assert ret[hybrid.RRF].to_list() == [None, None, 1, 2]
    scores = pl.DataFrame(
        [
            {
                "Reference set": "Human",
                "Artist": i,
                "Approach": m,
                "NDCG@10": v if m == hybrid.FIRST else 0.5,
            }
            for m in hybrid.METHODS
            for i, v in zip("abc", [0.25, 0.5, 1.0], strict=True)
        ]
    )
    row = (
        hybrid.contrasts(scores)
        .filter(pl.col("Method") == hybrid.FIRST, pl.col("Against") == hybrid.TAGS)
        .row(0, named=True)
    )
    assert (row["Wins"], row["Ties"], row["Losses"]) == (1, 1, 1)
    assert row["Gain"] == pytest.approx(1 / 12)
    assert row["Min without one"] == -0.125
    assert row["Max without one"] == 0.25
