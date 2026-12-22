import hashlib
import json
from collections import Counter

import polars as pl
import pytest

from sonora.similarity import blind, comparison


def test_owner_is_identified_across_namespaces():
    detailed = [{"username": " Name ", "user_id": "uuid-1"}]
    aggregated = [
        {"directory": hashlib.sha256(b"other").hexdigest(), "user_id": "uuid-2"}
    ]
    assert comparison.listener_ids(detailed, aggregated, "NAME") == {"uuid-2"}
    assert comparison.listener_ids(detailed, aggregated, "Other") == {"uuid-1"}
    assert comparison.listener_ids(detailed, aggregated, "absent") == {
        "uuid-1",
        "uuid-2",
    }
    with pytest.raises(ValueError, match="account"):
        comparison.listener_ids(
            detailed,
            [{"directory": hashlib.sha256(b"name").hexdigest(), "user_id": "x"}],
            "NAME",
        )
    with pytest.raises(ValueError, match="listener ID"):
        comparison.listener_ids(
            detailed, [dict(aggregated[0], user_id="uuid-1")], "name"
        )


def test_catalogue_identity_and_pins(tmp_path):
    artists = pl.DataFrame(
        {"artist_id": ["a", "b"], "canonical_name": ["Alpha", "Beta"]}
    )
    comparison.check_identity(artists, artists.reverse())
    for bad in (
        artists.head(1),
        artists.with_columns(pl.col("canonical_name").reverse()),
    ):
        with pytest.raises(ValueError, match="artist IDs"):
            comparison.check_identity(artists, bad)
    path = tmp_path / "input"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="pinned"):
        comparison._check(path, hashlib.sha256(b"original").hexdigest())


def test_rank_limits_before_top_k_and_excludes_query():
    ids = ["q", "outside", *list("abcdefghij")]
    pairs = pl.DataFrame({"artist_id": ids, "user_id": ["u"] * len(ids)})
    tags = pl.DataFrame({"artist_id": ids, "canonical_name": ids})
    embeddings = pl.DataFrame(
        {
            "artist_id": ids,
            "tags_sha256": ids,
            "model_revision": ids,
            "encoder_version": ids,
            "embedding": pl.Series(
                [[1.0] + [0.0] * 1023] * len(ids), dtype=pl.Array(pl.Float32, 1024)
            ),
        }
    )
    candidates = set(ids) - {"outside"}
    rankings = comparison.rank(["q"], candidates, pairs, embeddings, tags)
    for lists in rankings.values():
        assert lists["q"] == list("abcdefghij")


def test_missing_targets_keep_original_denominators():
    snapshot = {
        "candidate_artist_ids": list("qabcdef"),
        "references": [
            {
                "artist_id": "q",
                "canonical_name": "Query",
                "matches": [{"artist_id": i} for i in "abcde"],
            }
        ],
    }
    result = comparison.score(
        {"one": snapshot, "two": snapshot}, {"method": {"q": list("abcdf")}}, "Shared"
    )
    assert result["Reference set"].to_list() == ["one", "two"]
    assert result["Recall@5"].to_list() == [0.8, 0.8]
    assert result["Recall@10"].to_list() == [0.8, 0.8]
    assert result["NDCG@10"].max() < 1


def test_sample_uses_only_eligible_artists_and_is_order_independent():
    ids = [str(i) for i in range(41)]
    labels = ["rock", "pop", "folk", "jazz", "rap"]
    tags = pl.DataFrame(
        {
            "artist_id": ids,
            "tags": [[{"name": labels[i % 5], "weight": 10}] for i in range(41)],
        }
    )
    counts = {q: i + 1 for i, q in enumerate(ids)}
    eligible = set(ids[:-1])
    selected = blind.sample(eligible, counts, tags)
    assert selected == blind.sample(eligible, counts, tags.reverse())
    assert len({r["artist_id"] for r in selected}) == 20
    assert {r["artist_id"] for r in selected} <= eligible
    for quartile in range(1, 5):
        rows = [r for r in selected if r["quartile"] == quartile]
        assert len(rows) == len({r["genre"] for r in rows}) == 5
        assert all(10 * (quartile - 1) < r["listeners"] <= 10 * quartile for r in rows)


def test_exports_match_do_not_leak_and_keep_rank(tmp_path):
    names = {str(i): f"Artist {i}" for i in range(30)}
    names["29"] = "</script> & É"
    selected = [{"artist_id": str(i), "quartile": 1} for i in range(20)]
    rankings = {
        "method one": {str(i): [str(j) for j in range(20, 30)] for i in range(20)},
        "method two": {
            str(i): [str(j) for j in reversed(range(20, 30))] for i in range(20)
        },
    }
    (tmp_path / "private").mkdir()
    study = blind.export(tmp_path, selected, rankings, names, "fixed")
    html = (tmp_path / "questionnaire.html").read_text(encoding="utf-8")
    prompt = (tmp_path / "independent_evaluation.md").read_text(encoding="utf-8")
    public = json.loads(html.split('id="data">')[1].split("</script>")[0])
    cases = json.loads(prompt.split("## Cases\n")[1])
    assert public["study"] == study and study in prompt
    assert public["cases"] == cases
    assert all(
        term not in html + prompt
        for term in [*rankings, "quartile", "artist_id", "assignment_seed"]
    )
    key = json.loads((tmp_path / "private/key.json").read_bytes())
    assert (cases, key) == blind.anonymize(selected, rankings, names, "fixed")
    assert Counter(row["A"] for row in key) == dict.fromkeys(rankings, 10)
    for case, row in zip(cases, key, strict=True):
        assert case["id"] == row["id"] and row["A"] != row["B"]
        for side in ("A", "B"):
            assert case[side] == [
                names[q] for q in rankings[row[side]][row["artist_id"]][:5]
            ]


@pytest.mark.parametrize("role", ["listener", "llm"])
def test_validate_separate_responses(role):
    ids = ["Q01", "Q02"]
    answers = [
        {"id": q, "similarity": "Tie", "appeal": "Insufficient familiarity"}
        for q in ids
    ]
    response = {"study": "id", "evaluator": role, "answers": answers}
    blind.validate_answers(response, "id", role, ids)
    for change in (
        {"study": "other"},
        {"evaluator": "wrong"},
        {"answers": answers[:1]},
        {"answers": answers[:1] * 2},
        {"answers": [answers[0], dict(answers[1], appeal="invalid")]},
    ):
        with pytest.raises(ValueError):
            blind.validate_answers(response | change, "id", role, ids)


def test_scores_wait_for_both_complete_matching_responses(tmp_path):
    (tmp_path / "private").mkdir()
    blind.write_json(
        tmp_path / "private" / "manifest.json", {"study": "abc", "blind_queries": 1}
    )
    assert not blind.evaluations_complete(tmp_path)
    response = {
        "study": "abc",
        "evaluator": "listener",
        "answers": [{"id": "Q01", "similarity": "A", "appeal": "B"}],
    }
    blind.write_json(tmp_path / "sonora-listener.json", response)
    assert not blind.evaluations_complete(tmp_path)
    blind.write_json(tmp_path / "sonora-llm.json", response)
    with pytest.raises(ValueError, match="evaluator"):
        blind.evaluations_complete(tmp_path)
    blind.write_json(tmp_path / "sonora-llm.json", dict(response, evaluator="llm"))
    assert blind.evaluations_complete(tmp_path)


def test_decode_pairs_by_case_and_excludes_abstentions_from_agreement():
    from sonora.similarity import comparison_report as report

    cases = [
        {"id": q, "artist": q, "A": ["a", "b"], "B": ["b", "c"]}
        for q in ["x", "y", "z", "w"]
    ]
    tags, cosine = report.TAGS, report.AUDIENCE
    key = [
        {"id": case["id"], "A": a, "B": b, "listeners": i + 1, "quartile": i // 2 + 1}
        for i, (case, (a, b)) in enumerate(
            zip(cases, [(tags, cosine), (cosine, tags)] * 2, strict=True)
        )
    ]

    def responses(choices):
        return {
            case["id"]: {"similarity": choice, "appeal": "B"}
            for case, choice in zip(cases, choices, strict=True)
        }

    votes = report.decode(
        cases[::-1],
        key,
        {
            "Listener": responses(["A", "A", "Tie", report.UNKNOWN]),
            "LLM": responses(["B", "Tie", "Tie", "A"]),
        },
    )
    assert len(votes) == 16
    assert votes["Shared"].unique().to_list() == [1]
    result = report.preferences(votes).filter(
        pl.col("Evaluator") == "Listener", pl.col("Question") == "similarity"
    )
    assert result.select(tags, cosine, "Tie", report.UNKNOWN).row(0) == (1, 1, 1, 1)
    groups = report.preferences(votes, by_quartile=True)
    assert groups.height == 8
    assert groups.filter(pl.col("Quartile") == 2)[report.UNKNOWN].sum() == 1
    agreement = report.agreement(votes)
    assert agreement.rows() == [
        ("similarity", 3, 1, 1, 1),
        ("appeal", 4, 4, 0, 0),
    ]


def test_reference_hits_count_each_query_separately():
    from sonora.similarity import comparison_report as report

    refs = [
        {"artist_id": q, "matches": [{"artist_id": i} for i in "abcd"]}
        for q in ("x", "y")
    ]
    runs = {
        report.TAGS: {"x": ["a", "b"], "y": ["b"]},
        report.AUDIENCE: {"x": ["b", "c"], "y": ["a"]},
    }
    result = report.reference_hits({"Listener": {"references": refs}}, runs)
    assert result.row(0) == ("Listener", 1, 2, 2, 3)
