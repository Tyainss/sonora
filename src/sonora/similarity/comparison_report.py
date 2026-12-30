"""Summarize the two completed evaluations of the frozen artist comparison."""

import json
from collections import Counter

import polars as pl

from sonora.data.paths import DEFAULT_DATA_PATHS
from sonora.similarity import blind
from sonora.similarity.behavioral.dataset import digest
from sonora.similarity.evaluation import load_artist_similarity_reference_sets

TAGS = "BGE-M3 tags"
AUDIENCE = "Binary cosine"
UNKNOWN = "Insufficient familiarity"


def decode(cases, key, responses):
    """Align by case ID, keeping votes and abstentions separate for each evaluator."""
    items = {case["id"]: case for case in cases}
    rows = []
    for assignment in key:
        case = items[assignment["id"]]
        shared = len(set(case["A"]) & set(case["B"]))
        for role, answers in responses.items():
            answer = answers[case["id"]]
            for question in blind.QUESTIONS:
                choice = answer[question]
                rows.append(
                    {
                        "Artist": case["artist"],
                        "Quartile": assignment["quartile"],
                        "Listeners": assignment["listeners"],
                        "Shared": shared,
                        "Evaluator": role,
                        "Question": question,
                        "Choice": assignment.get(choice, choice),
                    }
                )
    return pl.DataFrame(rows)


def preferences(votes, *, by_quartile=False, methods=(TAGS, AUDIENCE)):
    keys = ["Question", "Evaluator"]
    if by_quartile:
        keys.insert(0, "Quartile")
    return (
        votes.group_by(keys, maintain_order=True)
        .agg(
            [(pl.col("Choice") == c).sum().alias(c) for c in (*methods, "Tie", UNKNOWN)]
        )
        .sort("Quartile" if by_quartile else "Question", maintain_order=True)
    )


def agreement(votes):
    """Ties are valid judgments. Exclude a pair if either evaluator abstained."""
    paired = votes.pivot(on="Evaluator", index=["Artist", "Question"], values="Choice")
    listener, llm = pl.col("Listener"), pl.col("LLM")
    return (
        paired.filter((listener != UNKNOWN) & (llm != UNKNOWN))
        .group_by("Question", maintain_order=True)
        .agg(
            pl.len().alias("Judged by both"),
            (listener == llm).sum().alias("Same choice"),
            ((listener == "Tie") != (llm == "Tie")).sum().alias("One tie"),
            ((listener != llm) & (listener != "Tie") & (llm != "Tie"))
            .sum()
            .alias("Opposite methods"),
        )
    )


def reference_hits(sets, rankings):
    """Count judged query-match pairs, without producing a combined ranking."""
    rows = []
    for label, snapshot in sets.items():
        counts = Counter()
        for ref in snapshot["references"]:
            q = ref["artist_id"]
            for match in ref["matches"]:
                artist = match["artist_id"]
                counts[
                    artist in rankings[TAGS][q], artist in rankings[AUDIENCE][q]
                ] += 1
        rows.append(
            {
                "Reference set": label,
                "Both": counts[True, True],
                "Tags only": counts[True, False],
                "Cosine only": counts[False, True],
                "Neither": counts[False, False],
            }
        )
    return pl.DataFrame(rows)


def load_report(output):
    """Read the submitted files beside the questionnaire after both are validated."""
    if not blind.evaluations_complete(output):
        raise ValueError("Both evaluations are required")
    private = output / "private"
    meta = json.loads((private / "manifest.json").read_bytes())
    for path in (
        DEFAULT_DATA_PATHS.artist_similarity_evaluation,
        DEFAULT_DATA_PATHS.artist_similarity_llm_references,
        DEFAULT_DATA_PATHS.artist_similarity_reference_metadata,
    ):
        if digest(path) != meta["inputs"][path.as_posix()]:
            raise ValueError("Reference data changed since evaluation")
    sets = load_artist_similarity_reference_sets()
    snapshot = next(iter(sets.values()))
    if (
        digest(DEFAULT_DATA_PATHS.curated_artists)
        != snapshot["source_sha256"]["artists"]
    ):
        raise ValueError("Artist catalogue changed since evaluation")
    names = dict(
        pl.read_parquet(DEFAULT_DATA_PATHS.curated_artists)
        .select("artist_id", "canonical_name")
        .iter_rows()
    )
    runs = json.loads((private / "rankings.json").read_bytes())
    votes = completed_votes(output, runs["shared"], names)
    for method, rankings in runs["frozen"].items():
        if any(items != runs["shared"][method][q] for q, items in rankings.items()):
            raise ValueError(
                "This report assumes identical top tens in both catalogues"
            )
    return votes, sets, runs["shared"], names


def completed_votes(output, rankings, names):
    """Validate both submissions and reconstruct the exact anonymous lists."""
    if not blind.evaluations_complete(output):
        raise ValueError("Both evaluations are required")
    private = output / "private"
    meta = json.loads((private / "manifest.json").read_bytes())
    key = json.loads((private / "key.json").read_bytes())
    cases, expected = blind.anonymize(key, rankings, names, meta["assignment_seed"])
    study = blind.study_id(cases)
    if expected != key or study != meta["study"]:
        raise ValueError("Assignment key or rankings do not match the questionnaire")
    responses = {}
    for role, label in (("listener", "Listener"), ("llm", "LLM")):
        data = json.loads(
            (output / f"sonora-{role}.json").read_text(encoding="utf-8-sig")
        )
        responses[label] = {row["id"]: row for row in data["answers"]}
    return decode(cases, key, responses)


def ranked_lists(query, rankings, names, depth):
    return pl.DataFrame(
        {
            "Rank": range(1, depth + 1),
            **{
                method: [names[i] for i in rankings[method][query][:depth]]
                for method in (TAGS, AUDIENCE)
            },
        }
    )
