"""Evaluate hybrid rankings on the two frozen sets of artist judgments."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal

from sonora.similarity import comparison, fusion
from sonora.similarity.behavioral import population, population_report
from sonora.similarity.behavioral.binary import fit_binary
from sonora.similarity.behavioral.dataset import digest
from sonora.similarity.comparison_report import AUDIENCE, TAGS
from sonora.similarity.embeddings import find_similar_tag_artists

OUTPUT = Path(".cache/artist-hybrid-2500-ndcg5")
METRICS = ["Recall@5", "Recall@10", "NDCG@5", "NDCG@10"]
SHARED = "Shared 493"
FROZEN = "Frozen 500"
FIRST = "Cosine first"
SECOND = "Tags first"
RRF = "RRF"
WEIGHTED = "Weighted"
METHODS = (TAGS, AUDIENCE, FIRST, SECOND, RRF, WEIGHTED)
K = 10
RRF_K = 60


def combine(tags, cosine, tag_scores, cosine_scores):
    """Use complete source rankings and truncate only the final recommendations."""
    weighted = fusion.weighted_scores(tag_scores, cosine_scores)
    return {
        TAGS: tags[:K],
        AUDIENCE: cosine[:K],
        FIRST: fusion.interleave(cosine, tags, top_k=K),
        SECOND: fusion.interleave(tags, cosine, top_k=K),
        RRF: fusion.reciprocal_rank_fusion([tags, cosine], k=RRF_K, top_k=K),
        WEIGHTED: sorted(weighted, key=lambda a: (-weighted[a], a))[:K],
    }


def rank(queries, candidates, pairs, embeddings, tags):
    training = pairs.filter(pl.col("artist_id").is_in(candidates))
    audiences = {
        a: set(users)
        for a, users in training.group_by("artist_id").agg("user_id").iter_rows()
    }
    cosine = fit_binary(training, measure="cosine")(queries, len(candidates) - 1)
    rankings = {name: {} for name in METHODS}
    details = []
    for q in queries:
        matches = find_similar_tag_artists(
            embeddings, tags, q, candidate_ids=candidates, top_k=len(candidates) - 1
        )
        tag_scores = dict(matches.select("artist_id", "similarity").iter_rows())
        # The binary ranker returns positive overlaps only. Retain actual zero
        # cosines for normalization and omit artists with no audience.
        audience = audiences[q]
        cosine_scores = {
            a: len(audience & users) / math.sqrt(len(audience) * len(users))
            for a, users in audiences.items()
            if a != q
        }
        if set(cosine[q]) != {a for a, value in cosine_scores.items() if value > 0}:
            raise ValueError("Incomplete binary ranking")
        result = combine(list(tag_scores), cosine[q], tag_scores, cosine_scores)
        for method, items in result.items():
            if len(set(items)) != K or q in items or not set(items) <= candidates:
                raise ValueError(f"Invalid {method} list for {q}")
            rankings[method][q] = items
        for a in sorted(candidates - {q}):
            details.append(
                {
                    "query": q,
                    "candidate": a,
                    "tags": tag_scores.get(a),
                    "cosine": cosine_scores.get(a),
                }
            )
    return rankings, pl.DataFrame(details)


def retention(sets, rankings, names):
    """Use each reference pair once per set and retain its rank in every method."""
    rows = []
    for label, snapshot in sets.items():
        for ref in snapshot["references"]:
            q = ref["artist_id"]
            for match in ref["matches"]:
                a = match["artist_id"]
                positions = {
                    method: items[q].index(a) + 1 if a in items[q] else None
                    for method, items in rankings.items()
                }
                tags, cosine = positions[TAGS], positions[AUDIENCE]
                source = (
                    "Both"
                    if tags and cosine
                    else "Tags only"
                    if tags
                    else "Cosine only"
                    if cosine
                    else "Neither"
                )
                rows.append(
                    {
                        "Reference set": label,
                        "Artist": names[q],
                        "Match": names[a],
                        "Source": source,
                        **positions,
                    }
                )
    return pl.DataFrame(rows)


def contrasts(scores, metric="NDCG@10"):
    """Paired NDCG differences, including the range of means omitting one artist."""
    rows = []
    for (label,), group in scores.group_by("Reference set", maintain_order=True):
        wide = group.pivot(on="Approach", index="Artist", values=metric)
        for method in METHODS[2:]:
            for baseline in METHODS[: METHODS.index(method)]:
                delta = (wide[method] - wide[baseline]).to_numpy()
                if len(delta) < 2 or not np.isfinite(delta).all():
                    raise ValueError("Expected complete paired artist scores")
                omitted = (delta.sum() - delta) / (len(delta) - 1)
                rows.append(
                    {
                        "Reference set": label,
                        "Method": method,
                        "Against": baseline,
                        "Gain": delta.mean(),
                        "Wins": int((delta > 0).sum()),
                        "Ties": int((delta == 0).sum()),
                        "Losses": int((delta < 0).sum()),
                        "Min without one": omitted.min(),
                        "Max without one": omitted.max(),
                    }
                )
    return pl.DataFrame(rows)


def verify_1000(sets, queries, shared, pairs, embeddings, tags):
    """Check both interpretations of duplicate handling against notebook 24."""
    baseline = comparison.rank(queries, shared, pairs, embeddings, tags)
    export = comparison.OUTPUT / "private" / "rankings.json"
    if export.exists():
        saved = json.loads(export.read_bytes())["shared"]
        if any(saved[m][q] != baseline[m][q] for m in baseline for q in queries):
            raise ValueError("Notebook 24 rankings differ")
    fresh, deduped = {}, {}
    for q in queries:
        b, t = baseline[AUDIENCE][q], baseline[TAGS][q]
        fresh[q] = fusion.interleave(b, t)
        deduped[q] = list(
            dict.fromkeys(a for pair in zip(b, t, strict=True) for a in pair)
        )[:K]
    check = comparison.score(
        sets, {"Fresh picks": fresh, "Deduplicate after": deduped}, SHARED
    )
    return (
        check.group_by("Reference set", "Approach")
        .agg(pl.col(comparison.METRICS).mean())
        .sort("Reference set", "Approach")
    )


def run(output=OUTPUT):
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    sets, catalogue, tags, embeddings, shared, audiences = (
        population_report.reference_inputs()
    )
    names = dict(catalogue.iter_rows())
    queries = [r["artist_id"] for r in next(iter(sets.values()))["references"]]
    if len(queries) != 15 or len(audiences[2500]["artist_id"].unique()) != 499:
        raise ValueError("Unexpected coverage")
    verification = verify_1000(sets, queries, shared, audiences[1000], embeddings, tags)
    frames, details, lists = [], [], {}
    for label, pool in [(SHARED, shared), (FROZEN, set(names))]:
        lists[label], raw = rank(queries, pool, audiences[2500], embeddings, tags)
        frames.append(comparison.score(sets, lists[label], label, include_ndcg5=True))
        details.append(raw.with_columns(pl.lit(label).alias("Catalogue")))
    scores = pl.concat(frames)
    previous = population.OUTPUT / "analysis" / "reference.parquet"
    if previous.exists():
        keys = ["Catalogue", "Reference set", "Artist", "Approach"]
        baseline = (
            pl.read_parquet(previous)
            .filter(pl.col("population") == 2500)
            .drop("population")
        )
        assert_frame_equal(
            scores.filter(pl.col("Approach").is_in([TAGS, AUDIENCE]))
            .select(baseline.columns)
            .sort(keys),
            baseline.sort(keys),
        )
    overall = scores.group_by(
        "Catalogue", "Reference set", "Approach", maintain_order=True
    ).agg(pl.col(METRICS).mean())
    primary = scores.filter(pl.col("Catalogue") == SHARED)
    tables = {
        "scores": scores,
        "overall": overall,
        "raw": pl.concat(details),
        "retention": retention(sets, lists[SHARED], names),
        "contrasts": contrasts(primary),
        "contrasts5": contrasts(primary, "NDCG@5"),
        "verification": verification,
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, frame in tables.items():
        frame.write_parquet(output / f"{name}.parquet")
    (output / "rankings.json").write_text(json.dumps(lists, indent=2), encoding="utf-8")
    (output / "names.json").write_text(
        json.dumps(names, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    sources = [
        Path(__file__),
        Path(comparison.__file__),
        Path(fusion.__file__),
        Path(population_report.__file__),
        Path(population.__file__),
        *(
            Path(__file__).parent / filename
            for filename in (
                "evaluation.py",
                "embeddings.py",
                "behavioral/binary.py",
                "behavioral/dataset.py",
                "comparison_report.py",
            )
        ),
    ]
    meta = {
        "inputs": {p.as_posix(): h for p, h in comparison.PINS.items()},
        "ranking_snapshot_2500": population.PINS[2500],
        "code": {p.name: digest(p) for p in sources},
        "python": sys.version,
        "numpy": np.__version__,
        "polars": pl.__version__,
        "listeners": 2499,
        "shared": sorted(shared),
        "queries": queries,
        "rrf_k": RRF_K,
        "rrf_order": [TAGS, AUDIENCE],
        "top_k": K,
        "normalization": "per query, population standard deviation",
        "weighted_ties": "artist_id ascending",
        "tag_embeddings": digest(comparison.DATA.artist_tag_embeddings),
        "tag_source": digest(comparison.DATA.curated_artist_tags),
        "listener_references": digest(comparison.DATA.artist_similarity_references),
        "weights": [0.5, 0.5],
        "missing_score": "neutral after normalization",
        "interleave": "skip duplicates within each turn",
    }
    (output / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
