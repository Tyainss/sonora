"""Build the blind hybrid study from the pinned 2,500-listener population."""

import argparse
import json
import secrets
from pathlib import Path

import polars as pl

from sonora.similarity import blind, comparison, comparison_report, hybrid
from sonora.similarity.behavioral import population, population_report
from sonora.similarity.behavioral.dataset import digest

OUTPUT = Path(".cache/artist-hybrid-blind")
REPLAY = Path("data/evaluation/artist_comparison_1000/replay.json")
METHODS = (hybrid.RRF, hybrid.WEIGHTED)


def listener_counts(pairs):
    return dict(
        pairs.group_by("artist_id").agg(pl.col("user_id").n_unique()).iter_rows()
    )


def select_queries(shared, references, previous, counts, tags):
    if (
        len(references) != 15
        or len(previous) != 20
        or references & previous
        or not (references | previous) <= shared
    ):
        raise ValueError("Invalid previous reference sets")
    eligible = shared - references - previous
    return blind.sample(eligible, counts, tags)


def prior_artists(shared, references, pairs, tags, embeddings, names):
    """Regenerate notebook 24's sample even when its private cache is absent."""
    replay = json.loads(REPLAY.read_bytes())
    if replay["sample_seed"] != blind.SAMPLE_SEED:
        raise ValueError("Unexpected notebook 24 sampling seed")
    selected = blind.sample(shared - references, listener_counts(pairs), tags)
    queries = [row["artist_id"] for row in selected]
    rankings = comparison.rank(queries, shared, pairs, embeddings, tags)
    cases, _ = blind.anonymize(selected, rankings, names, replay["assignment_seed"])
    if blind.study_id(cases) != replay["study"]:
        raise ValueError("Notebook 24 replay differs from archived study")
    return set(queries)


def run(output=OUTPUT, *, assignment_seed=None):
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    sets, catalogue, tags, embeddings, shared, audiences = (
        population_report.reference_inputs()
    )
    names = dict(catalogue.iter_rows())
    references = {r["artist_id"] for r in next(iter(sets.values()))["references"]}
    previous = prior_artists(
        shared, references, audiences[1000], tags, embeddings, names
    )
    selected = select_queries(
        shared, references, previous, listener_counts(audiences[2500]), tags
    )
    queries = [row["artist_id"] for row in selected]
    rankings, _ = hybrid.rank(queries, shared, audiences[2500], embeddings, tags)
    lists = {method: rankings[method] for method in METHODS}
    seed = assignment_seed if assignment_seed is not None else secrets.token_hex(16)
    private = output / "private"
    private.mkdir(parents=True)
    study = blind.export(output, selected, lists, names, seed)
    blind.write_json(private / "rankings.json", lists)
    blind.write_json(
        private / "manifest.json",
        {
            "study": study,
            "blind_queries": len(selected),
            "sample_seed": blind.SAMPLE_SEED,
            "assignment_seed": seed,
            "listeners": 2499,
            "inputs": {path.as_posix(): h for path, h in comparison.PINS.items()},
            "ranking_snapshot_2500": population.PINS[2500],
            "previous_replay": digest(REPLAY),
            "excluded": sorted(references | previous),
            "shared": sorted(shared),
            "methods": list(METHODS),
            "rrf_k": hybrid.RRF_K,
            "weights": [0.5, 0.5],
            "code": {
                p.name: digest(p)
                for p in (
                    Path(__file__),
                    Path(blind.__file__),
                    blind.TEMPLATE,
                    Path(hybrid.__file__),
                    Path(hybrid.fusion.__file__),
                    Path(comparison.__file__),
                    Path(population_report.__file__),
                )
            },
        },
    )


def results(output, names):
    """Only decode the study once both evaluators have submitted valid answers."""
    if not blind.evaluations_complete(output):
        raise ValueError("Both evaluations are required")
    private = output / "private"
    rankings = json.loads((private / "rankings.json").read_bytes())
    if tuple(rankings) != METHODS:
        raise ValueError("Unexpected hybrid methods")
    votes = comparison_report.completed_votes(output, rankings, names)
    rows = []
    for query, items in rankings[hybrid.RRF].items():
        left = items[:5]
        right = rankings[hybrid.WEIGHTED][query][:5]
        rows.append(
            {
                "Artist": names[query],
                "Same first": left[0] == right[0],
                "Identical": left == right,
                "Same positions": sum(a == b for a, b in zip(left, right, strict=True)),
            }
        )
    return votes.join(pl.DataFrame(rows), on="Artist", validate="m:1"), rankings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--replay", type=Path, help="Reuse a private study manifest")
    args = parser.parse_args()
    seed = (
        json.loads(args.replay.read_bytes())["assignment_seed"] if args.replay else None
    )
    run(args.output, assignment_seed=seed)
