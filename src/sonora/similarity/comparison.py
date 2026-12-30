"""Run the frozen catalogue comparison locally, independently of the notebook."""

import argparse
import hashlib
import json
import secrets
import sys
from pathlib import Path

import numpy as np
import polars as pl

from sonora.data.paths import DEFAULT_DATA_PATHS as DATA
from sonora.data.paths import DEFAULT_MULTI_USER_PATHS, DataPaths
from sonora.similarity import blind
from sonora.similarity.behavioral.binary import fit_binary
from sonora.similarity.behavioral.dataset import digest, load_interactions
from sonora.similarity.embeddings import find_similar_tag_artists
from sonora.similarity.evaluation import (
    load_artist_similarity_reference_sets,
    score_artist_similarity,
)

OUTPUT = Path(".cache/artist-comparison-1000")
PILOT = DataPaths(DEFAULT_MULTI_USER_PATHS.data_dir / "pilot_snapshot")
RANKINGS = DataPaths(
    DEFAULT_MULTI_USER_PATHS.data_dir / "artist_rankings_snapshot_1000"
)
# The pinned manifests include checksums for their data files.
PINS = {
    PILOT.data_dir
    / "manifest.json": "36e44ada44754f75591c3d9203b4aff464a83f15064da225915a61b395319825",
    RANKINGS.data_dir
    / "manifest.json": "9753a298e4a4bda9cd897564ad8d4cd7391a0d3b0c480dd4fab92362c259507e",
    DATA.artist_similarity_evaluation: "e16ffe8eb0270274340e9870cbfa7d221d729920710ab2ee98f2e1eb8190bfa4",
    DATA.artist_tag_embeddings_metadata: "e6efc34e54ee5f380bf000c1df7f910338d2e86c421f7b763984a974e9e6ae0f",
    DATA.artist_similarity_llm_references: "c5a48ed25e8f9395cf3f62b191e95aea9b0c8420ab60ad05b9a46a1176bb06c5",
    DATA.artist_similarity_reference_metadata: "02917e758f419c0a44fbf1053e8f96b3dc9e0d7ed49c7b738ffecc795ceba583",
}
METRICS = ["Recall@5", "Recall@10", "NDCG@10"]


def _check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Different input from pinned comparison: {path}")


def _account(username):
    # Same directory convention as Last.fm acquisition. User IDs are local UUIDs.
    return hashlib.sha256(username.strip().casefold().encode()).hexdigest()


def listener_ids(pilot, rankings, owner):
    accounts = {}
    for row in pilot + rankings:
        key = row["directory"] if "directory" in row else _account(row["username"])
        if key in accounts:
            raise ValueError("Repeated Last.fm account")
        accounts[key] = row["user_id"]
    if len(set(accounts.values())) != len(accounts):
        raise ValueError("Repeated listener ID")
    accounts.pop(_account(owner), None)
    return set(accounts.values())


def check_identity(catalogue, artists):
    matched = catalogue.join(
        artists.select("artist_id", "canonical_name"),
        on="artist_id",
        how="left",
        validate="1:1",
    )
    if not matched["canonical_name"].equals(matched["canonical_name_right"]):
        raise ValueError("Frozen artist IDs or canonical names differ")


def inputs():
    for path, expected in PINS.items():
        _check(path, expected)
    sets = load_artist_similarity_reference_sets()
    snapshot = next(iter(sets.values()))
    _check(DATA.curated_artists, snapshot["source_sha256"]["artists"])
    metadata = json.loads(DATA.artist_tag_embeddings_metadata.read_bytes())
    _check(DATA.artist_tag_embeddings, metadata["embeddings_sha256"])
    _check(DATA.curated_artist_tags, metadata["source_sha256"])
    embeddings = pl.read_parquet(DATA.artist_tag_embeddings)
    tags = pl.read_parquet(DATA.curated_artist_tags)
    pool = snapshot["candidate_artist_ids"]
    catalogue = pl.read_parquet(DATA.curated_artists).filter(
        pl.col("artist_id").is_in(pool)
    )
    check_identity(catalogue, tags)

    pilot = json.loads((PILOT.data_dir / "manifest.json").read_bytes())
    rankings = json.loads((RANKINGS.data_dir / "manifest.json").read_bytes())
    detailed, meta = load_interactions(PILOT)
    if rankings["identity_source"] != meta["manifest_sha256"]:
        raise ValueError("Ranking snapshot uses a different pilot")
    for table in ("curated_artists", "curated_user_artists"):
        _check(getattr(RANKINGS, table), rankings["tables"][table]["sha256"])
    for paths in (PILOT, RANKINGS):
        check_identity(catalogue, pl.read_parquet(paths.curated_artists))

    users = listener_ids(pilot["sources"], rankings["sources"], snapshot["user_id"])
    # Restrict before fitting. Binary cosine only uses the two artists' audiences.
    pairs = pl.concat(
        [
            frame.select("user_id", "artist_id").filter(
                pl.col("user_id").is_in(users), pl.col("artist_id").is_in(pool)
            )
            for frame in (detailed, pl.read_parquet(RANKINGS.curated_user_artists))
        ]
    )
    if len(users) != 999 or pairs.n_unique() != pairs.height:
        raise ValueError("Unexpected listener population or repeated interaction")
    meta.update(ranking_generation=rankings["generation_id"], listeners=len(users))
    return sets, catalogue, tags, embeddings, pairs, meta


def rank(queries, candidates, pairs, embeddings, tags):
    training = pairs.filter(pl.col("artist_id").is_in(candidates))
    behavioral = fit_binary(training, measure="cosine")(queries, 10)
    semantic = {
        q: find_similar_tag_artists(
            embeddings, tags, q, candidate_ids=candidates, top_k=10
        )["artist_id"].to_list()
        for q in queries
    }
    rankings = {"BGE-M3 tags": semantic, "Binary cosine": behavioral}
    for method in rankings.values():
        for q in queries:
            items = set(method[q])
            if len(items) != 10 or q in items or not items <= candidates:
                raise ValueError("Invalid or incomplete comparison ranking")
    return rankings


def score(sets, rankings, pool, *, include_ndcg5=False):
    frames = []
    for label, snapshot in sets.items():
        # Keep all five judgments, even when a target is outside the shared pool.
        scores = score_artist_similarity(
            snapshot, rankings, include_ndcg5=include_ndcg5
        )
        if not scores["Available"].all():
            raise ValueError("Missing reference ranking")
        frames.append(
            scores.with_columns(
                pl.lit(label).alias("Reference set"),
                pl.lit(pool).alias("Catalogue"),
                (pl.col("Top 5") / 5).alias("Recall@5"),
                (pl.col("Top 10") / 5).alias("Recall@10"),
            )
        )
    return pl.concat(frames)


def run(output, *, assignment_seed=None):
    if output.exists():
        raise FileExistsError(f"Choose a new comparison directory: {output}")
    sets, catalogue, tags, embeddings, pairs, meta = inputs()
    names = dict(catalogue.select("artist_id", "canonical_name").iter_rows())
    snapshot = next(iter(sets.values()))
    references = [row["artist_id"] for row in snapshot["references"]]
    counts = dict(
        pairs.group_by("artist_id").agg(pl.col("user_id").n_unique()).iter_rows()
    )
    shared = set(names) & set(counts) & set(embeddings["artist_id"])
    if len(shared) != 493 or not set(references) <= shared:
        raise ValueError("Unexpected shared coverage")
    selected = blind.sample(shared - set(references), counts, tags)
    queries = references + [row["artist_id"] for row in selected]
    primary = rank(queries, shared, pairs, embeddings, tags)
    secondary = rank(references, set(names), pairs, embeddings, tags)
    results = pl.concat(
        [score(sets, primary, "Shared 493"), score(sets, secondary, "Frozen 500")]
    )
    overall = (
        results.group_by("Catalogue", "Reference set", "Approach")
        .agg(pl.col(METRICS).mean())
        .sort("Catalogue", "Reference set", "Approach")
    )

    output.mkdir(parents=True)
    private = output / "private"
    private.mkdir()
    results.write_parquet(private / "by_artist.parquet")
    overall.write_parquet(private / "overall.parquet")
    blind.write_json(
        private / "rankings.json", {"shared": primary, "frozen": secondary}
    )
    # Retain exact observed labels for later investigation. Never reconcile them here.
    issues = (
        tags.filter(pl.col("artist_id").is_in(set(names) - shared))
        .select(
            "artist_id", "canonical_name", "queried_name", "reported_name", "status"
        )
        .sort("canonical_name")
    )
    issues.with_columns(
        listeners=pl.Series([counts.get(i, 0) for i in issues["artist_id"]])
    ).write_csv(output / "metadata_review.csv")
    seed = assignment_seed if assignment_seed is not None else secrets.token_hex(16)
    study = blind.export(output, selected, primary, names, seed)
    meta.update(
        inputs={p.as_posix(): h for p, h in PINS.items()},
        code={
            p.name: digest(p)
            for p in (
                Path(__file__),
                Path(blind.__file__),
                blind.TEMPLATE,
                *(
                    Path(__file__).parent / name
                    for name in (
                        "embeddings.py",
                        "evaluation.py",
                        "tags.py",
                        "behavioral/binary.py",
                        "behavioral/dataset.py",
                    )
                ),
            )
        },
        python=sys.version,
        polars=pl.__version__,
        numpy=np.__version__,
        sample_seed=blind.SAMPLE_SEED,
        assignment_seed=seed,
        study=study,
        frozen=len(names),
        shared=len(shared),
        embedded=len(set(names) & set(embeddings["artist_id"])),
        heard=len(counts),
        references=len(references),
        blind_queries=len(selected),
    )
    blind.write_json(private / "manifest.json", meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--replay", type=Path, help="Reuse a private manifest's assignment seed"
    )
    args = parser.parse_args()
    seed = (
        json.loads(args.replay.read_bytes())["assignment_seed"] if args.replay else None
    )
    run(args.output, assignment_seed=seed)


if __name__ == "__main__":
    main()
