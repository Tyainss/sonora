"""Compare nested Last.fm populations on the original pilot holdouts."""

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from sonora.data.paths import DataPaths
from sonora.similarity.behavioral import expansion
from sonora.similarity.behavioral.dataset import digest, load_interactions
from sonora.similarity.behavioral.evaluate import (
    _evaluate,
    compare_popularity_matched,
    evaluate,
)
from sonora.similarity.behavioral.metrics import CUTOFFS
from sonora.similarity.behavioral.splits import prepare_evaluation

OUTPUT = Path(".cache/artist-population")
SIZES = (70, 500, 1000, 1750, 2500)
MAIN = (70, 500, 1000, 2500)
PINS = {
    70: "36e44ada44754f75591c3d9203b4aff464a83f15064da225915a61b395319825",
    500: "ce6dda35387e0221ca0f8abe05d578afb1d7b5eb8813e393ba5bf7aa02ab1487",
    1000: "9753a298e4a4bda9cd897564ad8d4cd7391a0d3b0c480dd4fab92362c259507e",
    1750: "ab050da18d724ce751222baaa753238973cd74c9d5e76179633e1f2535763ad6",
    2500: "ef3b6d4b137ddd7cfdae9b2b210eae334822bafccd7801bae4f6f3b63132d201",
}


def snapshot(size):
    return (
        expansion.RANKINGS
        if size == 500
        else DataPaths(expansion.ROOT / f"artist_rankings_snapshot_{size}")
    )


def check_nested(previous, current):
    ids = previous["user_id"].unique()
    if not current.filter(pl.col("user_id").is_in(ids.implode())).equals(previous):
        raise ValueError("Earlier ranking profiles changed")


def load_population(size):
    paths = snapshot(size)
    path = paths.data_dir / "manifest.json"
    if digest(path) != PINS[size]:
        raise ValueError(f"Unexpected snapshot for {size}")
    manifest = json.loads(path.read_bytes())
    if manifest["identity_source"] != PINS[70] or manifest["schema_version"] != 1:
        raise ValueError("Incompatible pilot")
    for table in ("curated_user_artists", "curated_artists"):
        if digest(getattr(paths, table)) != manifest["tables"][table]["sha256"]:
            raise ValueError(f"Invalid {table}")
    pairs = pl.read_parquet(paths.curated_user_artists)
    users = {u["user_id"]: u["plays"] for u in manifest["sources"]}
    if (
        len(users) != len(manifest["sources"])
        or len(users) != size - 70
        or pairs.height != manifest["record_count"]
        or dict(pairs.group_by("user_id").agg(pl.col("listens").sum()).iter_rows())
        != users
    ):
        raise ValueError("Invalid ranking profiles")
    return pairs


def fixed_catalogue(pilot, previous, current):
    """Add listeners while retaining the preceding fold's artist universe."""

    def restrict(training):
        old = previous.restrict(training) if previous.restrict else training
        return current.restrict(training).join(
            old.select("artist_id").unique(), on="artist_id", how="semi"
        )

    return replace(pilot, restrict=restrict)


def populations():
    pairs, meta = load_interactions(expansion.PILOT)
    pilot = prepare_evaluation(pairs)
    if meta["manifest_sha256"] != PINS[70] or pilot.queries.height != 38175:
        raise ValueError("Unexpected pilot")
    samples = {70: pilot}
    fixed = {}
    previous = None
    for size in SIZES[1:]:
        extra = load_population(size)
        if previous is not None:
            check_nested(previous, extra)
        samples[size] = expansion.expanded(pilot, extra)
        if size in MAIN:
            fixed[size] = fixed_catalogue(
                pilot, samples[MAIN[MAIN.index(size) - 1]], samples[size]
            )
        previous = extra
    return samples, fixed


def case_name(size, method, fixed):
    if fixed and size == 2500:
        return f"{size}_fixed_1000_{method}"
    if fixed:
        return f"{size}_fixed_{method}"
    return f"{size}_{method}"


def restrict_ranker(full):
    """Reuse complete lists that survive restriction. Refit only affected queries."""

    def fit(training):
        allowed = set(training["artist_id"])

        def rank(queries, k):
            result = {}
            missing = []
            for q in queries:
                items = full[q][:k]
                if len(items) == k and allowed.issuperset(items):
                    result[q] = items
                else:
                    missing.append(q)
            if missing:
                result.update(expansion.METHODS["binary"](training)(missing, k))
            return result

        return rank

    return fit


def run_case(data, size, method, *, fixed=False):
    label = case_name(size, method, fixed)
    path = OUTPUT / label
    if path.exists():
        raise FileExistsError(path)
    print("Starting", label, flush=True)
    start = time.perf_counter()
    fit = expansion.METHODS[method]
    if fixed:
        # A given artist has different neighbours in each fold.
        lists = pl.read_parquet(OUTPUT / f"{size}_binary" / "rankings.parquet")
        by_fold = {
            fold: dict(frame.select("query", "ranking").iter_rows())
            for (fold,), frame in lists.partition_by("fold", as_dict=True).items()
        }

        def generate(fold, training, queries):
            return restrict_ranker(by_fold[fold])(training)(queries, max(CUTOFFS))

        result = _evaluate(data, generate, stability=False)
    else:
        result = evaluate(data, fit, stability=False)
    matched = (
        compare_popularity_matched(data, result)
        if method == "binary" and not fixed
        else None
    )
    meta = {
        "case": label,
        "seed": data.seed,
        "pins": PINS,
        "python": sys.version,
        "numpy": np.__version__,
        "polars": pl.__version__,
        "code_sha256": {
            p.name: digest(p)
            for p in Path(__file__).parent.glob("*.py")
            if p.name != "population_report.py"
        },
        "catalogue": MAIN[MAIN.index(size) - 1] if fixed else size,
        "seconds": time.perf_counter() - start,
    }
    result.export(path, meta)
    if matched is not None:
        matched.write_parquet(path / "matched.parquet")
    print("Finished", label, round(meta["seconds"]), flush=True)


def main():
    samples, fixed = populations()
    for size in SIZES:
        cases = [(samples[size], "binary", False)]
        if size in MAIN:
            cases.append((samples[size], "popularity", False))
        if size in fixed:
            cases.append((fixed[size], "binary", True))
        for data, method, restricted in cases:
            prefix = "fixed" if restricted else "pilot" if size == 70 else "expanded"
            if size <= 500 and (expansion.OUTPUT / f"{prefix}_{method}").exists():
                continue
            label = case_name(size, method, restricted)
            if not (OUTPUT / label).exists():
                run_case(data, size, method, fixed=restricted)


if __name__ == "__main__":
    main()
