"""Offline listening granularity experiment on the detailed pilot."""

import argparse
import sys
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl

from sonora.data.paths import DEFAULT_MULTI_USER_PATHS, DataPaths
from sonora.similarity.behavioral.baselines import fit_popularity
from sonora.similarity.behavioral.binary import fit_binary
from sonora.similarity.behavioral.dataset import digest, load_interactions
from sonora.similarity.behavioral.evaluate import compare_popularity_matched, evaluate
from sonora.similarity.behavioral.splits import prepare_evaluation
from sonora.similarity.behavioral.weighted import fit_weighted

BENCHMARK = Path("artifacts/lastfm-benchmark-artists-live/validated/measured.parquet")
OUTPUT = Path(".cache/artist-granularity")
SEEDS = range(5)


def loss_counts(pairs: pl.DataFrame, measured: pl.DataFrame) -> dict[str, int]:
    """Use only the per-user discrepancy counts, never exported artist identities."""
    singles = dict(
        pairs.filter(pl.col("listens") == 1).group_by("user_id").len().iter_rows()
    )
    losses = {}
    for user, total, found in measured.select(
        "user_id", "1_artists", "1_found"
    ).iter_rows():
        if user in losses or singles.get(user) != total or not 0 <= found <= total:
            raise ValueError("Benchmark does not match pilot single plays")
        losses[user] = total - found
    return losses


def remove_singles(
    training: pl.DataFrame, *, losses: dict[str, int], concentrated: bool, seed: int
) -> pl.DataFrame:
    """Assign a stable random priority to each single play across overlapping folds."""
    keys = ["user_id", "artist_id"]
    singles = training.filter(pl.col("listens") == 1).sort(keys)
    count = pl.col("user_id").replace_strict(losses, default=0, return_dtype=pl.Int64)
    priority = pl.struct(keys).hash(seed=seed)
    if concentrated:
        removed = singles.filter(priority.rank("ordinal").over("user_id") <= count)
    else:
        budget = sum(losses.get(user, 0) for user in training["user_id"].unique())
        removed = singles.sort(priority).head(budget)
    return training.join(removed.select(keys), on=keys, how="anti")


def scenarios(data, losses):
    methods = {
        "counts": partial(fit_weighted, column="listens"),
        "binary": partial(fit_binary, measure="cosine"),
        "popularity": fit_popularity,
        "days": partial(fit_weighted, column="active_days"),
    }
    for method, fit in methods.items():
        yield method, data, fit
    repeated = replace(data, restrict=lambda rows: rows.filter(pl.col("listens") > 1))
    for method in ("counts", "binary", "popularity"):
        yield f"{method}_repeat", repeated, methods[method]
    for seed in SEEDS:
        for name in ("concentrated", "dispersed"):
            restrict = partial(
                remove_singles,
                losses=losses,
                concentrated=name == "concentrated",
                seed=seed,
            )
            yield f"{name}_{seed}", replace(data, restrict=restrict), methods["counts"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("cases", nargs="*", help="Run selected cases only, default all")
    args = parser.parse_args()
    snapshot = DEFAULT_MULTI_USER_PATHS.data_dir / "pilot_snapshot"
    if args.output.resolve().is_relative_to(snapshot.resolve()):
        parser.error("Choose an output outside the snapshot")
    pairs, metadata = load_interactions(DataPaths(snapshot))
    data = prepare_evaluation(pairs)
    losses = loss_counts(pairs, pl.read_parquet(BENCHMARK))
    metadata.update(
        seed=data.seed,
        losses=losses,
        benchmark_sha256=digest(BENCHMARK),
        python=sys.version,
        numpy=np.__version__,
        polars=pl.__version__,
        command=sys.orig_argv,
        code_sha256={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
    )
    cases = {name: (sample, fit) for name, sample, fit in scenarios(data, losses)}
    for name in args.cases or cases:
        if name not in cases or (args.output / name).exists():
            parser.error(f"Unknown or existing case: {name}")
    for name in args.cases or cases:
        sample, fit = cases[name]
        start = time.perf_counter()
        print(f"Evaluating {name}", flush=True)
        result = evaluate(sample, fit)
        matched = (
            None
            if fit is fit_popularity
            else compare_popularity_matched(sample, result)
        )
        seconds = time.perf_counter() - start
        result.export(args.output / name, dict(metadata, case=name, seconds=seconds))
        if matched is not None:
            matched.write_parquet(args.output / name / "matched.parquet")
        print(f"{name} finished in {seconds:.1f}s", flush=True)
        del result


if __name__ == "__main__":
    main()
