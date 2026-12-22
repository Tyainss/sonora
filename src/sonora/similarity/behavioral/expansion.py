"""Compare training populations on the original detailed holdouts."""

import argparse
import json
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

ROOT = DEFAULT_MULTI_USER_PATHS.data_dir
PILOT = DataPaths(ROOT / "pilot_snapshot")
RANKINGS = DataPaths(ROOT / "artist_rankings_snapshot")
OUTPUT = Path(".cache/artist-expansion")
METHODS = {
    "binary": partial(fit_binary, measure="cosine"),
    "counts": partial(fit_weighted, column="listens"),
    "jaccard": partial(fit_binary, measure="jaccard"),
    "lift": partial(fit_binary, measure="lift"),
    "popularity": fit_popularity,
}


def expanded(data, extra, *, fixed=False):
    if set(data.assignments["user_id"]) & set(extra["user_id"]):
        raise ValueError("Ranking listener in pilot")
    if (
        any(extra.null_count().row(0))
        or extra.n_unique(["user_id", "artist_id"]) != extra.height
        or not extra.schema["listens"].is_integer()
        or extra.is_empty()
        or extra["listens"].min() < 1
    ):
        raise ValueError("Invalid ranking interactions")

    def append(training):
        # Restrict before ranking. All methods use per-artist statistics.
        additions = extra.join(training, on="artist_id", how="semi") if fixed else extra
        return pl.concat(
            [training.select("user_id", "artist_id", "listens"), additions],
            how="vertical_relaxed",
        )

    return replace(data, restrict=append)


def inputs():
    pairs, meta = load_interactions(PILOT)
    data = prepare_evaluation(pairs)
    path = RANKINGS.data_dir / "manifest.json"
    manifest = json.loads(path.read_bytes())
    if (
        manifest["schema_version"] != 1
        or manifest["identity_source"] != meta["manifest_sha256"]
        or digest(RANKINGS.curated_user_artists)
        != manifest["tables"]["curated_user_artists"]["sha256"]
    ):
        raise ValueError("Incompatible ranking snapshot")
    extra = pl.read_parquet(RANKINGS.curated_user_artists)
    totals = dict(extra.group_by("user_id").agg(pl.col("listens").sum()).iter_rows())
    if (
        extra.height != manifest["record_count"]
        or len(totals) != len(manifest["sources"])
        or totals != {s["user_id"]: s["plays"] for s in manifest["sources"]}
    ):
        raise ValueError("Ranking profiles differ from manifest")
    meta.update(
        ranking_generation=manifest["generation_id"],
        ranking_manifest=digest(path),
        seed=data.seed,
        python=sys.version,
        numpy=np.__version__,
        polars=pl.__version__,
        command=sys.orig_argv,
        code_sha256={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
    )
    return {
        "pilot": data,
        "fixed": expanded(data, extra, fixed=True),
        "expanded": expanded(data, extra),
    }, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    if any(
        args.output.resolve().is_relative_to(p.data_dir.resolve())
        for p in (PILOT, RANKINGS)
    ):
        parser.error("Choose an output outside the snapshots")
    samples, meta = inputs()
    cases = {
        f"{s}_{m}": (data, fit)
        for s, data in samples.items()
        for m, fit in METHODS.items()
    }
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
        path = args.output / name
        result.export(path, dict(meta, case=name, seconds=seconds))
        if matched is not None:
            matched.write_parquet(path / "matched.parquet")
        print(f"{name} finished in {seconds:.1f}s", flush=True)
        del result


if __name__ == "__main__":
    main()
