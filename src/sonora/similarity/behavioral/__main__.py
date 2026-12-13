"""Run the popularity reference on a pinned dataset."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from sonora.data.paths import DEFAULT_MULTI_USER_PATHS, DataPaths
from sonora.similarity.behavioral.baselines import fit_popularity
from sonora.similarity.behavioral.dataset import digest, load_interactions
from sonora.similarity.behavioral.evaluate import evaluate
from sonora.similarity.behavioral.metrics import CUTOFFS
from sonora.similarity.behavioral.splits import prepare_evaluation
from sonora.similarity.behavioral.stability import PERSISTENCE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=DEFAULT_MULTI_USER_PATHS.data_dir / "pilot_snapshot",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.resolve().is_relative_to(args.snapshot.resolve()):
        parser.error("Choose an output outside the snapshot")
    start = time.perf_counter()
    pairs, metadata = load_interactions(DataPaths(args.snapshot))
    data = prepare_evaluation(pairs)
    result = evaluate(data, fit_popularity)
    seconds = time.perf_counter() - start
    print(
        f"{pairs['listens'].sum():,} listens, {pairs.height:,} interactions, {data.queries.height:,} queries in {seconds:.2f}s"
    )
    print(
        result.summary.filter(pl.col("group") == "all").select(
            "view",
            "k",
            "ndcg_log_listens_users",
            "ndcg_log_listens_queries",
            "ndcg_log_listens",
            "recall",
        )
    )
    print(result.stability.filter(pl.col("group") == "all"))
    if args.output:
        metadata.update(
            method="distinct_listeners",
            seed=data.seed,
            folds=5,
            query_min=10,
            query_fraction=0.2,
            recall_min=2,
            cutoffs=CUTOFFS,
            persistence=PERSISTENCE,
            python=sys.version,
            polars=pl.__version__,
            numpy=np.__version__,
            seconds=seconds,
            command=sys.orig_argv,
            code_sha256={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        )
        result.export(args.output, metadata)


if __name__ == "__main__":
    main()
