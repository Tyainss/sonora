"""Summarize population changes and repeat the quantitative reference comparison."""

import json
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal

from sonora.similarity import comparison
from sonora.similarity.behavioral import expansion, population
from sonora.similarity.behavioral.dataset import digest
from sonora.similarity.behavioral.diagnostics import recommendation_support
from sonora.similarity.behavioral.evaluate import (
    compare_popularity_matched,
    evaluate_rankings,
)
from sonora.similarity.behavioral.expansion_report import contributions
from sonora.similarity.behavioral.granularity_report import fixed_groups, quality
from sonora.similarity.behavioral.metrics import summarize

OUTPUT = population.OUTPUT
METRIC = "ndcg_log_listens"
MAIN = population.MAIN
KEYS = ["fold", "user_id", "query"]


def saved_case(data, size, method, *, fixed=False):
    """Check provenance and rescore notebook 23's saved rankings on the original histories."""
    path = OUTPUT / population.case_name(size, method, fixed)
    legacy = size <= 500 and not path.exists()
    if legacy:
        prefix = "fixed" if fixed else "pilot" if size == 70 else "expanded"
        path = expansion.OUTPUT / f"{prefix}_{method}"
    meta = json.loads((path / "run.json").read_bytes())
    if (
        meta["case"] != path.name
        or meta["seed"] != data.seed
        or meta["python"] != sys.version
        or meta["polars"] != pl.__version__
        or meta["numpy"] != np.__version__
        or not data.assignments.equals(pl.read_parquet(path / "assignments.parquet"))
    ):
        raise ValueError(f"Incompatible run {path}")
    if legacy:
        if (
            meta["manifest_sha256"] != population.PINS[70]
            or meta["ranking_manifest"] != population.PINS[500]
        ):
            raise ValueError("Wrong notebook 23 snapshots")
    elif meta["pins"] != {str(k): v for k, v in population.PINS.items()}:
        raise ValueError("Different population pins")
    if not legacy and meta.get(
        "catalogue", 500 if fixed and size == 1000 else size
    ) != (MAIN[MAIN.index(size) - 1] if fixed else size):
        raise ValueError(f"Wrong catalogue for {path.name}")
    for filename, sha in meta["code_sha256"].items():
        if filename == "population_report.py":
            continue
        if filename == "population.py" and "catalogue" not in meta:
            # Early runs used the original runner. Validate the actual fold catalogues below.
            continue
        # Notebook 23 used the original evaluator with mandatory fold stability.
        if legacy and filename == "evaluate.py":
            if (
                sha
                != "7f337cff43dd15cb27cefcd7abe345c0e476a652c6dd6cb2b1e36774280e783d"
            ):
                raise ValueError("Unknown notebook 23 evaluator")
        elif digest(Path(__file__).parent / filename) != sha:
            raise ValueError(f"Code changed for {path.name}: {filename}")
    if legacy:
        rankings = {i: {} for i in range(5)}
        for fold, query, items in pl.read_parquet(
            path / "rankings.parquet"
        ).iter_rows():
            rankings[fold][query] = items
        result = evaluate_rankings(data, rankings)
        assert_frame_equal(
            result.query_metrics.sort(*KEYS, "view", "k"),
            pl.read_parquet(path / "query_metrics.parquet").sort(*KEYS, "view", "k"),
        )
        assert_frame_equal(result.summary, pl.read_parquet(path / "summary.parquet"))
        if method == "binary":
            assert_frame_equal(
                compare_popularity_matched(data, result),
                pl.read_parquet(path / "matched.parquet"),
            )
    return path


def reference_inputs():
    """Load both pinned audiences for the same personal catalogue and judgments."""
    sets, catalogue, tags, embeddings, base, _ = comparison.inputs()
    snapshot = next(iter(sets.values()))
    refs = [row["artist_id"] for row in snapshot["references"]]
    pool = set(catalogue["artist_id"])
    shared = set(base["artist_id"]) & set(embeddings["artist_id"])
    if len(shared) != 493 or not set(refs) <= shared:
        raise ValueError("Different reference pool")
    paths = population.snapshot(2500)
    comparison.check_identity(catalogue, pl.read_parquet(paths.curated_artists))
    pilot = json.loads((expansion.PILOT.data_dir / "manifest.json").read_bytes())
    manifest = json.loads((paths.data_dir / "manifest.json").read_bytes())
    users = comparison.listener_ids(
        pilot["sources"], manifest["sources"], snapshot["user_id"]
    )
    if len(users) != 2499 or not set(base["user_id"]) <= users:
        raise ValueError("Unexpected account exclusion")
    extra = population.load_population(2500)
    pairs = pl.concat(
        [
            base.filter(
                pl.col("user_id").is_in([s["user_id"] for s in pilot["sources"]])
            ),
            extra.select("user_id", "artist_id").filter(
                pl.col("user_id").is_in(users), pl.col("artist_id").is_in(pool)
            ),
        ]
    )
    if (
        pairs.n_unique() != pairs.height
        or base.join(pairs, on=base.columns, how="anti").height
    ):
        raise ValueError("Incompatible reference audiences")
    return sets, catalogue, tags, embeddings, shared, {1000: base, 2500: pairs}


def reference_comparison():
    """Only score the 15 existing queries. Reuse the same embeddings and judgements."""
    sets, catalogue, tags, embeddings, shared, populations = reference_inputs()
    names = dict(catalogue.iter_rows())
    pool = set(names)
    refs = [row["artist_id"] for row in next(iter(sets.values()))["references"]]
    frames, changes, coverage = [], [], []
    semantic = None
    for size, data in populations.items():
        heard = set(data["artist_id"])
        if not shared <= heard:
            raise ValueError("Missing shared artist")
        coverage.append(
            {
                "population": size,
                "heard": len(heard),
                "shared": len(heard & set(embeddings["artist_id"])),
            }
        )
        for label, candidates in [("Shared 493", shared), ("Frozen 500", pool)]:
            rankings = comparison.rank(refs, candidates, data, embeddings, tags)
            scores = comparison.score(sets, rankings, label)
            frames.append(scores.with_columns(pl.lit(size).alias("population")))
            if semantic is None:
                semantic = rankings["BGE-M3 tags"]
            elif rankings["BGE-M3 tags"] != semantic:
                raise ValueError("Semantic ranking changed")
            if size == 1000:
                if label == "Shared 493":
                    original = rankings
                continue
            if label == "Shared 493":
                for q in refs:
                    before = original["Binary cosine"][q]
                    after = rankings["Binary cosine"][q]
                    for set_name, s in sets.items():
                        ref = next(x for x in s["references"] if x["artist_id"] == q)
                        for match in ref["matches"]:
                            a = match["artist_id"]
                            old = before.index(a) + 1 if a in before else None
                            new = after.index(a) + 1 if a in after else None
                            if old != new:
                                changes.append(
                                    {
                                        "Reference set": set_name,
                                        "Artist": names[q],
                                        "Match": names[a],
                                        "Before": old,
                                        "After": new,
                                    }
                                )
    results = pl.concat(frames)
    key = ["Catalogue", "Reference set", "Approach", "Artist"]
    baseline = results.filter(pl.col("population") == 1000).drop("population")
    old = comparison.OUTPUT / "private" / "by_artist.parquet"
    if old.exists():
        assert_frame_equal(baseline.sort(key), pl.read_parquet(old).sort(key))
    for size in (1000, 2500):
        current = results.filter(pl.col("population") == size)
        shared_scores = current.filter(pl.col("Catalogue") == "Shared 493")
        frozen_scores = current.filter(pl.col("Catalogue") == "Frozen 500")
        assert_frame_equal(
            shared_scores.drop("Catalogue").sort(key[1:]),
            frozen_scores.drop("Catalogue").sort(key[1:]),
        )
    overall = (
        results.group_by("population", *key[:3])
        .agg(pl.col(comparison.METRICS).mean())
        .sort(*key[:3], "population")
    )
    return {
        "reference": results,
        "overall": overall,
        "moves": pl.DataFrame(changes),
        "coverage": pl.DataFrame(coverage),
    }


def changes(old, fixed, new, start, end):
    rows = contributions(old, fixed, new)
    components = ["evidence", "catalogue", "new_queries"]
    if not np.allclose(
        rows.select(components).sum_horizontal(), rows["total"], atol=1e-12
    ):
        raise ValueError("Inconsistent contributions")
    return (
        rows.group_by("metric")
        .agg(
            pl.col(*components, "total").mean(),
            (pl.col("total") > 0).sum().alias("improved"),
            (pl.col("total") < 0).sum().alias("declined"),
        )
        .with_columns(start=pl.lit(start), end=pl.lit(end))
    )


def artist_changes(old, new, names):
    paired = old.select(*KEYS, METRIC, "support").join(
        new.select(*KEYS, METRIC, "support"), on=KEYS, validate="1:1", suffix="_new"
    )
    return (
        paired.group_by("query")
        .agg(
            pl.col("user_id").n_unique().alias("listeners"),
            pl.col("support").mean().alias("before_support"),
            pl.col("support_new").mean().alias("after_support"),
            pl.col(METRIC).mean().alias("before"),
            pl.col(METRIC + "_new").mean().alias("after"),
            (pl.col(METRIC + "_new") - pl.col(METRIC)).mean().alias("change"),
        )
        .join(names, on="query", validate="1:1")
        .sort("change", "query", descending=[True, False])
    )


def summarize_population(samples, fixed):
    tables = {
        k: [] for k in ("scores", "groups", "support", "changes", "artists", "steps")
    }
    names = pl.read_parquet(
        population.snapshot(2500).curated_artists,
        columns=["artist_id", "canonical_name"],
    ).rename({"artist_id": "query"})
    runs = {}
    for size, data in samples.items():
        for method in ["binary", "popularity"] if size in MAIN else ["binary"]:
            print("Checking", size, method, flush=True)
            path = saved_case(data, size, method)
            source = "matched" if method == "binary" else "summary"
            overall = pl.read_parquet(path / f"{source}.parquet").filter(
                pl.col("view") == "full", pl.col("group") == "all"
            )
            tables["scores"].append(
                overall.select(
                    "k",
                    METRIC,
                    "recall",
                    "available",
                    "relevant_coverage",
                    *(
                        ["expected_ndcg_log_listens", "delta_ndcg_log_listens"]
                        if method == "binary"
                        else []
                    ),
                ).with_columns(population=pl.lit(size), method=pl.lit(method))
            )
            if method != "binary":
                continue
            current = quality(path)
            if size == 70:
                original = current
            current = fixed_groups(original, current)
            runs[size] = current
            if size != 70:
                prev = population.SIZES[population.SIZES.index(size) - 1]
                before = runs[prev]
                paired = (
                    current.select(
                        "user_id", (pl.col(METRIC) - before[METRIC]).alias("gain")
                    )
                    .group_by("user_id")
                    .mean()
                )
                tables["steps"].append(
                    pl.DataFrame(
                        {
                            "start": [prev],
                            "end": [size],
                            "new_queries": [
                                current["returned"].sum() - before["returned"].sum()
                            ],
                            "improved": [(paired["gain"] > 0).sum()],
                            "declined": [(paired["gain"] < 0).sum()],
                            "median": [paired["gain"].median()],
                        }
                    )
                )
            if size not in MAIN:
                continue
            tables["groups"].append(
                summarize(current)[1]
                .select(
                    "group",
                    "users",
                    "queries",
                    METRIC,
                    "recall",
                    "available",
                    "relevant_coverage",
                )
                .with_columns(population=pl.lit(size))
            )
            shown = recommendation_support(
                data, pl.read_parquet(path / "rankings.parquet"), 10
            )
            shown = shown.drop("group").join(
                original.select(*KEYS, "group"), on=KEYS, validate="m:1"
            )
            tables["support"].append(
                shown.group_by("group")
                .agg(
                    pl.len().alias("positions"),
                    pl.col("shared").median().alias("median"),
                    (pl.col("shared") == 1).mean().alias("single"),
                )
                .with_columns(population=pl.lit(size))
            )
    for start, end in pairwise(MAIN):
        path = saved_case(fixed[end], end, "binary", fixed=True)
        middle = fixed_groups(original, quality(path))
        if not middle["available"].equals(runs[start]["available"]):
            raise ValueError("Fixed catalogue changed query eligibility")
        ranked = pl.read_parquet(path / "rankings.parquet")
        for fold in range(5):
            before = samples[start].training(fold).select("artist_id").unique()
            after = fixed[end].training(fold).select("artist_id").unique()
            shown = ranked.filter(pl.col("fold") == fold)["ranking"].explode(
                empty_as_null=False
            )
            if not set(shown) <= set(before["artist_id"]):
                raise ValueError("Ranking outside the preceding catalogue")
            if (
                before.height != after.height
                or before.join(after, on="artist_id", how="anti").height
            ):
                raise ValueError("Fixed catalogue differs from preceding population")
        tables["changes"].append(changes(runs[start], middle, runs[end], start, end))
    for start in (70, 1000):
        tables["artists"].append(
            artist_changes(runs[start], runs[2500], names).with_columns(
                start=pl.lit(start)
            )
        )
    return {k: pl.concat(v, how="diagonal_relaxed") for k, v in tables.items()}


def main():
    samples, fixed = population.populations()
    tables = summarize_population(samples, fixed)
    tables.update(reference_comparison())
    path = OUTPUT / "analysis"
    path.mkdir(exist_ok=True)
    for name, frame in tables.items():
        frame.write_parquet(path / f"{name}.parquet")
    sources = [
        Path(__file__),
        Path(comparison.__file__),
        *(
            Path(comparison.__file__).parent / name
            for name in ("evaluation.py", "embeddings.py", "tags.py")
        ),
        *Path(__file__).parent.glob("*.py"),
    ]
    meta = {
        "pins": population.PINS,
        "reference_inputs": {p.as_posix(): h for p, h in comparison.PINS.items()},
        "code": {p.name: digest(p) for p in sources},
        "seed": 42,
        "python": sys.version,
        "numpy": np.__version__,
        "polars": pl.__version__,
    }
    (path / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
