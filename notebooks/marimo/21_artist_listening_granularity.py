import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import polars as pl

    from sonora.similarity.behavioral.granularity import OUTPUT, SEEDS

    _root = Path(mo.cli_args().get("root", str(OUTPUT)))
    methods = ["binary", "counts", "days", "popularity"]
    _cases = [
        *methods, "binary_repeat", "counts_repeat", "popularity_repeat",
        *[f"{_mode}_{_seed}" for _mode in ("concentrated", "dispersed") for _seed in SEEDS],
    ]

    def _read(table):
        return pl.concat([pl.read_parquet(_root / case / "analysis" / f"{table}.parquet") for case in _cases])

    quality = _read("quality")
    overall = quality.filter(pl.col("group") == "all").join(
        _read("details"), on="case", validate="1:1", maintain_order="left"
    )
    coverage = _read("coverage").group_by("case", maintain_order=True).mean()
    changes = _read("changes")
    agreement = _read("agreement")
    return agreement, changes, coverage, methods, mo, overall, pl, quality


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # How much listening detail does artist similarity need?

    We hold out 14 of 70 listeners at a time. Each of the 38,175 queries is an artist in the listener's top 20% with at least ten plays. Each listener is held out once. We only change the other 56 histories and use every artist that remains in training.

    ## Do active days help recover more of a listener's history?

    Cosine compares artists across listeners. Each listener contributes either 1 for presence, log(1 + plays) or log(1 + distinct UTC listening days). Popularity ranks by listener count alone.

    We score the first ten recommendations against complete histories and average users equally. **NDCG** gives more credit to high ranks and uses log plays. We also score those same lists using log active days. **Recall** measures the share of artists heard at least twice that we recover. **Gain** is the difference in NDCG from random picks matched on audience size at each rank.
    """)
    return


@app.cell
def _(methods, overall, pl):
    overall.filter(pl.col("case").is_in(methods)).select(
        pl.col("case").alias("Training"),
        pl.col("ndcg_log_listens").alias("NDCG"),
        pl.col("ndcg_log_days").alias("NDCG by days"),
        (100 * pl.col("recall")).alias("Recall (%)"),
        pl.col("matched_gain").alias("Gain"),
        pl.col("fold_overlap").alias("Fold overlap"),
        pl.col("fold_rbo").alias("Fold RBO"),
    ).with_columns(pl.selectors.float().round(4))
    return


@app.cell(hide_code=True)
def _(changes, mo, overall, pl):
    _wins = changes.filter((pl.col("case") == "days") & (pl.col("change") > 0)).height
    _days = overall.filter(pl.col("case") == "days").row(0, named=True)
    _counts = overall.filter(pl.col("case") == "counts").row(0, named=True)
    mo.md(f"""
    Active days improve NDCG by **{_days['ndcg_log_listens'] - _counts['ndcg_log_listens']:.4f}** over plays, with gains for **{_wins} of 70** users. The two rankings share **{10 * _days['overlap']:.1f} of ten** artists on average across the same query artists and folds.

    Days and counts are similarly stable across folds. Overlap counts shared recommendations and RBO gives earlier matches more weight. The training sets share 42 users.

    Binary presence edges out counts on NDCG, while counts recover more repeat artists and gain more over equally popular picks. Popularity itself recovers the most listening. This measures history overlap. It cannot settle which artists sound most similar.

    ## What disappears when we drop single plays?

    A single play means one listener heard an artist exactly once. Other listeners can still keep that artist in the catalogue. We average the catalogue and profile counts across folds. History coverage is the share of other artists in held-out histories still available in training.
    """)
    return


@app.cell
def _(coverage, overall, pl):
    coverage.filter(pl.col("case").is_in(["counts", "counts_repeat"])).join(
        overall, on="case", maintain_order="left"
    ).select(
        pl.col("case").replace({"counts": "All plays", "counts_repeat": "Repeat only"}).alias("Training"),
        pl.col("interactions").round().cast(int).alias("Pairs"),
        pl.col("artists").round().cast(int).alias("Artists"),
        pl.col("multiple").round().cast(int).alias("2+ listeners"),
        pl.col("median_artists").round().cast(int).alias("Median artists per user"),
        pl.col("available_queries").alias("Queries served"),
        (100 * pl.col("relevant_coverage")).round(1).alias("History covered (%)"),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    All 56 training listeners remain in each fold, but about **40% of artists** disappear. We lose **1,713 queries**, including 1,221 that originally had just one training listener.

    Which artists are most affected? Scores show full-history NDCG@10. Groups below use each query's original training audience, even when it disappears. Unavailable queries score zero. Availability averages users equally.
    """)
    return


@app.cell
def _(pl, quality):
    _keys = ["group", "queries"]
    _kept = quality.filter(pl.col("case") == "counts_repeat")
    (
        quality.filter(pl.col("case").is_in(["binary", "counts", "days", "counts_repeat"]) & (pl.col("group") != "all"))
        .pivot(on="case", index=_keys, values="ndcg_log_listens")
        .join(_kept.select(*_keys, "available"), on=_keys)
        .sort(pl.col("group").cast(pl.Enum(["0", "1", "2-4", "5-9", "10+"])))
        .select(
            pl.col("group").alias("Listeners"), pl.col("queries").alias("Queries"),
            pl.col("binary", "counts", "days").round(4),
            pl.col("counts_repeat").round(4).alias("Counts without singles"),
            (100 * pl.col("available")).round(1).alias("Still available (%)"),
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With one original listener, only **60%** of queries remain available when users count equally. With ten or more, every query survives. Scores vary far more across audience sizes than between plays and days.

    ## Does removing single plays improve recommendations?

    **Available** scores only queries and targets that remain in training. **Full** keeps all held-out histories intact. Both columns show NDCG@10.
    """)
    return


@app.cell
def _(overall, pl):
    overall.filter(pl.col("case").is_in(["binary", "counts", "popularity", "binary_repeat", "counts_repeat", "popularity_repeat"])).select(
        pl.col("case").str.split("_").list.first().alias("Method"),
        pl.col("case").str.ends_with("_repeat").alias("Repeat only"),
        pl.col("available_ndcg").alias("Available"),
        pl.col("ndcg_log_listens").alias("Full"),
        (100 * pl.col("recall")).alias("Full Recall (%)"),
        pl.col("shared").round(2).alias("Mean shared listeners"),
    ).sort("Method", "Repeat only").with_columns(pl.selectors.float().round(4))
    return


@app.cell(hide_code=True)
def _(agreement, mo, overall, pl):
    _row = overall.filter(pl.col("case") == "counts_repeat").row(0, named=True)
    _common = agreement.filter((pl.col("case") == "counts_repeat") & (pl.col("group") == "all")).row(0, named=True)
    mo.md(f"""
    Every method scores better on the smaller catalogue and worse on full histories. For count cosine, **{_row['no_shared'] / _row['original_positions']:.1%}** of the original top-ten positions lose all shared listeners. Repeat appearances count each time.

    Comparing the same {_common['pairs']:,} artist and fold combinations, RBO for counts rises from {_common['rbo']:.3f} to {_common['rbo_new']:.3f}. Lists are more stable across folds, but only {_row['overlap']:.1%} of recommendations match the original lists within the same fold.

    ## How much do small gaps in individual profiles matter?

    Eight earlier exports lacked 454 artists heard once across those profiles. One listener accounted for 379 of those gaps, about 10% of their single plays. We use the counts as a stress test. The snapshots were taken on different dates, so the discrepancies cannot tell us the current error rate.

    In each training fold we remove random single plays from the same users or spread the same number of removals across all single plays. This removes 72 to 454 interactions per fold, about 0.22% overall. We compare five draws per scenario with complete play counts. Repeated listening stays intact.
    """)
    return


@app.cell
def _(overall, pl):
    _base = overall.filter(pl.col("case") == "counts").row(0, named=True)
    _delta = pl.col("ndcg_log_listens") - _base["ndcg_log_listens"]
    _lost = _base["available_queries"] - pl.col("available_queries")
    (
        overall.filter(pl.col("case").str.contains(r"_\d+$"))
        .group_by(pl.col("case").str.split("_").list.first().alias("Loss"), maintain_order=True)
        .agg(
            _delta.min().alias("Min NDCG change"),
            _delta.max().alias("Max NDCG change"),
            _lost.min().alias("Fewest queries lost"),
            _lost.max().alias("Most queries lost"),
            (100 * pl.col("overlap").mean()).round(2).alias("Mean overlap (%)"),
        )
        .with_columns(pl.selectors.float().round(6))
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Both patterns leave most recommendations intact. Overlap compares complete lists for the same artist in the same fold. The query losses show what this comparison leaves out.

    **Keep play counts, including single plays.** Active days help a little, but the much larger constraint here is finding enough people who heard the same artists. These results cover small gaps among single plays only.
    """)
    return


if __name__ == "__main__":
    app.run()
