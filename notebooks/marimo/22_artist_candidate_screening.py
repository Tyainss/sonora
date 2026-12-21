import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import polars as pl

    from sonora.similarity.behavioral.screening import OUTPUT

    _root = Path(mo.cli_args().get("root", str(OUTPUT)))
    runs = pl.read_parquet(_root / "coverage.parquet")
    quality = pl.read_parquet(_root / "quality.parquet")
    means = runs.group_by("policy", "budget").mean().sort("policy", "budget")
    final = means.filter(pl.col("budget") == 48).sort("second", descending=True)
    return final, means, mo, pl, quality


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Is it worth previewing listeners?

    An artist with one listener gains a shared audience when a second person plays them. How many existing artists reach that point for the same number of requests?

    Each replay starts with 16 training listeners. We collect in random order or preview two candidates at a time and finish one. Coverage favours artists with one listener. Diversity favours less overlap with the closest existing profile. Combined multiplies the coverage score by the fraction outside that profile.

    The numbers in the names give the preview size. We keep any complete preview. Otherwise we request the ranking from the start, except in the optimistic reuse case. A partial download earns no credit.
    """)
    return


@app.cell
def _(means, pl):
    means.select("policy", "budget", pl.col("second").round(0)).pivot(
        on="budget", index="policy", values="second"
    ).sort("48", descending=True)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Direct collection adds the most second listeners at every budget, even when we give screening credit for reusing the first page. These are averages over 16 shuffles of the same five training folds. All 70 listeners came from one network.

    ## Where do the requests go?

    At 48 requests, compare how much listening we collect and how often that listening helps an existing artist.
    """)
    return


@app.cell
def _(final, pl):
    final.select(
        "policy",
        pl.col("screens").round(1).alias("Incomplete previews"),
        pl.col("repeats").round(1).alias("Repeated starts"),
        pl.col("additions").round(1).alias("Listeners added"),
        pl.col("interactions").round(0).alias("Interactions"),
        (1000 * pl.col("second") / pl.col("interactions")).round(1).alias("Second listeners per 1,000"),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Screening finds more second listeners per interaction. Paying for rejected previews and downloading the first page again leaves fewer requests for complete libraries.

    ## Does screening help elsewhere?

    The first two counts track existing artists crossing each threshold. New artists were absent at the start. Distance is one minus the largest share of artists in common across the union of two libraries, comparing each addition with the initial listeners.
    """)
    return


@app.cell
def _(final, pl):
    final.select(
        "policy", pl.col("five", "ten", "new", "new_shared").round(0),
        pl.col("distance").round(3),
        (100 * pl.col("served")).round(2).alias("Newly served queries (pp)"),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Diversity screening finds slightly more distinct libraries. Direct collection brings more artists to five and ten listeners and serves more held-out queries. Library overlap measures listening differences. It cannot establish genre or social diversity.

    ## Do recommendations improve?

    For one shuffle at 48 requests, compare play-count cosine on the same held-out histories. Each user has equal weight.
    """)
    return


@app.cell
def _(pl, quality):
    quality.select(
        "policy", pl.col("ndcg_log_listens").round(4).alias("NDCG@10"),
        (100 * pl.col("recall")).round(3).alias("Recall@10 (%)"),
        pl.col("rbo").round(3).alias("Rank agreement@10"),
        pl.col("valid").alias("Valid comparisons"),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Direct collection recovers slightly more listening in this shuffle. Screening shows slightly higher rank agreement across fewer valid comparisons. A single shuffle gives little evidence about recommendation quality. The stronger reason to collect directly is the consistent coverage advantage.
    """)
    return


if __name__ == "__main__":
    app.run()
