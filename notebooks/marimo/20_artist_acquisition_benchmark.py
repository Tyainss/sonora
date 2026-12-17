import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path

    import marimo as mo
    import polars as pl

    _run = Path(mo.cli_args().get("run", "artifacts/lastfm-benchmark-artists-pilot"))
    inventory = json.loads((_run / "inventory.json").read_bytes())
    profiles = pl.read_parquet(_run / "profiles.parquet")
    costs = pl.read_parquet(_run / "projections.parquet")
    sample = pl.read_parquet(_run / "sample.parquet")
    return costs, inventory, mo, pl, profiles, sample


@app.cell(hide_code=True)
def _(mo, profiles):
    mo.md(f"""
    # How much could artist counts save?

    The {profiles.height} detailed histories give us measured file sizes and recorded page counts.
    The ranking estimates use each listener's artist count and synthetic files. We have no live ranking measurements.

    ## How much did detailed histories cost?
    """)
    return


@app.cell
def _(pl, profiles):
    _measures = profiles.select(
        pl.col("raw_bytes").truediv(1e6).alias("Raw MB"),
        pl.col("original_pages").alias("Verified pages"),
        pl.col("elapsed_seconds").truediv(60).alias("Elapsed minutes"),
    )
    pl.DataFrame([
        {"Per listener": name, "Minimum": s.min(), "Median": s.median(), "Maximum": s.max()}
        for name, s in _measures.to_dict(as_series=True).items()
    ]).with_columns(pl.selectors.numeric().round(2))
    return


@app.cell(hide_code=True)
def _(inventory, mo, profiles):
    _snapshot = inventory["snapshot_bytes"]
    _events = _snapshot["curated/listening_events.parquet"]
    mo.md(f"""
    The pilot uses **{profiles['raw_bytes'].sum() / 1e9:.2f} GB** of raw data.
    The snapshot uses **{sum(_snapshot.values()) / 1e6:.1f} MB**, including {_events / 1e6:.1f} MB of curated events.

    Original extraction times add up to {profiles['elapsed_seconds'].sum() / 3600:.1f} hours.
    One history alone spans {profiles['elapsed_seconds'].max() / 3600:.1f} hours. Interruptions count toward these times.
    Page counts exclude discovery, initial history checks and retries.

    ## How many ranking pages would we need?
    """)
    return


@app.cell
def _(pl, profiles):
    pl.DataFrame([
        {"Source": label, "Total pages": s.sum(), "Median per listener": s.median(), "Maximum": s.max()}
        for label, s in [
            ("Scrobbles, recorded", profiles["original_pages"]),
            ("Artists, estimated", profiles["estimated_pages"]),
        ]
    ])
    return


@app.cell(hide_code=True)
def _(inventory, mo, profiles):
    _ratio = profiles["original_pages"].sum() / profiles["estimated_pages"].sum()
    _once = profiles["single_listen_artists"].sum() / profiles["artists"].sum()
    mo.md(f"""
    With {inventory['page_size']} artists per page, the histories used **{_ratio:.0f} times as many pages** as the ranking estimate.
    This assumes Last.fm returns one row per dated, canonical artist. Name differences, undated plays and later listening could change the result.

    **{_once:.1%} of listener–artist pairs have one play.** A ranking could miss many of those artists and still account for almost all plays.

    ## What would a larger population cost?

    These estimates allow one to two seconds per ranking request. They exclude discovery, retries and time spent writing files.
    The larger-library scenario uses only the quarter of listeners with the most artists.
    """)
    return


@app.cell
def _(costs, pl):
    _large = costs.filter(pl.col("scenario") == "largest_quarter")
    costs.filter(pl.col("scenario") == "pilot").join(
        _large.select("users", pl.col("ranking_requests").alias("Larger libraries, requests")), on="users"
    ).select(
        pl.col("users").alias("Listeners"),
        pl.col("ranking_requests").alias("Requests"),
        pl.col("hours_at_1s").round(2).alias("Hours at 1 s"),
        pl.col("hours_at_2s").round(2).alias("Hours at 2 s"),
        (pl.col("synthetic_raw_bytes") / 1e6).round(1).alias("Raw MB"),
        (pl.col("synthetic_pair_bytes") / 1e6).round(1).alias("Pairs MB"),
        "Larger libraries, requests",
    ).sort("Listeners")
    return


@app.cell(hide_code=True)
def _(mo, profiles):
    _raw = profiles["synthetic_raw_bytes"].sum() / 1e6
    _normalized = profiles["synthetic_normalized_bytes"].sum() / 1e6
    _parquet = profiles["synthetic_parquet_bytes"].sum() / 1e6
    mo.md(f"""
    The mix of listeners can more than double the request estimate.
    These are capacity estimates only. [Last.fm's API terms](https://www.last.fm/api/tos) restrict systematic collection, storage and model development.

    The synthetic pilot used {_raw:.1f} MB with original-style records, {_normalized:.1f} MB for normalized NDJSON and {_parquet:.1f} MB for ranking Parquet.
    The pairs column counts only user IDs, artist IDs and plays in Parquet. Shared artist tables cost extra.

    ## Which histories would test the assumptions?
    """)
    return


@app.cell
def _(pl, sample):
    sample.select(
        pl.col("profile").alias("History"),
        pl.col("dated").alias("Dated plays"),
        pl.col("undated").alias("Undated"),
        pl.col("artists").alias("Artists"),
        pl.col("span_days").alias("Span in days"),
        pl.col("estimated_pages").alias("Estimated pages"),
    )
    return


@app.cell(hide_code=True)
def _(mo, sample):
    mo.md(f"""
    These {sample.height} histories span {sample['estimated_pages'].sum()} estimated pages.
    Inactivity at the original cutoff makes some histories useful for checking discrepancies, though listening may have resumed.
    The largest library would test whether the least-played artists survive pagination.
    """)
    return


if __name__ == "__main__":
    app.run()
