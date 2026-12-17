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
    _live = Path(mo.cli_args().get("live", "artifacts/lastfm-benchmark-artists-live/validated"))
    measured = pl.read_parquet(_live / "measured.parquet")
    costs = pl.read_parquet(_live / "projections.parquet")
    diagnostic = json.loads((_live / "pagination.json").read_bytes())
    return costs, diagnostic, inventory, measured, mo, pl, profiles


@app.cell(hide_code=True)
def _(mo, profiles):
    mo.md(f"""
    # How much could artist counts save?

    The {profiles.height} detailed histories give us measured file sizes and recorded page counts.
    We collected all reported pages for eight contrasting libraries from [Last.fm](https://www.last.fm/).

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

    ## What did the eight exports cost?
    """)
    return


@app.cell
def _(measured, pl):
    measured.select(
        pl.col("profile").alias("History"),
        pl.col("artists").alias("Pilot artists"),
        pl.col("records").alias("Ranking rows"),
        pl.col("wire_requests").alias("Requests"),
        pl.col("collection_seconds").round(2).alias("Seconds"),
        pl.col("missing_artists").alias("Missing"),
        pl.col("additional_artists").alias("Additional"),
    )
    return


@app.cell(hide_code=True)
def _(measured, mo, profiles):
    _old = profiles.filter(profiles["user_id"].is_in(measured["user_id"].implode()))
    _t = measured.sum().row(0, named=True)
    mo.md(f"""
    The eight rankings took **{_t['collection_seconds']:.1f} seconds** and {_t['wire_requests']} requests without retries.
    The original histories took {_old['elapsed_seconds'].sum()/60:.1f} recorded minutes and {_old['original_pages'].sum():,} verified pages.
    Raw files fell from {_old['raw_bytes'].sum()/1e6:,.1f} MB to {_t['raw_bytes']/1e6:.1f} MB.

    ## Which artists were missing?

    The detailed histories end on November 18. The December 17 rankings include later listening and may reflect edits.
    Applying the pilot's aliases reduces missing names from {_t['missing_names']} to **{_t['missing_artists']} missing listener–artist pairs**.
    """)
    return


@app.cell
def _(measured, pl):
    _t = measured.sum().row(0, named=True)
    pl.DataFrame([
        {"Pilot plays": band, "Pairs": _t[band+"_artists"],
         "Missing": _t[band+"_artists"] - _t[band+"_found"],
         "Found (%)": round(100*_t[band+"_found"]/_t[band+"_artists"],2),
         "Same count": _t[band+"_exact"]}
        for band in ("1","2-4","5-9","10+")
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    One listener accounts for 379 of 454 missing one-play pairs. The other seven retain 99.2% of those pairs.
    The ranking totals exceed dated plays by 14,452. Including 10,052 undated plays reduces the gap to 4,400.
    One listener lost 4,339 plays overall, so new listening alone cannot explain the differences.

    ## Can matching totals hide missing artists?

    We repeated the broad library with smaller pages. We also checked the boundary where 3,764 artists tie at one play.
    """)
    return


@app.cell
def _(diagnostic, measured, pl):
    _broad = measured.filter(pl.col("profile") == "Broad library").row(0, named=True)
    pl.DataFrame([
        {"Page size": label, "Rows": run["rows"], "Plays": run["plays"],
         "Distinct names":run["unique_names"],"Repeated names beyond first":run["repeats"],
         "Missing one-play pairs":_broad["1_artists"] - found}
        for label, run, found in [
            ("500", diagnostic["original"], _broad["1_found"]),
            ("250", diagnostic["repeat"], diagnostic["comparison"]["dated"]["canonical"]["coverage"]["1"]["found"]),
            ("462 prefix + 500 tail", diagnostic["boundary"]["repeat"], diagnostic["boundary_comparison"]["coverage"]["1"]["found"]),
        ]
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The first two exports have identical totals but different artists. The third row is a diagnostic reconstruction.
    It joins a new prefix to the original tail after verifying 82 overlapping ranks. It still has repeated names.
    Matching totals and consecutive ranks cannot establish completeness.

    ## What would a larger population cost?

    We scaled each pilot library by the observed ratio of ranking rows to dated artists and rounded up to whole pages.
    Times use the measured seconds per request. Storage uses measured bytes per row.
    """)
    return


@app.cell
def _(costs, pl):
    _large = costs.filter(pl.col("scenario") == "largest_quarter")
    costs.filter(pl.col("scenario") == "pilot").join(
        _large.select("users", pl.col("requests").alias("Larger libraries, requests")), on="users"
    ).select(
        pl.col("users").alias("Listeners"),
        pl.col("requests").alias("Requests"),
        pl.col("hours").round(2).alias("Hours"),
        (pl.col("raw_bytes") / 1e6).round(1).alias("Raw MB"),
        (pl.col("pair_bytes") / 1e6).round(1).alias("Pairs MB"),
        "Larger libraries, requests",
    ).sort("Listeners")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Using only the 18 broadest pilot libraries more than doubles the expected requests.
    The estimates exclude discovery, writing time, shared identity tables and diagnostic checks.
    Rechecking suspect rankings could add substantial cost.
    """)
    return


if __name__ == "__main__":
    app.run()
