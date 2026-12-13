import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import polars as pl

    from sonora.data import acquire_lastfm as storage
    from sonora.data.curate_multi_user import (
        build_multi_user_dataset,
        read_multi_user_dataset,
    )
    from sonora.data.paths import DEFAULT_MULTI_USER_PATHS
    from sonora.data.pilot_analysis import (
        acquisition_progress,
        analyze_dataset,
        discovery_summary,
        rejection_counts,
        top_artist_overlaps,
    )

    paths = DEFAULT_MULTI_USER_PATHS
    return (
        acquisition_progress,
        alt,
        analyze_dataset,
        build_multi_user_dataset,
        discovery_summary,
        mo,
        paths,
        pl,
        read_multi_user_dataset,
        rejection_counts,
        storage,
        top_artist_overlaps,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Multi-user listening pilot

    Can the collected listening histories support behavioral artist similarity?
    """)
    return


@app.cell
def _(mo):
    refresh = mo.ui.run_button(label="Refresh progress")
    build = mo.ui.run_button(label="Build dataset from completed users", kind="success")
    mo.hstack([refresh, build])
    return build, refresh


@app.cell
def _(acquisition_progress, paths, refresh, storage):
    _ = refresh.value
    _campaign = paths.raw_lastfm_dir / "discovery.json"
    campaign = storage._read_json(_campaign) if _campaign.is_file() else {}
    progress = acquisition_progress(paths=paths)
    return campaign, progress


@app.cell(hide_code=True)
def _(campaign, discovery_summary, mo):
    _summary = discovery_summary(campaign)
    _rejection = _summary["rejection_share"]
    _rate = f"{_rejection:.1%}" if _rejection is not None else "not yet available"
    mo.md(f"""
    ## Collection progress

    **{_summary['collected']} / {_summary['target']} users collected**. Campaign status: **{_summary['status']}**.

    {_summary['discovered']} discovered, {_summary['evaluated']} evaluated, {_summary['accepted']} accepted, {_summary['rejected']} rejected. Rejection share: **{_rate}**.

    """)
    return


@app.cell
def _(mo, progress):
    mo.ui.table(progress, selection=None)
    return


@app.cell(hide_code=True)
def _(campaign, discovery_summary, mo, pl, progress):
    _summary = discovery_summary(campaign)
    _completed = progress.filter(pl.col("status") == "completed").height
    _synced = progress.filter(pl.col("last_successful_sync_at").is_not_null()).height
    _rejected = progress["rejected_windows"].sum()
    _target = (
        "The collection target was reached."
        if _summary["status"] == "target_reached"
        else "The collection target has not been reached."
    )
    mo.md(f"""
    {_target} {_completed} histories are currently complete, with {_rejected:,} rejected windows recorded.
    Successful synchronization is recorded for {_synced} users.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Selection and diversity
    """)
    return


@app.cell
def _(campaign, mo, rejection_counts):
    mo.ui.table(rejection_counts(campaign), selection=None)
    return


@app.cell
def _(alt, campaign, mo, top_artist_overlaps):
    overlaps = top_artist_overlaps(campaign)
    mo.ui.altair_chart(
        alt.Chart(overlaps).mark_bar().encode(
            x=alt.X("shared_top_artists:O", title="Shared top-20 artists"),
            y=alt.Y("count():Q", title="User pairs"),
            tooltip=["shared_top_artists:O", "count():Q"],
        )
    )
    return (overlaps,)


@app.cell(hide_code=True)
def _(mo, overlaps, pl):
    _pairs = overlaps.height
    if _pairs:
        _low = overlaps.filter(pl.col("shared_top_artists") <= 1).height
        _high = overlaps.filter(pl.col("shared_top_artists") >= 10).height
        _output = mo.md(f"""
        {_low / _pairs:.1%} of user pairs share at most one top-20 artist, and {_high:,} of {_pairs:,} share ten or more.

        {"Most users have substantially different favorite artists." if _low > _pairs / 2 else "Many user pairs share more than one favorite artist."} This does not establish diversity across musical communities.
        """)
    else:
        _output = None
    _output
    return


@app.cell
def _(build, build_multi_user_dataset, paths, read_multi_user_dataset):
    dataset = (
        build_multi_user_dataset(paths=paths)
        if build.value else read_multi_user_dataset(paths=paths)
    )
    return (dataset,)


@app.cell(hide_code=True)
def _(analyze_dataset, dataset, mo):
    mo.stop(
        dataset is None,
        mo.callout("Build a dataset after at least one nonempty history has completed to enable listening analysis.", kind="info"),
    )
    analysis = analyze_dataset(dataset)
    _summary = analysis.summary
    mo.md(f"""
    ## Listening dataset

    Snapshot built **{dataset.manifest['created_at']}**, covering **{_summary['users']} users** ({_summary['active_users']} with listens).

    **{_summary['listens']:,} listens** and **{_summary['artists']:,} artists**.

    There are **{_summary['repeated_clean_rows']:,} repeated clean event rows** and **{_summary['repeated_curated_rows']:,} repeated canonical event rows**. They represent {_summary['repeated_clean_rows'] / _summary['listens']:.3%} and {_summary['repeated_curated_rows'] / _summary['listens']:.3%} of listens, respectively. Repetition alone does not establish an extraction error.
    """)
    return (analysis,)


@app.cell(hide_code=True)
def _(dataset, mo):
    if dataset is not None and dataset.manifest.get("undated_record_count", 0):
        _sources = dataset.manifest["sources"]
        _affected = [
            f"- **{source['username']}** — {source['undated_record_count']:,} records"
            for source in _sources
            if source["undated_record_count"]
        ]
        _details = "\n        ".join(_affected)
        _output = mo.md(f"""
        ### Undated records

        **{dataset.manifest['undated_record_count']:,} records** have timestamps before 2002.
        The snapshot keeps them in a separate table and excludes them from the listening metrics.

        {_details}
        """)
    else:
        _output = None
    _output
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Listening activity and artist coverage
    """)
    return


@app.cell
def _(analysis, mo):
    mo.ui.table(analysis.activity, selection=None)
    return


@app.cell(hide_code=True)
def _(analysis, mo):
    _activity = analysis.activity
    _largest = analysis.summary["largest_user_listen_share"]
    mo.md(f"""
    The most active listener accounts for {_largest:.1%} of all listens.
    Median listening history: {_activity['listens'].median():,.0f} listens.
    User activity varies, so raw play counts would give more weight to heavier listeners.
    """)
    return


@app.cell
def _(alt, analysis, mo):
    mo.ui.altair_chart(
        alt.Chart(analysis.listener_distribution).mark_bar().encode(
            x=alt.X("listeners:O", title="Listeners per artist"),
            y=alt.Y("artists:Q", title="Artists"),
            tooltip=["listeners:O", "artists:Q"],
        )
    )
    return


@app.cell
def _(analysis, mo):
    mo.ui.table(analysis.artists, selection=None)
    return


@app.cell(hide_code=True)
def _(analysis, mo, pl):
    _artists = analysis.artists
    _total = _artists.height
    _shared_artists = _artists.filter(pl.col("listeners") >= 2)
    _shared = _shared_artists.height
    _five = _artists.filter(pl.col("listeners") >= 5).height
    _ten = _artists.filter(pl.col("listeners") >= 10).height
    _max = _artists["listeners"].max()
    _median_share = _shared_artists["largest_listener_share"].median()
    _concentration = (
        f"Among artists with multiple listeners, the median largest listener share is {_median_share:.1%}."
        if _median_share is not None else "No artists have multiple listeners."
    )
    mo.md(f"""
    **{_shared:,} artists ({_shared / _total:.1%})** have at least two listeners;
    {_five:,} have at least five and {_ten:,} have at least ten.
    The most widely heard artists reach {_max} listeners.

    {1 - _shared / _total:.1%} of artists have only one listener. {_concentration}

    Multiple listeners provide evidence for comparing artists, but the similarity of sparsely heard artists will be harder to establish.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Metadata quality
    """)
    return


@app.cell
def _(analysis, mo):
    mo.ui.table(analysis.metadata, selection=None)
    return


@app.cell(hide_code=True)
def _(analysis, mo, pl):
    _metadata = dict(analysis.metadata.select("column", "missing_share").iter_rows())
    _required = ["user_id", "listened_at", "artist_name", "track_name", "source"]
    _missing = analysis.metadata.filter(pl.col("column").is_in(_required))["missing"].sum()
    _result = (
        "No required listening-event values are missing."
        if not _missing else f"There are {_missing:,} missing required values."
    )
    mo.md(f"""
    {_result} Artist and track MusicBrainz IDs are missing in
    {_metadata['artist_mbid']:.1%} and {_metadata['track_mbid']:.1%} of listens, respectively.
    Artist and track names therefore remain important for identity resolution.
    """)
    return


if __name__ == "__main__":
    app.run()
