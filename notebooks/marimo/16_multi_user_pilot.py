import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import altair as alt
    import marimo as mo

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
        acquisition_progress, alt, analyze_dataset, build_multi_user_dataset,
        discovery_summary, mo, paths, read_multi_user_dataset, rejection_counts,
        storage, top_artist_overlaps,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Multi-user listening pilot

    Are we collecting reliable histories, reaching varied listeners, and retaining enough shared listening to study artist relationships?

    Progress uses the current campaign. Listening analysis uses a separate, fixed curated snapshot.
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

    Accepted users count toward the target only after their full history is published.
    """)
    return


@app.cell
def _(mo, progress):
    mo.ui.table(progress, selection=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Selection and diversity

    Failure timestamps are historical diagnostics, not proof that a user is currently failing. Rejected windows show where verification required another attempt or daily fallback.

    Top-20 overlap uses cached all-time rankings and the discovery name-matching rule. It is separate from canonical artist overlap in the curated histories.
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
    _shared = _summary["shared_artist_share"]
    _share = f"{_shared:.1%}" if _shared is not None else "not available"
    mo.md(f"""
    ## Listening dataset

    Snapshot built **{dataset.manifest['created_at']}**, covering **{_summary['users']} users** ({_summary['active_users']} with listens).

    **{_summary['listens']:,} listens**, **{_summary['artists']:,} artists**, and **{_summary['shared_artists']:,} artists with at least two listeners** ({_share}).

    There are **{_summary['repeated_clean_rows']:,} repeated clean event rows** and **{_summary['repeated_curated_rows']:,} repeated canonical event rows**. These occurrences are retained; repetition alone does not establish an extraction error.
    """)
    return (analysis,)


@app.cell(hide_code=True)
def _(dataset, mo):
    if dataset is not None and "undated_record_count" in dataset.manifest:
        _sources = dataset.manifest["sources"]
        _affected = [
            f"- **{source['username']}** — {source['undated_record_count']:,} records"
            for source in _sources
            if source["undated_record_count"]
        ]
        _details = "\n        ".join(_affected)
        mo.md(f"""
        ### Undated records

        **{dataset.manifest['undated_record_count']:,} records** have timestamps before 2002.
        The snapshot keeps them in a separate table and excludes them from the listening metrics.

        {_details}
        """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Listening activity and artist coverage

    Compare user activity before interpreting aggregate artist popularity. Artists heard by multiple users provide the overlap needed for behavioral similarity; variety alone is not enough.
    """)
    return


@app.cell
def _(analysis, mo):
    mo.ui.table(analysis.activity, selection=None)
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
def _(mo):
    mo.md(r"""
    ## Metadata quality

    Missing album names and MusicBrainz IDs are optional metadata gaps. Required event values should remain complete.
    """)
    return


@app.cell
def _(analysis, mo):
    mo.ui.table(analysis.metadata, selection=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Pilot review

    - Did interruptions resume cleanly, and were all published histories verified?
    - Do overlap and rejection patterns suggest that exploration stayed within one community?
    - How many artists have multiple listeners, and how much does one user dominate their listens?
    - Should we expand collection, change the sampling rules, or investigate data-quality issues first?

    This pilot is a social-network sample, not a representative sample of Last.fm users. Review the evidence before choosing the next dataset size.
    """)
    return


if __name__ == "__main__":
    app.run()
