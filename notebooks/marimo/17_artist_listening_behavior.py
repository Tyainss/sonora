import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import polars as pl

    from sonora.data.paths import DEFAULT_MULTI_USER_PATHS, DataPaths

    paths = DataPaths(DEFAULT_MULTI_USER_PATHS.data_dir / "pilot_snapshot")
    return mo, paths, pl


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Artist listening behavior

    How much do listening habits vary across users, and how much evidence do we have for comparing artists?
    """)
    return


@app.cell
def _(paths, pl):
    artists = pl.read_parquet(paths.curated_artists).select("artist_id")
    interactions = (
        pl.scan_parquet(paths.curated_listening_events)
        .group_by("user_id", "artist_id")
        .agg(
            pl.len().alias("listens"),
            pl.col("listened_at").dt.date().n_unique().alias("active_days"),
        )
        .collect()
    )
    if not interactions.height:
        raise ValueError("The listening dataset is empty")
    if artists["artist_id"].n_unique() != artists.height:
        raise ValueError("The artist catalogue contains duplicate IDs")
    if interactions.join(artists, on="artist_id", how="anti").height:
        raise ValueError("Listening events reference unknown artists")

    interactions = interactions.with_columns(
        pl.col("listens").sum().over("user_id").alias("user_listens")
    ).with_columns(
        (pl.col("listens") / pl.col("user_listens")).alias("listening_share")
    )
    return (interactions,)


@app.cell(hide_code=True)
def _(interactions, mo):
    mo.md(f"""
    **{interactions['user_id'].n_unique():,} users**, **{interactions['artist_id'].n_unique():,} listened-to artists** and **{interactions['listens'].sum():,} dated listens**.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How different are users' listening histories?
    """)
    return


@app.cell
def _(interactions, pl):
    activity = interactions.group_by("user_id").agg(
        pl.col("user_listens").first().alias("listens"),
        pl.len().alias("artists"),
        pl.col("listening_share").max().alias("top_artist_share"),
        (pl.col("listens") == 1).mean().alias("single_listen_share"),
    )
    pl.DataFrame(
        [
            {
                "Measure": _label,
                "Minimum": activity[_column].min() * _scale,
                "10th percentile": activity[_column].quantile(0.1) * _scale,
                "Median": activity[_column].median() * _scale,
                "90th percentile": activity[_column].quantile(0.9) * _scale,
                "Maximum": activity[_column].max() * _scale,
            }
            for _label, _column, _scale in [
                ("Listens", "listens", 1),
                ("Artists", "artists", 1),
                ("Top artist share (%)", "top_artist_share", 100),
                ("Artists heard once (%)", "single_listen_share", 100),
            ]
        ]
    ).with_columns(pl.selectors.numeric().round(1))
    return (activity,)


@app.cell(hide_code=True)
def _(activity, mo):
    _listens = activity["listens"]
    _ratio = _listens.max() / _listens.min()
    mo.md(f"""
    The smallest history contains **{_listens.min():,} listens**, compared with **{_listens.median():,.0f}** for a typical user. The largest is {_ratio:,.1f} times the smallest.

    Raw counts reflect both artist preference and the amount of listening history available. Listening share removes differences in total volume, but gives users with short histories the same total listening share (100%) as users with long ones.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How often do users return to the same artists?

    A user-artist pair groups all of one user's listens to an artist. Listening on multiple days shows that the user returned to the artist.
    """)
    return


@app.cell
def _(interactions, pl):
    _total_pairs = interactions.height
    _total_listens = interactions["listens"].sum()
    engagement = pl.DataFrame(
        [
            {
                "Listens per user and artist": _label,
                "User-artist pairs": _group.height,
                "Share of pairs (%)": round(100 * _group.height / _total_pairs, 1),
                "Share of listens (%)": round(100 * _group["listens"].sum() / _total_listens, 1),
                "Heard on multiple days (%)": round(100 * (_group["active_days"] > 1).mean(), 1)
                if _group.height else None,
            }
            for _label, _lower, _upper in [
                ("1", 1, 2),
                ("2-4", 2, 5),
                ("5-9", 5, 10),
                ("10-49", 10, 50),
                ("50+", 50, None),
            ]
            for _group in [
                interactions.filter(
                    (pl.col("listens") >= _lower)
                    & ((pl.col("listens") < _upper) if _upper is not None else pl.lit(True))
                )
            ]
        ]
    )
    engagement
    return (engagement,)


@app.cell(hide_code=True)
def _(engagement, interactions, mo):
    _single = engagement.row(0, named=True)
    _returning = (interactions["active_days"] > 1).mean()
    mo.md(f"""
    One-off listens account for **{_single['Share of pairs (%)']:.1f}% of user-artist pairs** but **{_single['Share of listens (%)']:.1f}% of all listens**. Users return to an artist on multiple days in {_returning:.1%} of pairs.

    Treating every heard artist equally would give one-off listens the same weight as repeated listening.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How much artist coverage remains if we require repeated listening?

    Compare the number of artists heard by several users when we count all listeners or only users with repeated listening.
    """)
    return


@app.cell
def _(interactions, pl):
    support = interactions.group_by("artist_id").agg(
        pl.len().alias("any_listen"),
        (pl.col("listens") >= 5).sum().alias("five_listens"),
        (pl.col("active_days") >= 2).sum().alias("multiple_days"),
    )
    coverage = pl.DataFrame(
        [
            {
                "Minimum listeners": _minimum,
                "Any listen": (support["any_listen"] >= _minimum).sum(),
                "5+ listens each": (support["five_listens"] >= _minimum).sum(),
                "2+ days each": (support["multiple_days"] >= _minimum).sum(),
            }
            for _minimum in [1, 2, 5, 10]
        ]
    )
    coverage
    return (coverage,)


@app.cell(hide_code=True)
def _(coverage, mo):
    _two = coverage.row(1, named=True)
    mo.md(f"""
    **{_two['Any listen']:,} artists** have at least two listeners, compared with **{_two['2+ days each']:,}** when both listeners must have heard the artist on different days.

    Requiring more listening evidence can reduce the number of artists we can compare. These counts describe artist coverage, not how many listeners a particular pair of artists shares.
    """)
    return


if __name__ == "__main__":
    app.run()
