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

    Requiring more listening evidence can reduce the number of artists we can compare.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Which artists are suitable for evaluating discovery?

    Compare a minimum number of listens, the most-listened-to fraction of each
    user's artists, and a combination of both. Artists tied at a ranking cutoff
    are all included.
    """)
    return


@app.cell
def _(activity, interactions, pl):
    _ranked = interactions.with_columns(
        pl.col("listens").rank(method="min", descending=True).over("user_id").alias("artist_rank"),
        pl.len().over("user_id").alias("user_artists"),
    )
    _rules = [
        ("5+ listens", 5, None),
        ("10+ listens", 10, None),
        ("20+ listens", 20, None),
        ("Top 20%", None, 0.2),
        ("Top 50%", None, 0.5),
        ("10+ listens and top 20%", 10, 0.2),
        ("10+ listens and top 50%", 10, 0.5),
    ]
    _users = activity.select("user_id", "listens", "artists").sort("listens", "user_id")
    _users = _users.with_row_index("_position").with_columns(
        pl.when(pl.col("_position") < _users.height // 3)
        .then(pl.lit("Lower"))
        .when(pl.col("_position") < 2 * _users.height // 3)
        .then(pl.lit("Middle"))
        .otherwise(pl.lit("Higher"))
        .alias("activity_group")
    ).drop("_position")
    _rows = []
    for _label, _minimum, _fraction in _rules:
        _eligible = _ranked.filter(
            (pl.col("listens") >= _minimum if _minimum is not None else pl.lit(True))
            & (
                pl.col("artist_rank") <= (pl.col("user_artists") * _fraction).ceil()
                if _fraction is not None else pl.lit(True)
            )
        )
        _counts = _eligible.group_by("user_id").agg(
            pl.len().alias("queries"),
            (pl.col("listens") < 5).sum().alias("few_listens"),
            pl.col("listens").sum().alias("eligible_listens"),
        )
        _rows.append(
            _users.join(_counts, on="user_id", how="left")
            .with_columns(pl.col("queries", "few_listens", "eligible_listens").fill_null(0))
            .with_columns(
                pl.lit(_label).alias("rule"),
                (100 * pl.col("queries") / pl.col("artists")).alias("artist_share"),
                (100 * pl.col("eligible_listens") / pl.col("listens")).alias("listen_share"),
            )
        )
    query_eligibility = pl.concat(_rows)
    return (query_eligibility,)


@app.cell
def _(pl, query_eligibility):
    eligibility_summary = (
        query_eligibility.group_by("rule", maintain_order=True)
        .agg(
            pl.col("queries").min().alias("Min queries per user"),
            pl.col("queries").median().alias("Median queries per user"),
            (pl.col("queries") == 0).sum().alias("Users without queries"),
            (100 * pl.col("few_listens").sum() / pl.col("queries").sum())
            .fill_nan(None).alias("Queries with <5 listens (%)"),
            pl.col("listen_share").median().alias("Median share of listens kept (%)"),
        )
        .rename({"rule": "Eligibility rule"})
        .with_columns(pl.selectors.numeric().round(1))
    )
    eligibility_summary
    return (eligibility_summary,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Does the rule affect users with shorter histories differently?

    Users are divided into three similarly sized groups by total listens. Each
    value is the median percentage of a user's artists that remain eligible.
    """)
    return


@app.cell
def _(pl, query_eligibility):
    eligibility_by_activity = (
        query_eligibility.group_by("rule", maintain_order=True)
        .agg(
            pl.col("artist_share").filter(pl.col("activity_group") == _group)
            .median().alias(_group)
            for _group in ["Lower", "Middle", "Higher"]
        )
        .rename({"rule": "Eligibility rule"})
        .with_columns(pl.selectors.numeric().round(1))
    )
    eligibility_by_activity
    return (eligibility_by_activity,)


@app.cell(hide_code=True)
def _(eligibility_by_activity, eligibility_summary, mo, pl):
    _absolute = eligibility_by_activity.filter(pl.col("Eligibility rule") == "10+ listens").row(0, named=True)
    _relative = eligibility_summary.filter(pl.col("Eligibility rule") == "Top 20%").row(0, named=True)
    _combined = eligibility_summary.filter(pl.col("Eligibility rule") == "10+ listens and top 20%").row(0, named=True)
    mo.md(f"""
    With a minimum of 10 listens, users in the lower-activity group keep a median of **{_absolute['Lower']:.1f}%** of their artists, compared with **{_absolute['Higher']:.1f}%** in the higher-activity group.

    Selecting the top 20% by listen count gives a median of **{_relative['Median queries per user']:,.0f}** query artists per user. Adding a minimum of 10 listens reduces this to **{_combined['Median queries per user']:,.0f}** and leaves **{_combined['Users without queries']}** users without eligible artists.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How much weight should each artist receive?

    Compare listens and active days, using raw counts and log(1 + count).
    """)
    return


@app.cell
def _(interactions, pl):
    _rows = []
    for _label, _gain in [
        ("Listens", pl.col("listens").cast(pl.Float64)),
        ("Log listens", pl.col("listens").log1p()),
        ("Active days", pl.col("active_days").cast(pl.Float64)),
        ("Log active days", pl.col("active_days").log1p()),
    ]:
        _per_user = (
            interactions.with_columns(_gain.alias("gain"))
            .group_by("user_id")
            .agg(
                pl.col("gain").max().alias("top_gain"),
                pl.col("gain").top_k(10).sum().alias("top_ten_gain"),
                pl.col("gain").filter(pl.col("listens") == 1).sum().alias("single_gain"),
                pl.col("gain").sum().alias("total_gain"),
            )
        )
        _rows.append({
            "Relevance": _label,
            "Top artist share of top 10 (%)": 100 * (
                _per_user["top_gain"] / _per_user["top_ten_gain"]
            ).median(),
            "Top 10 share of all credit (%)": 100 * (
                _per_user["top_ten_gain"] / _per_user["total_gain"]
            ).median(),
            "Artists heard once share of credit (%)": 100 * (
                _per_user["single_gain"] / _per_user["total_gain"]
            ).median(),
        })
    relevance_summary = pl.DataFrame(_rows).with_columns(pl.selectors.numeric().round(1))
    relevance_summary
    return (relevance_summary,)


@app.cell(hide_code=True)
def _(mo, pl, relevance_summary):
    _raw = relevance_summary.filter(pl.col("Relevance") == "Listens").row(0, named=True)
    _log = relevance_summary.filter(pl.col("Relevance") == "Log listens").row(0, named=True)
    mo.md(f"""
    With raw listens, the top artist accounts for **{_raw['Top artist share of top 10 (%)']:.1f}%** of the credit among the ten most-listened-to artists for a typical user, compared with **{_log['Top artist share of top 10 (%)']:.1f}%** after the log transformation.

    Artists heard once account for {_raw['Artists heard once share of credit (%)']:.1f}% of the total credit with raw listens and {_log['Artists heard once share of credit (%)']:.1f}% with log listens.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Do listens and active days rank artists similarly?

    Compare their rankings for artists heard at least 10 times using Spearman
    correlation. A value of 1 means the rankings agree perfectly.
    """)
    return


@app.cell
def _(interactions, pl):
    _per_user = (
        interactions.filter(pl.col("listens") >= 10)
        .group_by("user_id")
        .agg(pl.corr("listens", "active_days", method="spearman").alias("correlation"))
        .with_columns(pl.col("correlation").fill_nan(None))
    )
    relevance_rank_agreement = _per_user.select(
        pl.col("correlation").count().alias("Users with defined correlation"),
        pl.col("correlation").quantile(0.1).alias("10th percentile"),
        pl.col("correlation").median().alias("Median"),
        pl.col("correlation").quantile(0.9).alias("90th percentile"),
    ).with_columns(pl.selectors.float().round(2))
    relevance_rank_agreement
    return (relevance_rank_agreement,)


if __name__ == "__main__":
    app.run()
