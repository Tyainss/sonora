import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    from statistics import median

    import marimo as mo
    import polars as pl

    from sonora.data.paths import DEFAULT_MULTI_USER_PATHS, DataPaths
    from sonora.similarity.behavioral.dataset import load_interactions
    from sonora.similarity.behavioral.splits import (
        listener_support,
        prepare_evaluation,
        support_group,
    )

    _pairs, snapshot = load_interactions(DataPaths(DEFAULT_MULTI_USER_PATHS.data_dir / "pilot_snapshot"))
    data = prepare_evaluation(_pairs)
    return data, listener_support, median, mo, pl, snapshot, support_group


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Can we compare fans with people who never played the artist?

    A **fan** heard the artist at least ten times and ranked them in their top 20% by listens, including ties. **Other listeners** heard the artist but missed that cutoff. **Non-listeners** have no recorded plays of the artist. They may never have encountered the music.

    Each fold holds out 14 users. We count each artist who qualified for at least one user anywhere in the pilot, even in folds where that artist has no fans.
    """)
    return


@app.cell
def _(data, listener_support, median, pl, support_group):
    _artists = sorted(data.queries["artist_id"].unique())
    _fans = {a: set(users) for a, users in data.queries.group_by("artist_id").agg("user_id").iter_rows()}
    _listeners = {
        a: set(users) for a, users in data.interactions.group_by("artist_id").agg("user_id").iter_rows()
        if a in _fans
    }
    _users = set(data.assignments["user_id"])
    _histories = {
        user: dict(frame.select("artist_id", "listens").iter_rows())
        for (user,), frame in data.interactions.partition_by("user_id", as_dict=True).items()
    }
    _volume = {u: sum(h.values()) for u, h in _histories.items()}


    def _audience(artist, users):
        fans = _fans[artist] & users
        heard = _listeners[artist] & users
        never = users - heard
        assert fans <= heard
        return {
            "artist": artist,
            "fans": len(fans),
            "other": len(heard - fans),
            "never": len(never),
            "fan_plays": median([_volume[u] - _histories[u][artist] for u in fans]) if fans else None,
            "non_plays": median([_volume[u] for u in never]) if never else None,
            "fan_artists": median([len(_histories[u]) - 1 for u in fans]) if fans else None,
            "non_artists": median([len(_histories[u]) for u in never]) if never else None,
        }


    _rows = []
    for _fold, _members in data.assignments.group_by("fold").agg("user_id").sort("fold").iter_rows():
        _held = set(_members)
        _support = listener_support(data.training(_fold))
        for _artist in _artists:
            _n = _support.get(_artist, 0)
            _row = _audience(_artist, _held)
            assert _n + _row["fans"] + _row["other"] == len(_listeners[_artist])
            _rows.append({**_row, "fold": _fold, "support": _n, "group": support_group(_n)})

    folds = pl.from_dicts(_rows, infer_schema_length=None)
    whole = pl.from_dicts([_audience(a, _users) for a in _artists], infer_schema_length=None)
    available = folds.filter(pl.col("support") > 0)
    comparable = available.filter((pl.col("fans") > 0) & (pl.col("never") > 0))
    combined = comparable.group_by("artist").agg(
        pl.min_horizontal("fans", "never").sum().alias("pairs"), pl.len().alias("folds")
    )
    assert folds.height == len(_artists) * data.assignments["fold"].n_unique()
    assert folds["fans"].sum() == data.queries.height
    assert folds.group_by("artist").agg(pl.col("fans", "other", "never").sum()).sort("artist").equals(
        whole.select("artist", "fans", "other", "never")
    )
    return available, combined, comparable, folds, whole


@app.cell(hide_code=True)
def _(data, mo, snapshot, whole):
    mo.md(f"""
    **{whole.height:,} query artists** and **{data.queries.height:,} fan queries** across {data.assignments.height} users. Pilot snapshot `{snapshot['generation_id']}`, seed {data.seed}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Who is in each held-out audience?

    “No fans” uses all query artists. The remaining percentages and audience sizes describe artists with fans. We show medians for other listeners and non-listeners. P90 and P10 show the upper end of fan counts and the lower end of non-listener counts.

    “All folds” counts each artist separately in each fold. “All 70 users” counts each artist once across the pilot.
    """)
    return


@app.cell
def _(folds, pl, whole):
    def _distribution(label, frame):
        active = frame.filter(pl.col("fans") > 0)
        return {
            "Sample": label,
            "With fans": active.height,
            "No fans (%)": 100 * (frame["fans"] == 0).mean(),
            "Single fan (%)": 100 * (active["fans"] == 1).mean(),
            "Fans (P90)": active["fans"].quantile(0.9),
            "Other listeners": active["other"].median(),
            "Non-listeners": active["never"].median(),
            "Non-listeners (P10)": active["never"].quantile(0.1),
        }


    distribution = pl.DataFrame([
        _distribution(f"Fold {f}", frame)
        for (f,), frame in folds.partition_by("fold", as_dict=True).items()
    ] + [
        _distribution("All folds", folds),
        _distribution("All 70 users", whole),
    ]).with_columns(pl.selectors.float().round(1))
    distribution
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **76.7%** of artist-folds with fans have just one fan. A typical one has 12 non-listeners. Even across all 70 users, two thirds of query artists have only one fan.

    ## How many artists have enough people on both sides?

    Try several minimum sizes. A within-fold comparison needs a training listener so the artist is available for ranking. “Fan queries” is the share of the 33,656 available fan queries kept.

    **Across folds** counts how many artists could supply that many distinct fan and non-listener pairs in total. Pair people within each held-out fold only, counting up to the smaller audience in each fold. **All 70** ignores folds and training availability to show how much evidence exists in the histories.
    """)
    return


@app.cell
def _(available, combined, pl, whole):
    def qualifying(frame, minimum):
        return frame.filter((pl.col("fans") >= minimum) & (pl.col("never") >= minimum))


    sizes = [1, 2, 3, 4, 5, 7, 10]
    coverage = pl.DataFrame([
        {
            "Minimum each": n,
            "Artist-folds": kept.height,
            "Artists in any fold": kept["artist"].n_unique(),
            "In multiple folds": (kept.group_by("artist").len()["len"] >= 2).sum(),
            "Fan queries (%)": round(100 * kept["fans"].sum() / available["fans"].sum(), 2),
            "Across folds": (combined["pairs"] >= n).sum(),
            "All 70": qualifying(whole, n).height,
        }
        for n in sizes
        for kept in [qualifying(available, n)]
    ])
    coverage
    return (qualifying,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With three people on each side, **1,277 artists** qualify in at least one fold. At five, only **331** qualify, covering **7.9%** of available fan queries. Of 899 artist-folds with five or more fans, only 474 also have five non-listeners.

    Combining within-fold comparisons could bring five pairs within reach for **1,690 artists**. Those pairs may come from different rankings. Each fold's users must be compared on the same ranking fitted without them. The training sets share 42 users, so agreement across folds gives limited independent confirmation.

    ## Which artists would the comparison cover?

    Count artist-folds with at least one fan, grouped by distinct training listeners. Audience sizes are medians. The zero group shows audiences for artists missing from training and is excluded from the within-fold comparisons above.
    """)
    return


@app.cell
def _(folds, pl, qualifying):
    by_support = pl.DataFrame([
        {
            "Training listeners": group,
            "Artist-folds with fans": frame.height,
            "Fans": frame["fans"].median(),
            "Non-listeners": frame["never"].median(),
            **{f"{n}+ each": qualifying(frame, n).height for n in [1, 2, 3, 5]},
        }
        for group in ["0", "1", "2-4", "5-9", "10+"]
        for frame in [folds.filter((pl.col("group") == group) & (pl.col("fans") > 0))]
    ])
    by_support
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    At three per side, **2,415 of 2,605** usable comparisons involve artists with at least ten training listeners. At five, that becomes **473 of 474**. Larger minimums shift the question toward widely heard artists.

    ## Do fans and non-listeners have similar listening histories?

    Remove the query artist and its plays from each history. For each artist and sample, compare the two audiences' median listens and distinct artists. The table shows the median of those medians and how often the fan median is higher. Each comparison counts once.
    """)
    return


@app.cell
def _(comparable, pl, qualifying, whole):
    activity = pl.DataFrame([
        {
            "Sample": label,
            "Minimum each": n,
            "Comparisons": frame.height,
            "Measure": measure,
            "Fans": round(frame["fan_" + key].median(), 1),
            "Non-listeners": round(frame["non_" + key].median(), 1),
            "Fans higher (%)": round(100 * (frame["fan_" + key] > frame["non_" + key]).mean(), 1),
        }
        for label, base in [("Within fold", comparable), ("All 70", whole)]
        for n in [1, 5]
        for frame in [qualifying(base, n)] if frame.height
        for key, measure in [("plays", "Listens"), ("artists", "Artists")]
    ])
    activity
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Even with five per side, fans heard more distinct artists in **94.3%** of within-fold comparisons. A recommendation could appear more relevant to fans simply because they have heard more music. Increasing the audience size alone leaves this problem in place.

    ## What can this pilot support?

    We can explore audience differences for a subset of artists. A broad claim about fan preferences would be hard to defend. Many comparisons depend on one fan, and the same users appear across artists.

    More users could help if they add fans of less widely heard artists and non-listeners with comparable histories. The all-user counts show what larger audiences could make possible, but using everyone for both fitting and evaluation would leak listening history. Before interpreting a difference as specific to fans, check whether both groups include people with similar listening volume and breadth.
    """)
    return


if __name__ == "__main__":
    app.run()
