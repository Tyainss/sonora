import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    from functools import partial

    import marimo as mo
    import polars as pl

    from sonora.data.paths import DEFAULT_MULTI_USER_PATHS, DataPaths
    from sonora.similarity.behavioral.baselines import fit_popularity
    from sonora.similarity.behavioral.binary import fit_binary
    from sonora.similarity.behavioral.dataset import load_interactions
    from sonora.similarity.behavioral.diagnostics import recommendation_support
    from sonora.similarity.behavioral.evaluate import (
        compare_popularity_matched,
        evaluate,
    )
    from sonora.similarity.behavioral.splits import prepare_evaluation

    paths = DataPaths(DEFAULT_MULTI_USER_PATHS.data_dir / "pilot_snapshot")
    methods = {
        "Popularity": fit_popularity,
        "Cosine": partial(fit_binary, measure="cosine"),
        "Jaccard": partial(fit_binary, measure="jaccard"),
        "Lift": partial(fit_binary, measure="lift"),
    }
    return compare_popularity_matched, evaluate, load_interactions, methods, mo, paths, pl, prepare_evaluation, recommendation_support


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Artist similarity from shared listeners

    Given an artist someone enjoys, which other artists in their history can we recover from other people's listening?

    We count each listener once per artist, even if they listened only once. Popularity ranks by audience size. Cosine divides the shared audience by the geometric mean of the two audience sizes. Jaccard divides it by the number who heard either artist. Lift compares the overlap with what we'd expect if listening to the two artists were independent.

    The three similarity measures require a shared listener. Ties go in canonical artist ID order and short lists stay short.
    """)
    return


@app.cell
def _(load_interactions, paths, pl, prepare_evaluation):
    _pairs, snapshot = load_interactions(paths)
    data = prepare_evaluation(_pairs)
    names = pl.read_parquet(paths.curated_artists, columns=["artist_id", "canonical_name"])
    examples = ["Joe Satriani", "Slow J", "Kamasi Washington", "Carly Rae Jepsen"]
    return data, examples, names, snapshot


@app.cell(hide_code=True)
def _(data, mo, snapshot):
    mo.md(f"""
    **{data.assignments.height} users**, **{data.interactions.height:,} user-artist pairs** and **{data.queries.height:,} queries** across five user folds (seed {data.seed}). Each query artist has at least 10 listens and ranks in that user's top 20%, including ties.

    Pilot snapshot `{snapshot['generation_id']}`.
    """)
    return


@app.cell
def _(compare_popularity_matched, data, evaluate, examples, methods, names, pl, recommendation_support):
    _summaries, _stability, _profiles, _samples = [], [], [], []
    _comparisons = []
    _example_ids = names.filter(pl.col("canonical_name").is_in(examples))
    for _method, _fit in methods.items():
        _result = evaluate(data, _fit)
        _label = pl.lit(_method).alias("Method")
        _summaries.append(_result.summary.with_columns(_label))
        _stability.append(_result.stability.with_columns(_label))
        if _method != "Popularity":
            _comparisons.append(compare_popularity_matched(data, _result).with_columns(_label))
        _shown = recommendation_support(data, _result.rankings, 10)
        _stats = [
            pl.len().alias("Positions"),
            pl.col("listeners").mean().alias("Mean listeners"),
            pl.col("listeners").median().alias("Median listeners"),
            (100 * (pl.col("listeners") == 1).mean()).alias("One listener (%)"),
            (100 * (pl.col("listeners") >= 10).mean()).alias("10+ listeners (%)"),
            pl.col("shared").mean().alias("Mean shared"),
            pl.col("shared").median().alias("Median shared"),
            (100 * (pl.col("shared") == 0).mean()).alias("None (%)"),
            (100 * (pl.col("shared") == 1).mean()).alias("One shared (%)"),
            (100 * (pl.col("shared") >= 5).mean()).alias("5+ shared (%)"),
        ]
        _profiles.extend([
            _shown.select(_stats).with_columns(_label, group=pl.lit("all")),
            _shown.group_by("group").agg(_stats).with_columns(_label),
        ])
        _samples.append(
            _shown.filter((pl.col("fold") == 0) & (pl.col("rank") <= 5))
            .join(_example_ids, left_on="query", right_on="artist_id")
            .select("canonical_name", "rank", "artist_id", "shared", "listeners")
            .unique()
            .with_columns(_label)
        )
        del _result, _shown

    summary = pl.concat(_summaries)
    stability = pl.concat(_stability)
    profiles = pl.concat(_profiles, how="diagonal")
    samples = pl.concat(_samples)
    matched = pl.concat(_comparisons)
    return matched, profiles, samples, stability, summary


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How well do the rankings match held-out listening?

    NDCG gives more credit to artists near the top and uses log(1 + listens). Recall counts the share of artists heard at least twice that appear in the first ten. We average each user's queries first, then give every user equal weight.

    **Available** scores queries and targets in the training catalogue. **Full** uses the whole history and gives missing queries zero credit.
    """)
    return


@app.cell
def _(pl, summary):
    overall = summary.filter(pl.col("group") == "all")
    _at_ten = overall.filter(pl.col("k") == 10)
    (
        overall.pivot(on="k", index=["view", "Method"], values="ndcg_log_listens")
        .join(_at_ten, on=["view", "Method"], maintain_order="left")
        .select(
            pl.col("view").alias("History"), "Method",
            pl.col("ndcg_log_listens_users").alias("Users"),
            pl.col("ndcg_log_listens_queries").alias("Queries"),
            *[pl.col(str(_k)).round(4).alias(f"NDCG@{_k}") for _k in (5, 10, 20)],
            (100 * pl.col("recall")).round(3).alias("Recall@10 (%)"),
        )
        .sort("History", maintain_order=True)
    )
    return (overall,)


@app.cell(hide_code=True)
def _(mo, overall, pl):
    _coverage = overall.filter((pl.col("view") == "full") & (pl.col("k") == 20))
    _row = _coverage.row(0, named=True)
    mo.md(f"""
    **Popularity recovered the most listening at all three depths.** Cosine and Jaccard were close to each other. Lift recovered very little.

    All four methods returned 20 artists for every available query. Averaging users equally, **{_row['available']:.1%}** of queries and **{_row['relevant_coverage']:.1%}** of other artists in their histories were available.

    Does the result change if we score the same top ten using active days or raw listens?
    """)
    return


@app.cell
def _(overall, pl):
    overall.filter((pl.col("view") == "available") & (pl.col("k") == 10)).select(
        "Method",
        pl.col("ndcg_log_listens").alias("Log listens"),
        pl.col("ndcg_log_days").alias("Log active days"),
        pl.col("ndcg_listens").alias("Raw listens"),
    ).with_columns(pl.selectors.float().round(4))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Popularity still leads with each measure of listening. The gap widens in relative terms when heavy listening gets more credit.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How much does the query artist's audience matter?

    Full-history NDCG@10 by the number of training listeners who heard the query artist. A user contributes to each group where they have a scored query.
    """)
    return


@app.cell
def _(methods, pl, summary):
    groups = ["0", "1", "2-4", "5-9", "10+"]
    (
        summary.filter(
            (pl.col("view") == "full") & (pl.col("k") == 10) & (pl.col("group") != "all")
        )
        .pivot(
            on="Method",
            index=["group", "ndcg_log_listens_users", "ndcg_log_listens_queries"],
            values="ndcg_log_listens",
        )
        .sort(pl.col("group").cast(pl.Enum(groups)))
        .select(
            pl.col("group").alias("Listeners"),
            pl.col("ndcg_log_listens_users").alias("Users"),
            pl.col("ndcg_log_listens_queries").alias("Queries"),
            pl.col(list(methods)).round(4),
        )
    )
    return (groups,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Cosine and Jaccard rise from **0.008** with one listener to **about 0.31** with ten or more. Popularity stays above 0.53 in every group with listeners. The 4,519 queries missing from training score zero for every method.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Do similarity methods outperform equally popular random recommendations?

    For each method, keep the exact number of training listeners at every rank. Imagine drawing artists uniformly without replacement from the full training catalogue at that listener count. Only the query artist is excluded. A random match need not share a listener with it.

    Each position gets the group's average listening gain and its share of artists heard at least twice. These are the exact expected values, even when several ranks use the same group.

    **Difference** is the method score minus its own matched expectation. We use log listens for NDCG and percentage points for the Recall difference.
    """)
    return


@app.cell
def _(groups, matched, pl):
    _at_ten = matched.filter(pl.col("k") == 10)
    _scores = [
        "Method",
        pl.col("ndcg_log_listens").round(5).alias("NDCG@10"),
        pl.col("expected_ndcg_log_listens").round(5).alias("Expected NDCG"),
        pl.col("delta_ndcg_log_listens").round(5).alias("NDCG diff."),
        (100 * pl.col("recall")).round(4).alias("Recall@10 (%)"),
        (100 * pl.col("expected_recall")).round(4).alias("Expected (%)"),
        (100 * pl.col("delta_recall")).round(4).alias("Diff. (pp)"),
    ]
    matched_groups = (
        _at_ten.filter((pl.col("view") == "full") & (pl.col("group") != "all"))
        .sort(pl.col("group").cast(pl.Enum(groups)), maintain_order=True)
        .select(pl.col("group").alias("Listeners"), *_scores)
    )
    (
        _at_ten.filter(pl.col("group") == "all")
        .sort("view", maintain_order=True)
        .select(pl.col("view").alias("History"), *_scores)
    )
    return (matched_groups,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Cosine and Jaccard both beat equally popular random picks.** On available queries, each gains about **0.084 NDCG@10** and **0.24 percentage points of Recall@10**. Their shared listeners help recover artists in a user's history even after matching audience size. Global popularity still scores higher overall.

    Lift's gain is much smaller, at **0.00085 NDCG@10**.

    Does the difference depend on how many training listeners heard the query artist? The next table uses full histories, including unserved queries.
    """)
    return


@app.cell
def _(matched_groups, mo):
    mo.ui.table(matched_groups, selection=None, pagination=False, show_column_summaries=False)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    For cosine and Jaccard, the gain in full-history NDCG@10 grows from **0.0065** with one listener to **about 0.106** with ten or more. Lift falls below its own baseline on both metrics in the largest audience group. With no training listeners, neither ranking serves the query.

    The tables below include both history views. Blank scores mean the metric is undefined.
    """)
    return


@app.cell
def _(groups, matched, mo, pl):
    _details = {}
    for _metric, _label, _scale in [
        ("ndcg_log_listens", "NDCG using log listens", 1),
        ("ndcg_log_days", "NDCG using log active days", 1),
        ("ndcg_listens", "NDCG using raw listens", 1),
        ("recall", "Recall (%)", 100),
    ]:
        _table = (
            matched.sort("view", "k", pl.col("group").cast(pl.Enum(["all", *groups])), maintain_order=True)
            .select(
                pl.col("view").alias("History"), "Method", pl.col("k").alias("K"),
                pl.col("group").alias("Listeners"),
                pl.col(_metric + "_users").alias("Users"),
                pl.col(_metric + "_queries").alias("Queries"),
                (pl.col(_metric) * _scale).round(6).alias("Original"),
                (pl.col("expected_" + _metric) * _scale).round(6).alias("Expected"),
                (pl.col("delta_" + _metric) * _scale).round(6).alias("Difference"),
            )
        )
        _details[f"{_label} at 5, 10 and 20"] = mo.ui.table(
            _table, selection=None, pagination=False, page_size=_table.height,
            show_column_summaries=False,
        )
    mo.accordion(_details)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How popular are the recommended artists?

    Count each returned top-ten position once per held-out user and query. Audience sizes come from the corresponding training fold. An artist recommended often counts each time.
    """)
    return


@app.cell
def _(pl, profiles):
    exposure = profiles.filter(pl.col("group") == "all")
    exposure.select(
        "Method", "Positions", "Mean listeners", "Median listeners",
        "One listener (%)", "10+ listeners (%)",
    ).with_columns(pl.selectors.float().round(2))
    return (exposure,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The median recommendation has **49 listeners** for popularity, **11** for cosine and Jaccard, and **one** for lift. Cosine and Jaccard still draw just over half their recommendations from artists with ten or more listeners.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How many listeners heard both artists?

    A popular artist can appear even when nobody in training heard both artists. For the other methods, one shared listener is enough.
    """)
    return


@app.cell
def _(exposure, pl):
    exposure.select(
        "Method", "Mean shared", "Median shared", "None (%)", "One shared (%)", "5+ shared (%)",
    ).with_columns(pl.selectors.float().round(2))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Only popularity returns pairs with no shared listeners, and that happens less than 0.4% of the time. For lift, **90.5%** of recommendations rest on a single shared listener.

    The table below gives the **mean number of shared listeners** by the query artist's audience size.
    """)
    return


@app.cell
def _(groups, methods, pl, profiles):
    (
        profiles.filter(pl.col("group") != "all")
        .pivot(on="Method", index="group", values="Mean shared")
        .sort(pl.col("group").cast(pl.Enum(groups)))
        .select(pl.col("group").alias("Query listeners"), pl.col(list(methods)).round(2))
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Even for queries with ten or more listeners, lift averages only **1.2** shared listeners. For a fixed query, lift is highest whenever everyone who heard the recommendation also heard the query artist. One listener can earn that same maximum score as twenty.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How stable are the recommendations?

    Overlap measures how much of the list stays the same across training folds. Rank-biased overlap (RBO) gives more weight to agreement near the top. Both range from 0 to 1.

    We compare complete lists only, averaging fold pairs within each artist and then artists equally. Each pair of training sets shares 42 of 56 users, so these comparisons are dependent. RBO uses normalized prefix weights with persistence 0.9.
    """)
    return


@app.cell
def _(pl, stability):
    stability.filter(pl.col("group") == "all").select(
        "Method", pl.col("k").alias("K"), pl.col("artists").alias("Artists"),
        pl.col("valid").alias("Valid pairs"), pl.col("pairs").alias("All pairs"),
        pl.col("overlap").alias("Overlap"), pl.col("rbo").alias("RBO"),
    ).with_columns(pl.selectors.float().round(4)).sort("K", maintain_order=True)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Popularity keeps **83%** of its top ten across folds, compared with about **43%** for cosine and Jaccard. Lift has the highest RBO@10 despite its low listening scores. ID ordering can keep tied artists near the top across folds.

    For RBO@10, group each pair by the **smaller** of the two training audiences for the query artist. An artist can appear in more than one group.
    """)
    return


@app.cell
def _(groups, methods, pl, stability):
    (
        stability.filter((pl.col("k") == 10) & (pl.col("group") != "all") & (pl.col("valid") > 0))
        .pivot(on="Method", index=["group", "artists", "valid"], values="rbo")
        .sort(pl.col("group").cast(pl.Enum(groups)))
        .select(
            pl.col("group").alias("Lower support"),
            pl.col("artists").alias("Artists"),
            pl.col("valid").alias("Valid pairs"),
            pl.col(list(methods)).round(3),
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Cosine and Jaccard are most stable in the one-listener group, where they recover the least listening. A single returning listener can preserve the same set of tied artists.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What do the first five recommendations look like?

    We chose four eligible artists from fold 0 before scoring, spanning instrumental rock, Portuguese hip-hop, jazz and pop. Each represents a different audience size. All four methods use the same training users.

    The numbers in parentheses show **shared listeners / total listeners of the recommended artist**.
    """)
    return


@app.cell
def _(data, examples, methods, mo, names, pl, samples):
    _counts = dict(
        data.training(0).group_by("artist_id").len()
        .join(names, on="artist_id").select("canonical_name", "len").iter_rows()
    )
    _rankings = (
        samples.join(names.rename({"canonical_name": "artist"}), on="artist_id")
        .with_columns(
            item=pl.format("{} ({}/{})", "artist", "shared", "listeners")
        )
        .pivot(on="Method", index=["canonical_name", "rank"], values="item")
        .sort("rank")
    )
    _blocks = []
    for _name in examples:
        _n = _counts[_name]
        _blocks.append(mo.md(f"### {_name} · {_n} training listener{'s' if _n != 1 else ''}"))
        _blocks.append(mo.ui.table(
            _rankings.filter(pl.col("canonical_name") == _name)
            .select(pl.col("rank").alias("Rank"), *methods),
            selection=None, pagination=False, show_column_summaries=False,
        ))
    mo.vstack(_blocks)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Popularity starts with Rihanna for all four queries. Cosine and Jaccard give identical top fives in these examples, including Sam The Kid for Slow J and Dua Lipa for Carly Rae Jepsen.

    For Joe Satriani, all three similarity methods return the same five artists. Each shares his only listener, so the IDs decide their order. Lift also puts The Mighty Diamonds first for Kamasi Washington and Carly Rae Jepsen.

    ### How many artists tie for first place with lift?

    Count other artists whose entire audience also heard the query artist.
    """)
    return


@app.cell
def _(data, examples, names, pl):
    _audiences = {
        _artist: set(_users)
        for _artist, _users in data.training(0).group_by("artist_id").agg("user_id").iter_rows()
    }
    _ids = dict(
        names.filter(pl.col("canonical_name").is_in(examples))
        .select("canonical_name", "artist_id").iter_rows()
    )
    _rows = []
    for _name in examples:
        _query = _ids[_name]
        _listeners = _audiences[_query]
        _ties = sum(
            _other <= _listeners
            for _artist, _other in _audiences.items() if _artist != _query
        )
        _rows.append({
            "Query artist": _name,
            "Listeners": len(_listeners),
            "Artists at maximum lift": _ties,
            "Share of other artists (%)": round(100 * _ties / (len(_audiences) - 1), 1),
        })
    pl.DataFrame(_rows)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    For Carly Rae Jepsen, **58,465 artists** get the maximum lift score. The top ten depend entirely on the ID tie-break. That helps explain how lift can keep returning the same artists while recovering so little held-out listening.
    """)
    return


if __name__ == "__main__":
    app.run()
