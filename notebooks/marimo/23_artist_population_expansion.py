import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import polars as pl

    from sonora.similarity.behavioral.expansion import OUTPUT
    from sonora.similarity.behavioral.expansion_report import EXAMPLES

    _root = Path(mo.cli_args().get("root", str(OUTPUT))) / "analysis"

    def read(name):
        return pl.read_parquet(_root / f"{name}.parquet")

    quality = read("quality")
    details = read("details")
    overall = quality.filter((pl.col("group") == "all") & (pl.col("subset") == "all")).join(
        details.drop("available"), on=["sample", "method"], validate="1:1", maintain_order="left"
    )
    return EXAMPLES, details, mo, overall, pl, quality, read


@app.cell
def _(mo):
    mo.md(r"""
    # Do 430 more listeners improve artist recommendations?

    We hold out the same 14 listeners in each of five folds. The 38,175 queries come from the same 70 detailed histories. Each artist has at least ten plays and ranks in the listener's top 20%, including ties.

    **Pilot** uses 56 training listeners. **Fixed** adds 430 profiles but keeps only artists already in that fold's catalogue. **Expanded** also allows every new artist. All three include single plays.

    ## Which artists gain listeners?

    Average artist counts per training fold, grouped by minimum audience size.
    """)
    return


@app.cell
def _(pl, read):
    read("coverage").group_by("sample", maintain_order=True).mean().select(
        "sample", "users", "artists", "multiple", "five", "ten", "second", "new_shared"
    ).rename({"multiple": "2+", "five": "5+", "ten": "10+", "second": "Gained a second", "new_shared": "New with 2+"}).with_columns(pl.selectors.numeric().round().cast(int))
    return


@app.cell
def _(mo):
    mo.md(r"""
    About 30,300 existing artists gain a second listener per fold. Another 84,200 artists enter the catalogue with at least two listeners.

    All five methods return ten recommendations for **36,971 of 38,175 queries**, up from 33,656. With equal weight per listener, availability rises from 90.3% to 97.1%. Coverage of other artists in held-out histories rises from 76.3% to 90.7%.

    ## Do we recover more of each listener's history?

    NDCG gives more credit to high ranks and uses log(1 + plays). Recall measures how many artists heard at least twice appear in the top ten. Missing queries score zero. We average each listener's queries first and then weight listeners equally.

    Binary cosine, Jaccard and lift use audience overlap. Counts uses cosine weighted by log(1 + plays). Popularity ranks solely by audience size.
    """)
    return


@app.cell
def _(overall, pl):
    overall.select(
        "method", "sample", pl.col("ndcg_log_listens").alias("NDCG@10"),
        (100 * pl.col("recall")).alias("Recall@10 (%)"),
        pl.col("matched").alias("Above matched"),
        pl.col("ndcg_log_days").alias("NDCG by days"),
    ).with_columns(pl.selectors.float().round(4))
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Above matched** subtracts the expected NDCG of random picks with the exact same training audience size at each rank. Each catalogue has its own comparison. Active days come only from the held-out histories.

    **Binary cosine recovers the most listening among the similarity methods** at 5, 10 and 20. At ten, its advantage over equally popular picks is almost identical to that of counts and Jaccard. Much of its lead comes from recommending more popular artists. Global popularity still leads on NDCG, though its recall at ten falls.

    ## How much comes from ranking the original artists better?

    First add listeners while keeping the original catalogue. Then allow new candidates on previously served queries. Finally include the contribution of newly served queries. These changes add up to the total NDCG change. Each uses the listener's full query count.
    """)
    return


@app.cell
def _(pl, read):
    read("changes").filter(pl.col("metric") == "ndcg_log_listens").group_by("method", maintain_order=True).agg(
        pl.col("evidence", "catalogue", "new_queries", "total").mean().round(5),
        (pl.col("total") > 0).sum().alias("Listeners improving"),
    ).rename({"evidence": "More listeners", "catalogue": "More candidates", "new_queries": "New queries"})
    return


@app.cell
def _(mo):
    mo.md(r"""
    For binary cosine, **0.1002 of the 0.1021 gain** comes from ranking the original artists better. Allowing new candidates slightly reduces the score on existing queries. For counts, that reduction outweighs the benefit from newly served queries.

    On the queries served in both runs, how do the scores compare with the newly served queries? Here each column averages only the queries it describes.
    """)
    return


@app.cell
def _(pl, quality):
    quality.filter((pl.col("group") == "all") & (pl.col("subset") != "all")).with_columns(
        label=pl.when(pl.col("subset") == "new").then(pl.lit("new queries")).otherwise(pl.col("sample"))
    ).pivot(on="label", index="method", values="ndcg_log_listens").with_columns(pl.selectors.float().round(4))
    return


@app.cell
def _(mo):
    mo.md(r"""
    The 3,315 newly served queries remain difficult. Binary cosine scores 0.036 on them, compared with 0.333 on those served in both runs. Another 1,204 queries still have no training listener.

    ## Do artists with small audiences benefit?

    Keep each query in its original training audience group. Scores use full histories, including queries still missing. Availability gives each listener equal weight within a group.
    """)
    return


@app.cell
def _(pl, quality):
    _groups = quality.filter((pl.col("group") != "all") & (pl.col("subset") == "all"))
    _counts = _groups.filter((pl.col("method") == "counts") & (pl.col("sample") == "expanded"))
    _scores = _groups.filter(pl.col("method").is_in(["binary", "counts"])).with_columns(
        label=pl.concat_str("method", "sample", separator=" ")
    ).pivot(on="label", index="group", values="ndcg_log_listens")
    _counts.select("group","users","queries",(100*pl.col("available")).alias("Available (%)")).join(
        _scores, on="group"
    ).sort(pl.col("group").cast(pl.Enum(["0","1","2-4","5-9","10+"]))).with_columns(pl.selectors.float().round(4))
    return


@app.cell
def _(mo):
    mo.md(r"""
    With one original listener, binary cosine rises from 0.008 to 0.070. That is a substantial improvement, but still far below 0.425 for artists that started with ten or more. Even after expansion, original audience size remains closely related to how much listening we recover.

    ## How many people heard both artists?

    Count each top-ten position shown to a held-out listener. Recount the original pairs with 486 listeners, then check the new recommendations. We use only the 33,656 queries served in both runs. Distinct counts recommended artists, and the median counts shared listeners.
    """)
    return


@app.cell
def _(pl, read):
    read("support").filter(pl.col("group")=="both").sort("method",pl.col("sample").cast(pl.Enum(["pilot","original_rescored","expanded"]))).select(
        "method", "sample", "distinct", "median", (100 * pl.col("single")).alias("One shared (%)"),
        pl.col("listeners").alias("Median audience")
    ).with_columns(pl.selectors.float().round(2))
    return


@app.cell
def _(mo):
    mo.md(r"""
    For binary cosine, the median rises from 9 shared listeners to 40 for the original pairs and 67 for the new lists. Only 0.7% of new positions rely on one person, compared with 91.6% for lift. Popularity returns just 12 distinct artists across all these queries.

    ## How stable are the recommendations?

    Overlap measures the fraction of the top ten shared by two lists. Rank-biased overlap (RBO) gives more weight to early matches. Between folds, compare the same complete list pairs and weight artists equally. Within each fold, compare the pilot and expanded lists once per held-out query artist.
    """)
    return


@app.cell
def _(details, pl, read):
    read("stability").filter(pl.col("group")=="all").join(
        details.filter(pl.col("sample")=="expanded").select("method","valid","common_lists",pl.col("overlap").alias("Within fold")),
        on="method"
    ).select("method","pairs","valid","overlap","overlap_new","rbo","rbo_new","common_lists","Within fold").with_columns(pl.selectors.float().round(3))
    return


@app.cell
def _(mo):
    mo.md(r"""
    Binary cosine's RBO rises from 0.398 to 0.784 on the same 142,924 comparisons. Only 10.5% of the original binary top ten survive within a fold. Two training folds now share 472 of 486 listeners, up from 42 of 56. This measures sensitivity to changing 14 pilot listeners. We cannot infer how well the lists would agree across independent samples.

    ## What changes for individual artists?

    The same four artists from fold 0, plus two newly available queries in canonical ID order. Each recommendation shows shared listeners and total listeners for that artist.
    """)
    return


@app.cell
def _(EXAMPLES, mo, pl, read):
    _examples = read("examples").filter(pl.col("method").is_in(["binary", "counts"]))
    _new = _examples.filter(~pl.col("artist").is_in(EXAMPLES)).sort("query")["artist"].unique(maintain_order=True).head(2).to_list()
    _tables = {}
    for _artist in [*EXAMPLES, *_new]:
        _rows = _examples.filter(pl.col("artist") == _artist).with_columns(
            label=pl.concat_str("method","sample",separator=" "),
            item=pl.format("{} ({}/{})","canonical_name","shared","listeners"),
        ).pivot(on="label", index="rank", values="item").sort("rank")
        _tables[_artist] = mo.ui.table(_rows,selection=None,pagination=False,show_column_summaries=False)
    mo.accordion(_tables)
    return


@app.cell
def _(mo):
    mo.md(r"""
    For Kamasi Washington, binary cosine now puts Herbie Hancock first with 33 shared listeners. Both newly served examples still rely on a single shared listener at every position in their binary top five. Availability alone tells us little about the strength of the relationship.

    **The main benefit is better ranking for artists already in the catalogue.** Binary cosine is a useful reference for recovering listening history. Global popularity's lead leaves open which rankings are most useful for discovering related music.

    The additional profiles come from one social network and include later listening. Some spellings may split an artist across IDs. The same 70 people supply all evaluation histories, so the results describe this expansion and this audience.
    """)
    return


if __name__ == "__main__":
    app.run()
