import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import polars as pl

    from sonora.similarity.behavioral.population_report import MAIN, METRIC, OUTPUT

    root = Path(mo.cli_args().get("root", str(OUTPUT))) / "analysis"

    def read(name):
        return pl.read_parquet(root / f"{name}.parquet")

    def table(frame, digits=4):
        return mo.ui.table(
            frame.with_columns(pl.selectors.float().round(digits)),
            selection=None, pagination=False, show_column_summaries=False,
        )

    scores = read("scores")
    binary = scores.filter(pl.col("method") == "binary")
    return MAIN, METRIC, binary, mo, pl, read, scores, table


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # How much do more listeners improve artist similarity?

    We keep the 70 detailed histories from notebook 23. In each of five folds, 14 listeners supply the test queries and targets. The other 56 train the rankings alongside every additional profile. A single play counts.

    The same **38,175 queries** appear at every size. Each query artist has at least ten plays and ranks in the listener's top 20%, including ties. We average each listener's results first, then weight listeners equally.

    ## How much listening do the recommendations recover?

    NDCG@10 gives more credit to early matches and weights them by log(1 + plays). Recall@10 measures the fraction of artists heard at least twice that appear in the top ten. Both use the full held-out history. Missing recommendations score zero.

    Popularity ranks by audience size alone. The matched baseline gives each position a random artist with the same listener count as the cosine result. **Above matched** measures the gain over that expectation.
    """)
    return


@app.cell(hide_code=True)
def _(MAIN, METRIC, binary, pl, scores, table):
    _popularity = scores.filter(pl.col("method") == "popularity").select(
        "population", "k", pl.col(METRIC).alias("Popularity")
    )
    _rows = binary.filter(pl.col("population").is_in(MAIN), pl.col("k") == 10)
    table(_rows.join(_popularity, on=["population","k"]).sort("population").select(
        pl.col("population").alias("Listeners"),
        (pl.col("population") - 14).alias("Training"),
        pl.col(METRIC).alias("Cosine"),
        "Popularity",
        pl.col("expected_ndcg_log_listens").alias("Matched"),
        pl.col("delta_ndcg_log_listens").alias("Above matched"),
        (100 * pl.col("recall")).alias("Recall (%)"),
        (100 * pl.col("available")).alias("Available (%)"),
        (100 * pl.col("relevant_coverage")).alias("History covered (%)"),
    ))
    return


@app.cell(hide_code=True)
def _(METRIC, mo, pl, scores, table):
    _rows = scores.filter(pl.col("population") != 1750).select(
        "population","method","k",pl.col(METRIC).alias("NDCG"),
        (100 * pl.col("recall")).alias("Recall (%)"),
    )
    mo.accordion({"Do shorter or longer lists change the result?": table(
        _rows.pivot(on="k",index=["population","method"],values=["NDCG","Recall (%)"]).sort("population","method")
    )})
    return


@app.cell(hide_code=True)
def _(METRIC, binary, mo, pl, read, table):
    _rows = binary.filter(pl.col("k") == 10).sort("population")
    _steps = _rows.select(
        pl.col("population").shift().alias("start"),pl.col("population").alias("end"),
        pl.col("population").diff().alias("Added"),
        pl.col(METRIC).diff().alias("NDCG gain"),
        pl.col("delta_ndcg_log_listens").diff().alias("Above matched gain"),
    ).drop_nulls().with_columns(
        (100 * pl.col("NDCG gain") / pl.col("Added")).alias("Gain per 100"),
        (100 * pl.col("Above matched gain") / pl.col("Added")).alias("Matched gain per 100"),
    )
    mo.vstack([
        mo.md("""
        ## How much does each batch add?

        The 1,750 snapshot splits the last expansion into two equal batches. The gains below are changes in NDCG. The matched column tracks how much the advantage over equally popular picks changes.
        """),
        table(_steps.join(read("steps"), on=["start","end"]).sort("start").rename({
            "new_queries":"New queries","improved":"Improved","declined":"Declined","median":"Median gain"
        })),
    ])
    return


@app.cell(hide_code=True)
def _(METRIC, mo, pl, read, table):
    _rows = read("changes").filter(pl.col("metric") == METRIC).drop("metric").sort("start")
    mo.vstack([
        mo.md("""
        **The gains slow sharply.** The first 750 listeners after 1,000 add 0.0136 NDCG. The next 750 add 0.0040 and serve 84 more queries. Most listeners still improve, but the typical gain falls from 0.0141 to 0.0043.

        The advantage over equally popular picks falls from 0.120 at 500 listeners to 0.101 at 2,500. The matched expectation rises faster than cosine. At ten, cosine narrowly overtakes popularity on recall while popularity retains a large NDCG lead.

        ## Where do the gains come from?

        First add listeners while keeping the preceding catalogue in each fold. Then allow new candidates on queries already served. Finally count the gain from newly served queries. Each contribution uses the same full set of queries per listener.

        **The 1,000 to 2,500 gain comes almost entirely from reranking existing artists.** With the 1,000 catalogue fixed, the gain is 0.01766. New candidates reduce it by 0.00006 and newly served queries add 0.00005. Across the full expansion, 67 of 70 listeners improve.
        """),
        table(_rows.rename({"evidence":"More listeners","catalogue":"New candidates",
                           "new_queries":"New queries","total":"Total"})),
    ])
    return


@app.cell(hide_code=True)
def _(METRIC, mo, pl, read, table):
    _groups = read("groups").filter(pl.col("group") != "all")
    _scores = _groups.pivot(on="population",index=["group","queries"],values=METRIC)
    _scores = _scores.with_columns(
        (pl.col("2500")-pl.col("70")).alias("Total gain"),
        (pl.col("2500")-pl.col("1000")).alias("Latest gain"),
    ).sort(pl.col("group").cast(pl.Enum(["0","1","2-4","5-9","10+"])))
    _support = read("support").join(_groups.select("group","population","available"), on=["group","population"])
    mo.vstack([
        mo.md("""
        ## Which artists benefit most?

        Each query stays in its original training audience group. An artist can belong to different groups across folds. The scores below average listeners equally within each group.

        Shared listeners heard both the query and the recommended artist. The support table counts each position shown, including repeats, and reports the median and the share supported by just one listener.
        """),
        table(_scores),
        mo.accordion({"Coverage and shared listeners by audience group": table(
            _support.with_columns((100*pl.col("single")).alias("Single (%)"),
                                  (100*pl.col("available")).alias("Available (%)"))
            .drop("single","available").sort("population",pl.col("group").cast(pl.Enum(["0","1","2-4","5-9","10+"])))
        )}),
    ])
    return


@app.cell(hide_code=True)
def _(mo, pl, read, table):
    _artists = read("artists").filter(pl.col("listeners") >= 10)
    _examples = {}
    for _start in (70,1000):
        _rows = _artists.filter(pl.col("start")==_start).drop("query","start")
        _examples[f"{_start:,} to 2,500"] = table(pl.concat([_rows.head(5),_rows.tail(5)]))
    mo.vstack([
        mo.md("""
        **Artists with two to four pilot listeners gained the most after 1,000.** Their NDCG rose from 0.170 to 0.205. For artists with ten or more, it rose from 0.438 to 0.447. The largest gain across the whole expansion came from the five-to-nine group, up 0.192.

        Among the 634 artists queried by at least ten held-out listeners, **Labrinth** gained the most since 1,000, rising from 0.601 to 0.689 across 12 listeners. **Brandy** fell from 0.642 to 0.546 across ten despite more than doubling in audience.

        The tables show the five largest gains and losses. Support is the mean number of training listeners for the query across those observations. Each artist's score averages only the listeners who queried it.
        """),
        mo.accordion(_examples),
    ])
    return

@app.cell(hide_code=True)
def _(mo, pl, read, table):
    _overall = read("overall")
    _primary = _overall.filter(pl.col("Catalogue") == "Shared 493")
    _secondary = _overall.filter(pl.col("Catalogue") == "Frozen 500")
    mo.vstack([
        mo.md("""
        ## How does shared listening compare with tag similarity?

        Notebook 24 asks a different question. We compare rankings with five ordered musical matches for each of 15 artists. Both reference sets stay fixed. Recall divides the number of matches by five. NDCG gives the reference matches gains from five to one and discounts lower positions.

        We exclude the catalogue owner, leaving 999 and 2,499 listeners. Both methods rank the original 493 shared candidates. BGE-M3 uses the same cleaned, unweighted tags throughout. The coverage check allows each method to use all available artists in the frozen 500.
        """),
        table(_primary.drop("Catalogue")),
        mo.accordion({"Frozen 500 and coverage": mo.vstack([table(read("coverage")),table(_secondary.drop("Catalogue"))])}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Cosine closes most of the gap on the listener's rankings.** It finds 29 of 75 matches in the top ten, up from 26. Tags find 32. The NDCG gap shrinks from 0.009 to 0.002. Against the LLM rankings, cosine gains three matches too, but the gap is still 0.045.

    Both catalogues give the same scores. The extra listeners leave coverage at 499 artists for cosine and 493 for tags.
    """)
    return


@app.cell(hide_code=True)
def _(mo, pl, read, table):
    _scores = read("reference").filter(pl.col("Catalogue")=="Shared 493")
    _sections = {}
    for _label in _scores["Reference set"].unique(maintain_order=True):
        _rows = _scores.filter(pl.col("Reference set")==_label).with_columns(
            Method=pl.when(pl.col("Approach")=="BGE-M3 tags").then(pl.lit("Tags"))
            .otherwise(pl.col("population").cast(pl.String))
        ).unique(subset=["Artist","Method"], maintain_order=True)
        _wide = _rows.pivot(on="Method",index="Artist",values=["Recall@5","Recall@10","NDCG@10"])
        _sections[_label] = table(_wide.sort("Artist"),3)
    mo.vstack([
        mo.accordion(_sections),
        mo.md("""
        ## Which reference matches changed rank?

        For IDLES, Squid enters at sixth and Parquet Courts rises from fourth to second. For Geese, black midi enters at fourth. For Sabrina Carpenter, Olivia Rodrigo drops from first to third even as Taylor Swift moves up from ninth to sixth.

        A blank means the match was outside the top ten. No previously retrieved reference match drops out in either set.
        """),
        table(read("moves").sort("Reference set","Artist","Match")),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Is another expansion worth it?

    **Pause broad acquisition at 2,500.** Another 750 profiles from this network would need to justify the cost against a small recent gain. The last batch improved many listeners' scores, but the advantage over equally popular picks narrowed. We can now serve 37,673 of 38,175 queries.

    The remaining 502 queries span 46 held-out listeners. Each lacks a training listener in its fold. For the artists with no pilot audience, availability rose from 85.2% to 90.3% after 1,000, but NDCG reached only 0.073. This is where more targeted data could help.

    These are nested snapshots from one social network. The rankings include later listening than the detailed histories. Five folds reuse most training profiles, and the same 70 people supply all targets. This measures recovery of familiar artists. The 15 reference artists also come from a familiar catalogue, and their judgments helped assess semantic variants earlier.
    """)
    return


if __name__ == "__main__":
    app.run()
