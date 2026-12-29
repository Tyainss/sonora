import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path

    import marimo as mo
    import polars as pl

    from sonora.similarity import hybrid

    root = Path(mo.cli_args().get("root", str(hybrid.OUTPUT)))

    def read(name):
        return pl.read_parquet(root / f"{name}.parquet")

    def table(frame, digits=3):
        return mo.ui.table(
            frame.with_columns(pl.selectors.float().round(digits)),
            selection=None, pagination=False, show_column_summaries=False,
        )

    scores = read("scores").filter(pl.col("Catalogue") == hybrid.SHARED)
    overall = read("overall")
    retention = read("retention")
    rankings = json.loads((root / "rankings.json").read_bytes())[hybrid.SHARED]
    names = json.loads((root / "names.json").read_bytes())
    return hybrid, mo, names, overall, pl, rankings, read, retention, scores, table


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Can we improve artist similarity by combining tags and listeners?

    Notebook 24 found that tags and shared listening recover different matches. Notebook 25 brought the two methods close on the listener's rankings. Here we combine them using the same 2,500-listener snapshot, excluding the catalogue owner.

    Each of the 15 reference artists has 492 possible neighbours in the shared catalogue. We keep the original five judgments per artist, even when a match has no embedding. The listener and independent LLM rankings are scored separately.

    **Interleaving** alternates between the two lists. Each turn takes the next unseen artist. **Reciprocal rank fusion (RRF)** adds $1/(60+r)$ for each method's rank $r$. **Weighted scores** average the standardized similarities. Both use the complete rankings or scores before selecting ten artists.

    ## How do the scores differ?
    """)
    return


@app.cell(hide_code=True)
def _(hybrid, mo, pl, read, table):
    _raw = read("raw").filter(pl.col("Catalogue") == hybrid.SHARED)
    _stats = _raw.unpivot(index="query", on=["tags","cosine"], variable_name="Method").group_by(
        "query","Method"
    ).agg(
        pl.col("value").median().alias("Median"),
        pl.col("value").top_k(10).min().alias("Rank 10"),
        pl.col("value").max().alias("Highest"),
        pl.col("value").std(ddof=0).alias("SD"),
    )
    mo.vstack([
        table(_stats.group_by("Method").median().drop("query").sort("Method")),
        mo.md(r"""
        Each column shows the median across queries. Cosine varies more widely. Its tenth score ranges from 0.311 for Linda Martini to 0.878 for Sabrina Carpenter. We subtract each query's mean and divide by its standard deviation separately for each method. This gives equal weight to a one-standard-deviation difference in either signal.

        Linda Martini and Helicopter Girl share no listeners. Cosine gives that pair zero for the weighted calculation and omits it from the ranked list.

        ## Which method recovers the most reference matches?

        Recall divides the matches found by five. NDCG@10 gives the five judgments gains from five to one and discounts later positions. Each reference artist contributes equally.
        """),
    ])
    return


@app.cell(hide_code=True)
def _(hybrid, mo, overall, pl, scores, table):
    _totals = scores.group_by("Reference set","Approach").agg(pl.col("Top 5","Top 10").sum())
    _primary = overall.filter(pl.col("Catalogue")==hybrid.SHARED).drop("Catalogue")
    _table = _primary.join(_totals,on=["Reference set","Approach"],maintain_order="left")
    mo.vstack([
        table(_table),
        mo.md("""
        **Weighted scores lead both sets on NDCG@10 and Recall@10.** All four hybrids find 28 listener matches in the first five positions. By ten, weighting finds 45, seven more than RRF or tags-first interleaving. For the LLM, weighting finds 33, three more than RRF.

        The listener's top tens contain 75 possible matches. The same denominator applies to the LLM. Across both sets, the biggest extra gains from weighting come after rank five.
        """),
    ])
    return


@app.cell(hide_code=True)
def _(mo, pl, read, table):
    _rows = read("contrasts")
    _sections = {}
    for _label in _rows["Reference set"].unique(maintain_order=True):
        _sections[_label] = table(_rows.filter(pl.col("Reference set")==_label).drop("Reference set"),4)
    mo.vstack([
        mo.md("""
        ## How consistent are the improvements?

        Wins, ties and losses compare NDCG@10 for each artist. The last two columns give the range of average gains when we omit one artist at a time.
        """),
        mo.accordion(_sections),
        mo.md("""
        Weighting beats tags on 12 of 15 listener queries and cosine on ten. It beats cosine-first interleaving on nine queries in each set. Both weighting and RRF retain their average leads over both interleaving orders after every single omission.

        **The choice between weighting and RRF is closer.** Weighting leads by 0.035 on the listener's rankings. On the LLM rankings it leads by 0.018 despite losing seven queries and winning six. Omitting Kanye West reverses that small lead.
        """),
    ])
    return

@app.cell(hide_code=True)
def _(hybrid, mo, pl, retention, table):
    _methods = hybrid.METHODS[2:]
    _counts = retention.group_by("Reference set","Source").agg(
        pl.len().alias("Available matches"), pl.col(*_methods).count()
    ).sort("Reference set","Source")
    _new = retention.filter(
        pl.col("Source")=="Neither", pl.any_horizontal(pl.col(*_methods).is_not_null())
    ).select("Reference set","Artist","Match",hybrid.RRF,hybrid.WEIGHTED)
    mo.vstack([
        mo.md("""
        ## Which matches survive the combination?

        Each row groups the judgments by whether the two standalone top tens contain them. The hybrid columns count how many of those matches each method retrieves. The last category includes all judgments outside both top tens.
        """),
        table(_counts),
        mo.md("""
        Weighting retains all 17 shared listener matches, 12 of 15 unique to tags and eight of 12 unique to cosine. It also brings in eight matches from outside both lists. RRF recovers seven such matches but keeps only six of the 15 unique to tags. Interleaving can only draw from the two original top tens.

        The numbers below are ranks. A blank means the match is outside the top ten.
        """),
        mo.accordion({"Matches found only by fusion": table(_new.sort("Reference set","Artist","Match"))}),
    ])
    return


@app.cell(hide_code=True)
def _(hybrid, mo, pl, scores, table):
    _sections = {}
    for _label in scores["Reference set"].unique(maintain_order=True):
        _rows = scores.filter(pl.col("Reference set")==_label)
        _wide = _rows.pivot(on="Approach",index="Artist",values="NDCG@10").sort("Artist")
        _sections[_label] = table(_wide.select("Artist",*hybrid.METHODS))
    mo.vstack([
        mo.md("""
        ## Where do the rankings improve or suffer?

        For **Kanye West**, JAY-Z ranks 26th by tags and 19th by cosine. RRF moves him to second and weighting to third. Weighting also retrieves Kid Cudi at ninth and keeps KIDS SEE GHOSTS at sixth. That raises listener NDCG from 0.243 for cosine to 0.631.

        For **Big Thief**, weighting puts Adrianne Lenker and Phoebe Bridgers first and second. It also keeps Sharon Van Etten from tags and Sufjan Stevens from cosine. The LLM instead rewards Alex G, which weighting drops. This is one reason the two reference sets give different answers.

        For **Geese**, the listener's first choice, Cameron Winter, ranks first by cosine but 254th by tags. Both fusion methods drop him. Cosine-first interleaving keeps him first and finds all five matches, reaching 0.880. For IDLES, it also finds all five and reaches 0.990.

        For **Explosions in the Sky**, both fusion methods drop Talk Talk, which cosine had fourth. The listener's NDCG falls from 0.599 to 0.389.
        """),
        mo.accordion(_sections),
    ])
    return


@app.cell(hide_code=True)
def _(hybrid, mo, names, pl, rankings, retention, table):
    _lists = {}
    for _q in rankings[hybrid.TAGS]:
        _name = names[_q]
        _matches = retention.filter(pl.col("Artist")==_name)
        _results = pl.DataFrame({
            "Rank": range(1,11),
            **{method:[names[i] for i in rankings[method][_q]] for method in hybrid.METHODS},
        })
        _lists[_name] = mo.vstack([
            table(_results),
            mo.md("Reference matches in judgment order, with their ranks in each list."),
            table(_matches.drop("Artist","Source")),
        ])
    mo.accordion(_lists)
    return


@app.cell(hide_code=True)
def _(hybrid, mo, overall, pl, read, table):
    _frozen = overall.filter(pl.col("Catalogue")==hybrid.FROZEN).drop("Catalogue")
    mo.vstack([
        mo.md("""
        ## How sensitive is this to the catalogue and duplicate handling?

        The frozen 500 includes six more artists with listening data and one with neither signal. A missing score contributes zero after standardization. The standalone and interleaved lists stay identical. RRF changes three lists and weighting changes one. All changes to mean NDCG are below 0.001.

        At 1,000 listeners, the preliminary cosine-first calculation alternated positions before removing duplicates. Taking the next unseen artist on every turn changes eight lists and gives almost the same listener NDCG. We use the latter rule throughout the 2,500 comparison.
        """),
        mo.accordion({
            "Frozen 500": table(_frozen,4),
            "Notebook 24 check at 1,000 listeners": table(read("verification"),5),
        }),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Which methods are worth testing blindly?

    **Start with weighted scores and use cosine-first interleaving as the simple comparison.** Weighting improves the average across both sets and adds matches beyond the two top tens. Interleaving preserves some strong relationships that weighting drops. RRF is competitive and avoids score normalization.

    The 15 reference artists helped us assess earlier methods. The judgments cover five matches per artist from one familiar catalogue. These results justify a fresh blind comparison, with recommendation appeal assessed separately from musical similarity.
    """)
    return


if __name__ == "__main__":
    app.run()
