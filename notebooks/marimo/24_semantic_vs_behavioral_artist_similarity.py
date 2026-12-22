import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import polars as pl

    from sonora.similarity.blind import evaluations_complete
    from sonora.similarity.comparison import METRICS, OUTPUT

    root = Path(mo.cli_args().get("root", str(OUTPUT)))
    complete = evaluations_complete(root)
    return METRICS, complete, mo, pl, root


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Do similar artists sound alike or share listeners?

    We compare BGE-M3 embeddings of cleaned, unweighted Last.fm tags with binary cosine over shared listeners. The frozen catalogue contains one listener's 500 most played artists.

    The pinned snapshots contain 70 detailed histories and 930 artist rankings. Removing the catalogue owner's account leaves **999 listeners**. One play is enough to count. Popularity means the number of distinct listeners in this sample.

    ## Which artists can both methods recommend?
    """)
    return


@app.cell(hide_code=True)
def _(mo, pl, root):
    _issues = pl.read_csv(root / "metadata_review.csv")
    mo.ui.table(
        _issues.select("canonical_name", "status", "listeners").rename(
            {"canonical_name": "Artist", "status": "Tag status", "listeners": "Listeners"}
        ),
        selection=None, pagination=False, show_column_summaries=False,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    All 500 IDs and canonical names agree. Six artists have empty tags and one has an unresolved name mismatch. One of those seven also has no remaining listeners.

    **Shared 493** gives both methods the same candidates. **Frozen 500** lets each method use every artist it can rank within the original catalogue. Neither can recommend the reference artist itself.

    ## How closely do the rankings match the existing judgments?

    All 15 reference artists are available. We score the listener and LLM references separately, averaging artists equally. Recall counts matches among the first five or ten results and divides by five. NDCG@10 weights the ordered judgments from five points to one and discounts lower ranks.

    We keep all five judgments, including unavailable matches. These references helped assess tag representations earlier. They cover only five plausible matches per artist.
    """)
    return


@app.cell(hide_code=True)
def _(complete, mo):
    mo.stop(
        not complete,
        mo.md("**Awaiting both independent evaluations.** Scores and ranked examples remain hidden."),
    )
    ready = complete
    return (ready,)


@app.cell(hide_code=True)
def _(mo, pl, ready, root):
    mo.stop(not ready)
    from sonora.similarity import comparison_report as report

    votes, references, rankings, names = report.load_report(root)
    scores = pl.read_parquet(root / "private" / "by_artist.parquet")
    overall = pl.read_parquet(root / "private" / "overall.parquet")

    def table(frame):
        return mo.ui.table(
            frame, selection=None, pagination=False, show_column_summaries=False
        )

    return names, overall, rankings, references, report, scores, table, votes


@app.cell(hide_code=True)
def _(METRICS, mo, overall, pl, table):
    _scores = overall.with_columns(pl.col(METRICS).round(3))
    mo.vstack([
        table(_scores.filter(pl.col("Catalogue") == "Shared 493").drop("Catalogue")),
        mo.accordion({"Coverage check across the frozen 500": table(
            _scores.filter(pl.col("Catalogue") == "Frozen 500").drop("Catalogue")
        )}),
        mo.md("""
        **Tags recover more reference matches.** In the listener's top tens, tags find 32 of 75 matches and cosine finds 26. The difference in NDCG is small (0.416 versus 0.407). The LLM references give tags a larger lead (0.380 versus 0.313).

        Allowing all 500 candidates leaves every top ten unchanged. Luisa Sobral is unavailable to tags in both sets, as is Travis Scott in the LLM set. Neither enters the corresponding cosine top ten.
        """),
    ])
    return


@app.cell(hide_code=True)
def _(METRICS, mo, pl, references, scores, table):
    _sections = []
    for _label in references:
        _rows = scores.filter(
            (pl.col("Catalogue") == "Shared 493") & (pl.col("Reference set") == _label)
        ).with_columns(
            pl.col("Approach").replace({"BGE-M3 tags": "Tags", "Binary cosine": "Cosine"})
        )
        _frame = _rows.pivot(on="Approach", index="Artist", values=METRICS).sort("Artist")
        _frame = _frame.rename({c: c.replace("_", " ") for c in _frame.columns})
        _sections.extend([mo.md(f"### {_label}"), table(_frame.with_columns(pl.selectors.float().round(3)))])
    mo.vstack([mo.md("## Where does the order matter?"), *_sections])
    return


@app.cell(hide_code=True)
def _(mo, names, rankings, references, report, table):
    _lists = {}
    for _i, _ref in enumerate(references["Listener"]["references"]):
        _expected = [
            mo.md(f"**{label}** " + " · ".join(m["canonical_name"] for m in data["references"][_i]["matches"]))
            for label, data in references.items()
        ]
        _lists[_ref["canonical_name"]] = mo.vstack([
            *_expected, table(report.ranked_lists(_ref["artist_id"], rankings, names, 10))
        ])
    mo.vstack([
        mo.md("""
        **Geese** explains part of the narrow listener NDCG gap. Both methods find two matches. Cosine puts the listener's first two choices, Cameron Winter and Black Country, New Road, first and second. Tags find the fifth and third choices at ranks two and four. NDCG is 0.732 for cosine and 0.187 for tags.

        For **Air**, tags put Boards of Canada second. Cosine misses that first choice and finds only the listener's fifth choice, Massive Attack. NDCG is 0.404 for tags and 0.061 for cosine.

        Expand an artist to compare the two reference rankings with both top tens.
        """),
        mo.accordion(_lists),
    ])
    return


@app.cell(hide_code=True)
def _(mo, rankings, references, report, table):
    mo.vstack([
        mo.md("## Which reference matches does each method find on its own?"),
        table(report.reference_hits(references, rankings)),
        mo.md("""
        Each row counts 75 reference pairs. Cosine finds ten listener matches and seven LLM matches missing from the tag top tens. Tags find 16 unique matches in each set. Keeping the best of both would require deciding which results to displace within ten slots.
        """),
    ])
    return


@app.cell(hide_code=True)
def _(mo, report, table, votes):
    mo.vstack([
        mo.md("""
        ## Which lists did the evaluators prefer?

        Before ranking, we split the remaining 478 artists into quartiles by distinct listeners. Within each, we sampled five artists with different broad genre tags. Both evaluators saw the same anonymous, ordered top fives. Each method appeared as A ten times.

        **Similarity** asks which list sounds closer. **Appeal** asks which list the evaluator would prefer to receive. A tie means equal preference. Insufficient familiarity means the evaluator could not judge.
        """),
        table(report.preferences(votes)),
        mo.md("""
        The listener split evenly on both questions. The same totals hide different decisions. For Nick Cave & the Bad Seeds, the listener chose tags for sound and cosine for appeal. The LLM favored tags on both questions for 15 artists.

        ## How often did the evaluators agree?
        """),
        table(report.agreement(votes)),
        mo.md("""
        Both skipped Chris Mazuera on both questions. Among the remaining 19 artists, they agreed on **10 of 19 (53%)** for each question. Six choices went to opposite methods and three paired a tie with a preference. For appeal, six of the listener's eight cosine wins went to tags for the LLM.
        """),
    ])
    return


@app.cell(hide_code=True)
def _(mo, pl, report, table, votes):
    _summary = report.preferences(votes, by_quartile=True)
    _wide = _summary.with_columns(
        result=pl.concat_str(report.TAGS, report.AUDIENCE, "Tie", report.UNKNOWN, separator=" / "),
        judge=pl.concat_str("Evaluator", "Question", separator=" "),
    ).pivot(index="Quartile", on="judge", values="result")
    _artists = votes.select("Quartile", "Artist", "Listeners", "Shared").unique()
    _groups = _artists.group_by("Quartile").agg(
        pl.format("{} to {}", pl.col("Listeners").min(), pl.col("Listeners").max()).alias("Sample listeners"),
        pl.col("Shared").sum().alias("Shared of 25"),
    )
    mo.vstack([
        mo.md("""
        ## Does audience size matter?

        Each cell shows **tag wins / cosine wins / ties / insufficient familiarity**. The listener ranges cover the five sampled artists in each quartile. Shared counts the same recommended artist anywhere in both top fives for the same query.
        """),
        table(_groups.join(_wide, on="Quartile").sort("Quartile")),
        mo.md("""
        The listener preferred cosine for **eight of ten** middle-quartile recommendations. Tags won seven times in the outer quartiles, with two ties and one abstention. Each quartile has only five artists. Genre mix and list position can also matter. The assignment was balanced overall but varied by quartile.

        The lists shared **15 of 100 recommendations**. Nine pairs had no artist in common, seven shared one and four shared two. The greatest separation occurred in the middle quartiles, with four shared picks out of 50.
        """),
    ])
    return


@app.cell(hide_code=True)
def _(mo, names, pl, rankings, report, table, votes):
    _ids = {name: artist for artist, name in names.items() if artist in rankings[report.TAGS]}
    _summary = votes.with_columns(
        judge=pl.concat_str("Evaluator", "Question", separator=" "),
        Choice=pl.col("Choice").replace({report.TAGS: "Tags", report.AUDIENCE: "Cosine", report.UNKNOWN: "Unsure"}),
    ).pivot(index=["Artist", "Listeners", "Shared"], on="judge", values="Choice").sort("Listeners")
    _pairs = {
        name: table(report.ranked_lists(_ids[name], rankings, names, 5))
        for name in sorted(_summary["Artist"])
    }
    mo.vstack([
        mo.md("""
        ## What did those differences sound like?

        For **Depeche Mode**, both evaluators preferred the tag list on both questions. It opens with New Order and Talk Talk. Cosine starts with David Bowie and Radiohead. Radiohead also leads its list for The Strokes.

        For **ANOHNI**, both chose cosine twice. It includes Perfume Genius and Antony and the Johnsons. Tags start with Radiohead and alt-J. The lists share no artists.

        For **Animal Collective**, the listener chose cosine twice and the LLM chose tags twice. The former includes Yo La Tengo and Boards of Canada, the latter Stereolab and Crumb. The lists again share no artists.
        """),
        table(_summary),
        mo.accordion(_pairs),
        mo.md("""
        ## Is combining them worth testing?

        **Yes.** Tags are the stronger starting point for matching existing judgments. Shared listening recovers some highly ranked choices that tags miss and wins just as often for the listener in the blind comparison. A combined ranking would need to earn its place against both methods at the same list length.

        These judgments cover a small, deliberately varied selection from one familiar catalogue. The audience comes from a single social network. The results describe perceived fit and appeal here. They cannot establish how well either method helps someone discover unfamiliar music.
        """),
    ])
    return


if __name__ == "__main__":
    app.run()
