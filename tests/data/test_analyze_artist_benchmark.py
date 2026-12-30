import polars as pl

from sonora.data.analyze_artist_benchmark import (
    check_pagination,
    interactions,
    projections,
)


def test_tied_pages_can_change_names_without_changing_totals():
    first = pl.DataFrame({"artist_name": ["A", "B", "B"], "playcount": [3, 1, 1]})
    second = first.with_columns(artist_name=pl.Series(["A", "B", "C"]))
    result = check_pagination(first, second, {"A", "B", "C"})
    assert result["original"]["plays"] == result["repeat"]["plays"] == 5
    assert result["original"]["repeated_singles"] == 1
    assert result["recovered_known_names"] == 1
    assert result["lost_known_names"] == 0


def test_frozen_aliases_preserve_volume_without_merging_unmapped_names():
    data = pl.DataFrame(
        {"artist_name": ["A", "a", "B", "C"], "playcount": [3, 2, 1, 1]}
    )
    pairs = interactions("user", data, {"A": "B", "a": "B"})
    assert pairs["artist_id"].n_unique() == 3
    assert pairs["listens"].to_list() == [5, 1, 1]


def test_measured_costs_round_each_library_and_include_retry_rate():
    profiles = pl.DataFrame({"user_id": ["u", "v"], "artists": [500, 501]})
    measured = pl.DataFrame(
        {
            "records": [1001],
            "artists": [1001],
            "wire_requests": [4],
            "logical_requests": [3],
            "collection_seconds": [8.0],
            "page_size": [500],
            "raw_bytes": [10010],
            "normalized_bytes": [5005],
            "ranking_bytes": [2002],
            "pair_bytes": [1001],
        }
    )
    row = projections(profiles, measured).row(0, named=True)
    assert row["requests"] == 200
    assert row["hours"] == 400 / 3600
    assert row["raw_bytes"] == 500500
