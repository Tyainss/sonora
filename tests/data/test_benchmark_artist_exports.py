import json
from pathlib import Path
from random import Random
from uuid import uuid4

import polars as pl
import pytest
import requests
from lastfm_export.clients.lastfm import LastFMClient
from lastfm_export.errors import HttpRequestError

from sonora.data import acquire_lastfm as storage
from sonora.data.artist_export_analysis import (
    _artist_counts,
    _history,
    compare_artists,
    compare_history,
)
from sonora.data.benchmark_artist_exports import (
    ArtistBenchmarkHttp,
    AttemptLimitReached,
    _synthetic_sizes,
    benchmark_user,
    project_costs,
    run_offline,
)
from sonora.data.paths import DataPaths


def page(number, artists, total, pages=1):
    return {
        "topartists": {
            "@attr": {"page": number, "totalPages": pages, "total": total},
            "artist": [
                {"name": name, "playcount": str(n), "@attr": {"rank": str(rank)}}
                for name, n, rank in artists
            ],
        }
    }


@pytest.fixture
def client(tmp_path, monkeypatch):
    def make(responses, attempts=120):
        def request(session, method, url, **kwargs):
            params = kwargs["params"]
            assert params["period"] == "overall" and params["limit"] == 500
            assert params["method"] == "user.getTopArtists"
            status, payload = responses.pop(0)
            response = requests.Response()
            response.status_code = status
            response._content = json.dumps(payload).encode()
            return response

        monkeypatch.setattr(requests.Session, "request", request)
        monkeypatch.setattr("lastfm_export.clients.http.time.sleep", lambda _: None)
        return LastFMClient(
            api_key="private-key",
            username="private-name",
            user_agent="test",
            http=ArtistBenchmarkHttp(
                log=tmp_path / "requests.ndjson", attempts=attempts
            ),
        )

    return make


def test_retries_metadata_and_equivalent_files(tmp_path, client):
    first = page(1, [("A", 9, 1), ("B", 2, 2)], 3, 2)
    last = page(2, [("C", 1, 3)], 3, 2)
    out = tmp_path / "one"
    report = benchmark_user(client([(503, {}), (200, first), (200, last)]), out=out)
    assert report["status"] == "collected"
    assert (report["records"], report["plays"]) == (3, 12)
    assert (report["wire_requests"], report["retry_requests"]) == (3, 1)
    assert [p["rows"] for p in report["pages"]] == [2, 1]
    assert report["pages"][-1]["total"] == 3
    assert report["bytes"] == {
        p.name: p.stat().st_size for p in out.iterdir() if p.suffix != ".json"
    }
    assert (
        pl.read_parquet(out / "artists.parquet").to_dicts()
        == pl.read_ndjson(out / "normalized.ndjson").to_dicts()
    )
    assert (
        json.loads((out / "raw.ndjson").read_bytes().splitlines()[0])["raw"]
        == first["topartists"]["artist"][0]
    )
    for path in [tmp_path / "requests.ndjson", out / "report.json"]:
        assert "private-" not in path.read_text()
    with pytest.raises(FileExistsError):
        benchmark_user(client([]), out=out)


@pytest.mark.parametrize(
    "second",
    [
        page(2, [], 2, 2),
        page(2, [("A", 3, 1)], 2, 2),
        page(2, [("B", 1, 2)], 3, 2),
        {"error": 6, "message": "private-key"},
    ],
)
def test_failed_pagination_never_publishes_partial_rows(tmp_path, client, second):
    out = tmp_path / "one"
    with pytest.raises(HttpRequestError):
        benchmark_user(
            client([(200, page(1, [("A", 3, 1)], 2, 2)), (200, second)]), out=out
        )
    assert list(out.iterdir()) == [out / "report.json"]
    report = json.loads((out / "report.json").read_text())
    assert report["status"] == "failed"
    assert report["wire_requests"] == 2


def test_limit_counts_retries_across_users(tmp_path, client):
    c = client([(200, page(1, [], 0)), (503, {})], attempts=2)
    assert benchmark_user(c, out=tmp_path / "one")["records"] == 0
    with pytest.raises(AttemptLimitReached):
        benchmark_user(c, out=tmp_path / "two")
    assert len((tmp_path / "requests.ndjson").read_text().splitlines()) == 2
    assert json.loads((tmp_path / "two/report.json").read_bytes())["wire_requests"] == 1


def test_partial_overlap_with_matching_total_is_flagged(tmp_path, client):
    one = page(1, [("A", 5, 1), ("B", 3, 2)], 4, 2)
    two = page(2, [("B", 3, 3), ("C", 1, 4)], 4, 2)
    report = benchmark_user(client([(200, one), (200, two)]), out=tmp_path / "one")
    assert report["status"] == "review"
    assert report["duplicate_names"] == 1


def counts(rows):
    return pl.DataFrame(rows, schema=["artist_name", "playcount", "mbid"], orient="row")


def test_consistent_but_truncated_export_and_rare_coverage(tmp_path, client):
    out = tmp_path / "one"
    benchmark_user(client([(200, page(1, [("A", 100, 1)], 1))]), out=out)
    result = compare_artists(
        counts([("A", 100, None), ("B", 1, None)]),
        pl.read_parquet(out / "artists.parquet"),
    )
    assert result["missing_artists"] == 1
    assert result["coverage"]["1"] == {"artists": 1, "found": 0, "exact": 0}
    assert result["coverage"]["10+"]["exact"] == 1


def test_name_changes_aliases_mbid_conflicts_and_offsetting_differences():
    old = counts([("A", 3, "id1"), ("a", 2, None), ("B", 1, None)])
    new = counts([("A", 5, "id2"), ("C", 1, None)])
    exact = compare_artists(old, new)
    assert exact["missing_artists"] == 2 and exact["changed_shared"] == 1
    canonical = compare_artists(old, new, {"a": "C", "A": "C"})
    assert canonical["reference_plays"] == canonical["exported_plays"]
    assert canonical["absolute_play_difference"] == 2
    assert canonical["additional_artists"] == canonical["missing_artists"] == 1
    assert canonical["coverage"]["5-9"]["exact"] == 1
    assert canonical["conflicting_mbids"] == canonical["comparable_mbids"] == 1
    assert canonical["reference_plays_without_mbid"] == 3


def test_counts_use_full_history_and_include_query(tmp_path):
    (tmp_path / "run.json").write_text(
        json.dumps({"manifest_sha256": "abc", "query_min": 10, "recall_min": 2})
    )
    pl.DataFrame(
        {
            "user_id": ["a", "a", "a"],
            "view": ["full", "full", "available"],
            "targets": [10, 10, 5],
            "repeat_targets": [6, 6, 4],
        }
    ).write_parquet(tmp_path / "query_metrics.parquet")
    assert _artist_counts(tmp_path, "abc") == {"a": (11, 4)}
    with pytest.raises(ValueError, match="evaluation"):
        _artist_counts(tmp_path, "xyz")


def test_project_user_costs_separately_and_preserve_sources(tmp_path):
    sizes = _synthetic_sizes(10, 5, Random(42))
    assert sizes == _synthetic_sizes(10, 5, Random(42))
    assert sizes["synthetic_raw_bytes"] > sizes["synthetic_normalized_bytes"]
    profiles = pl.DataFrame(
        [
            dict(
                sizes,
                user_id=str(n),
                artists=n,
                estimated_pages=(n + 499) // 500,
                raw_bytes=n,
                original_pages=n,
            )
            for n in (1, 500, 501, 999)
        ]
    )
    table = project_costs(profiles)
    assert table.height == 10
    assert table["ranking_requests"][0] == 150
    assert table["ranking_requests"][-1] == 20000
    with pytest.raises(FileExistsError):
        run_offline(tmp_path, tmp_path)
    with pytest.raises(ValueError, match="outside"):
        run_offline(tmp_path, Path("data/multi_user/pilot_snapshot"))


def test_undated_plays_are_separate_and_track_ids_never_match_artists():
    clean = pl.DataFrame(
        {
            "user_id": ["u", "u", "other"],
            "artist_name": ["Artist", "Artist", "Artist"],
            "artist_mbid": ["id", "id", "another"],
        }
    )
    undated = pl.DataFrame(
        {"user_id": ["u"], "artist_name": ["alias"], "mbid": ["track"]}
    )
    result = compare_history(
        "u",
        clean,
        undated,
        counts([("Artist", 3, "id")]),
        {"Artist": "1", "alias": "1"},
    )
    assert result["dated"]["canonical"]["reference_plays"] == 2
    with_extra = result["including_undated"]
    assert with_extra["observed"]["missing_artists"] == 1
    assert with_extra["canonical"]["absolute_play_difference"] == 0
    assert with_extra["canonical"]["ambiguous_mbids"] == 0
    assert with_extra["canonical"]["reference_plays_without_mbid"] == 1


def test_history_costs_follow_sync_parent_and_verify_manifest(tmp_path):
    paths = DataPaths(tmp_path)
    directory = storage._user_directory("user", paths)
    parent, current = [
        storage._generation_directory(directory, str(uuid4())) for _ in range(2)
    ]
    parent.mkdir(parents=True)
    (current / "chunks").mkdir(parents=True)
    chunk = current / "chunks" / "123.ndjson"
    chunk.write_bytes(b"012345")
    original = {
        "user_id": "id",
        "state": "completed",
        "generation_id": parent.name,
        "created_at": "2026-01-01T00:00:00+00:00",
        "completed_at": "2026-01-01T00:01:00+00:00",
        "plan": {"scope": "full", "from_unix": 1, "to_unix": 10},
        "record_count": 1,
        "windows": [{"report": {"page_count": 3}}],
        "rejected_windows": [],
    }
    (parent / "manifest.json").write_text(json.dumps(original))
    synced = {
        **original,
        "operation": "sync",
        "base_generation_id": parent.name,
        "generation_id": current.name,
        "created_at": "2026-01-02T00:00:00+00:00",
        "completed_at": "2026-01-02T00:00:01+00:00",
        "record_count": 2,
        "windows": [
            {
                "from_unix": 1,
                "to_unix": 10,
                "record_count": 2,
                "file": chunk.name,
                "min_timestamp_unix": 2,
                "max_timestamp_unix": 9,
                "software": {"lastfm_export_version": "0.6.2"},
            }
        ],
    }
    path = current / "manifest.json"
    path.write_text(json.dumps(synced))
    source = {
        "username": "user",
        "user_id": "id",
        "record_count": 2,
        "undated_record_count": 0,
        "generation_id": current.name,
        "manifest_sha256": storage._sha256(path),
    }
    row = _history(source, paths, 0)
    assert row["elapsed_seconds"] == 60
    assert row["original_pages"] == 3
    assert row["raw_bytes"] == 6 and row["dated"] == 2
    path.write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        _history(source, paths, 0)
