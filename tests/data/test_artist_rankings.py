import json
from uuid import uuid4

import polars as pl
import pytest
import requests
from lastfm_export.errors import HttpRequestError

from sonora.data import acquire_artist_rankings as ac
from sonora.data import acquire_lastfm as storage
from sonora.data import curate_artist_rankings as cu
from sonora.data.locking import writer_lock
from sonora.data.paths import DataPaths


def page(names, number=1, total=None):
    return {
        "topartists": {
            "@attr": {
                "page": number,
                "totalPages": 2 if total else 1,
                "total": total or len(names),
            },
            "artist": [
                {"name": name, "playcount": "1", "@attr": {"rank": i}}
                for i, name in enumerate(names, number)
            ],
        }
    }


@pytest.fixture
def setup(tmp_path, monkeypatch):
    paths = DataPaths(tmp_path)
    paths.raw_lastfm_dir.mkdir(parents=True)
    users = {
        k: {"username": k, "entered": k == "pilot", "extracted": k == "pilot"}
        for k in ("a", "b", "pilot", "c", "d")
    }
    storage._atomic_json(
        paths.raw_lastfm_dir / "discovery.json", {"schema_version": 1, "users": users}
    )
    replies = []
    calls = []

    def request(session, method, url, **kwargs):
        params = kwargs["params"]
        assert (
            params["period"] == "overall"
            and params["limit"] in (ac.PAGE_SIZE, 6)
            and not kwargs["allow_redirects"]
        )
        calls.append((params["user"], params["page"]))
        status, payload = replies.pop(0)
        response = requests.Response()
        response.status_code = status
        response._content = json.dumps(payload).encode()
        return response

    monkeypatch.setattr(requests.Session, "request", request)
    monkeypatch.setattr("lastfm_export.clients.http.time.sleep", lambda _: None)

    def run(*responses, retry_deferred=False):
        replies.extend(responses)
        return ac.acquire(
            paths=paths,
            api_key="test-key",
            max_attempts=len(responses),
            retry_deferred=retry_deferred,
            notify=lambda _: None,
        )

    return paths, calls, run


def test_budget_resume_and_rejection(setup):
    paths, calls, run = setup
    first = (200, page(["A"], total=2))
    r = run((503, {}), first)
    assert r["attempts"] == 2 and not r["outcomes"]
    assert not list(paths.raw_artist_rankings.glob("users/*/manifest.json"))
    r = run(
        first,
        (200, page(["B"], 2, 2)),
        (200, page([])),
        (200, {"error": 17, "message": "private"}),
        (200, page(["x", "x"])),
    )
    assert calls[:4] == [("c", 1), ("c", 1), ("c", 1), ("c", 2)]
    assert r["outcomes"] == {"complete": 1, "empty": 1, "unavailable": 1, "review": 1}
    assert run((200, {}))["attempts"] == 0
    assert all(
        "test-key" not in p.read_text()
        for p in paths.raw_artist_rankings.glob("runs/*/*")
    )


def test_global_error_and_lock(setup):
    paths, calls, run = setup
    with pytest.raises(HttpRequestError):
        run((200, {"error": 10, "message": "Invalid API key"}))
    with (
        writer_lock(paths.raw_artist_rankings / ".writer.lock"),
        pytest.raises(FileExistsError),
    ):
        run((200, {}))
    assert len(calls) == 1


def test_defer_and_retry_separately(setup):
    paths, calls, run = setup
    ok = (200, page(["A"]))
    result = run((200, page(["A"], total=2)), *[(500, {"error": 8})] * 5, ok)
    assert result["outcomes"] == {"deferred": 1, "complete": 1}
    assert result["attempts"] == 7 and calls[-1] == ("b", 1)
    directory = ac._directory(paths, "c")
    assert not (directory / "manifest.json").exists()
    deferred = storage._read_json(directory / "deferred.json")
    assert deferred["failed_page"] == 2 and deferred["attempts"] == 6
    run(ok)
    assert calls[-1] == ("d", 1)
    run(ok, retry_deferred=True)
    assert calls[-1] == ("c", 1)
    assert (
        storage._read_json(directory / "manifest.json")["user_id"]
        == deferred["user_id"]
    )
    assert run(ok, retry_deferred=True)["attempts"] == 0


@pytest.mark.parametrize(
    "failure,attempts",
    [
        ((500, {}), 10),
        ((503, {}), 5),
        ((429, {}), 5),
        ((500, {"error": 29}), 5),
        ((500, {"error": 11}), 5),
    ],
)
def test_outage_and_rate_limits_stop_collection(setup, failure, attempts):
    paths, calls, run = setup
    with pytest.raises(HttpRequestError):
        run(*[failure] * attempts)
    summary = storage._read_json(
        next(paths.raw_artist_rankings.glob("runs/*/summary.json"))
    )
    assert summary["status"] == "interrupted" and len(calls) == attempts
    assert summary["outcomes"].get("deferred", 0) == int(attempts == 10)
    assert not list(paths.raw_artist_rankings.glob("users/*/manifest.json"))


def test_repeated_name_with_distinct_counts_stays_under_review(setup):
    paths, _, run = setup
    payload = page(["A", "A"])
    rows = payload["topartists"]["artist"]
    rows[0]["playcount"] = "8"
    for row in rows:
        row["mbid"] = "same"
    assert run((200, payload))["outcomes"] == {"review": 1}
    frame = pl.read_parquet(ac._directory(paths, "c") / "artists.parquet")
    assert frame["playcount"].to_list() == [8, 1]


def test_unresolved_pagination_cannot_publish(setup):
    paths, _, run = setup
    result = run((200, page(["A"], total=2)), (200, page(["A"], 2, 2)))
    assert result["outcomes"] == {"review": 1}
    directory = ac._directory(paths, "c")
    assert "Repeated entry" in storage._read_json(directory / "manifest.json")["issue"]
    assert not (directory / "artists.parquet").exists()


def test_recovery_budget(setup, monkeypatch):
    paths, calls, run = setup
    monkeypatch.setattr(ac, "PAGE_SIZE", 4)

    def block(names, number, size):
        rows = page(names)["topartists"]["artist"]
        for row in rows[:6]:
            row["playcount"] = "2"
        attrs = {"page": number, "totalPages": 12 // size, "total": 12, "perPage": size}
        return 200, {
            "topartists": {
                "@attr": attrs,
                "artist": rows[(number - 1) * size : number * size],
            }
        }

    initial = [block("ABCDEFKLIJKL", i, 4) for i in range(1, 4)]
    assert not run(*initial)["outcomes"]
    assert len(calls) == 3
    assert run(*initial, block("ABCDEFGHIJKL", 2, 6))["outcomes"] == {"recovered": 1}
    assert len(calls) == 7
    assert pl.read_parquet(ac._directory(paths, "c") / "artists.parquet")[
        "artist_name"
    ].to_list() == list("ABCDEFGHIJKL")


def test_publication(setup, monkeypatch):
    paths, _, run = setup
    directory = paths.data_dir / "detailed"
    detailed = cu.MultiUserDataset(directory, {"sources": []})
    detailed.paths.curated_dir.mkdir(parents=True)
    storage._atomic_json(directory / "manifest.json", detailed.manifest)
    monkeypatch.setattr(cu, "read_multi_user_dataset", lambda **kwargs: detailed)
    artist = str(uuid4())
    pl.DataFrame({"artist_id": [artist], "canonical_name": ["A"]}).write_parquet(
        detailed.paths.curated_artists
    )
    pl.DataFrame(
        {"observed_artist_name": ["A", "Alias"], "artist_id": [artist, artist]}
    ).write_parquet(detailed.paths.curated_artist_aliases)
    run((200, page(["A", "Alias", "New"])))

    def build():
        return cu.build_artist_rankings(paths=paths)

    one = build()
    assert one.directory == build().directory
    pairs = pl.read_parquet(one.paths.curated_user_artists)
    assert dict(pairs.select("artist_id", "listens").iter_rows())[artist] == 2
    new_id = pairs.filter(pl.col("listens") == 1)["artist_id"].item()
    run((200, page(["New"])))
    with monkeypatch.context() as patch:
        patch.setattr(
            pl.DataFrame, "write_parquet", lambda *a: (_ for _ in ()).throw(OSError())
        )
        with pytest.raises(OSError):
            build()
    assert cu.read_artist_rankings(paths=paths).directory == one.directory
    two = build()
    assert (
        pl.read_parquet(two.paths.curated_user_artists)
        .filter(pl.col("artist_id") == new_id)
        .height
        == 2
    )
    # A later detailed build cannot silently replace an assigned artist ID.
    existing = pl.read_parquet(detailed.paths.curated_artist_aliases)
    existing.vstack(
        pl.DataFrame({"observed_artist_name": ["New"], "artist_id": [artist]})
    ).write_parquet(detailed.paths.curated_artist_aliases)
    storage._atomic_json(directory / "manifest.json", {"changed": True})
    with pytest.raises(ValueError, match="map once"):
        build()
    assert cu.read_artist_rankings(paths=paths).directory == two.directory
    existing.write_parquet(detailed.paths.curated_artist_aliases)
    detailed.manifest["sources"] = [{"username": "C", "user_id": "pilot"}]
    with pytest.raises(ValueError, match="Conflicting"):
        build()
    detailed.manifest["sources"] = []
    (ac._directory(paths, "c") / "artists.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        build()
