import json

import polars as pl
import pytest
import requests
from lastfm_export.errors import HttpRequestError

from sonora.data import acquire_artist_rankings as ac
from sonora.data import acquire_lastfm as storage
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

    def run(*responses):
        replies.extend(responses)
        return ac.acquire(
            paths=paths,
            api_key="test-key",
            max_attempts=len(responses),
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


def test_sustained_server_error_stops_and_resumes(setup):
    paths, calls, run = setup
    with pytest.raises(HttpRequestError):
        run((200, page(["A"], total=2)), *[(500, {})] * 5)
    summary = storage._read_json(
        next(paths.raw_artist_rankings.glob("runs/*/summary.json"))
    )
    assert summary["http_status"] == 500
    assert summary["status"] == "interrupted" and summary["attempts"] == 6
    assert not list(paths.raw_artist_rankings.glob("users/*/manifest.json"))
    assert run((200, page(["A"])))["outcomes"] == {"complete": 1}
    assert calls[-1] == calls[0]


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
