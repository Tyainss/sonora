import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from lastfm_export.errors import HttpRequestError, LastFMRecentTracksAccessError
from lastfm_export.models import LastFMUser, UserTopArtist

from sonora.data import acquire_lastfm as storage
from sonora.data.discover_lastfm import _fetch_connections, discover_users
from sonora.data.locking import writer_lock
from sonora.data.paths import DataPaths


def artists(prefix, count=20):
    return [f"{prefix}{index}" for index in range(count)]


@pytest.mark.parametrize("persistent", [False, True])
def test_connections_retry_discards_partial_results_and_is_bounded(
    monkeypatch, persistent
):
    calls = []
    sleeps = []

    def friends():
        calls.append(1)
        yield LastFMUser("A")
        if persistent or len(calls) < 3:
            raise HttpRequestError(
                "GET",
                "",
                message="Invalid user.getFriends response: Record count differs from the reported total",
            )
        yield LastFMUser("B")

    client = SimpleNamespace(username="u", iter_user_friends=friends)
    monkeypatch.setattr("sonora.data.discover_lastfm.time.sleep", sleeps.append)
    if persistent:
        with pytest.raises(HttpRequestError):
            _fetch_connections(client, lambda _: None)
    else:
        assert [u.username for u in _fetch_connections(client, lambda _: None)] == [
            "A",
            "B",
        ]
    assert len(calls) == 3
    assert sleeps == [2, 4]


def test_connections_does_not_retry_invalid_credentials():
    def friends():
        raise HttpRequestError("GET", "", fatal=True, provider_code=10)

    with pytest.raises(HttpRequestError):
        _fetch_connections(
            SimpleNamespace(username="u", iter_user_friends=friends),
            lambda _: pytest.fail("Must not retry credentials"),
        )


class Network:
    def __init__(self, monkeypatch, tmp_path):
        self.paths = DataPaths(tmp_path / "data")
        self.artists = {}
        self.friends = {}
        self.collected = {}
        self.top_calls = []
        self.friend_calls = []
        self.extract_calls = []
        self.fail_extract = set()
        self.fail_top = set()
        self.fail_friends = set()
        self.real_acquire = storage.acquire_user_history
        self.real_iter_completed = storage.iter_completed_users
        monkeypatch.setattr(
            storage, "iter_completed_users", lambda **_: iter(self.collected.values())
        )
        monkeypatch.setattr(storage, "acquire_user_history", self.extract)

    def add_collected(self, username):
        key = username.casefold()
        snapshot = SimpleNamespace(manifest={"username": username}, user_id=f"id-{key}")
        self.collected[key] = snapshot
        return snapshot

    def extract(self, *, lastfm, paths, cutoff, notify):
        key = lastfm.username.casefold()
        self.extract_calls.append(key)
        assert paths == self.paths
        assert cutoff == datetime(2024, 3, 1, tzinfo=UTC)
        if key in self.fail_extract:
            raise OSError("interrupted")
        return self.add_collected(lastfm.username)

    def client(self, username):
        key = username.casefold()

        def top(**kwargs):
            self.top_calls.append(key)
            assert kwargs == {"period": "overall", "page_size": 20}
            if key in self.fail_top:
                raise RuntimeError("top artists unavailable")
            for rank, name in enumerate(self.artists.get(key, artists(key)), 1):
                yield UserTopArtist(name, 100, rank=rank)

        def friends():
            self.friend_calls.append(key)
            for name in self.friends.get(key, []):
                yield LastFMUser(name)
            if key in self.fail_friends:
                raise RuntimeError("friends unavailable")

        return SimpleNamespace(
            username=username, iter_user_top_artists=top, iter_user_friends=friends
        )

    def run(self, **kwargs):
        return discover_users(
            client_for_user=self.client,
            seeds=kwargs.pop("seeds", ["root"]),
            paths=self.paths,
            cutoff=kwargs.pop("cutoff", datetime(2024, 3, 1, tzinfo=UTC)),
            **kwargs,
        )

    def saved(self):
        return json.loads((self.paths.raw_lastfm_dir / "discovery.json").read_text())


@pytest.fixture
def network(monkeypatch, tmp_path):
    return Network(monkeypatch, tmp_path)


def test_discovery_messages_explain_decisions_and_completed_user_count(network):
    network.friends = {"root": ["bad", "good"]}
    network.artists["bad"] = artists("root")
    messages = []
    network.run(max_users=3, notify=messages.append)
    assert "[root] Accepted" in messages
    assert "[bad] Rejected: local overlap 20/20 artists" in messages
    assert any("[good] Discovery progress: 2/3 users complete" == m for m in messages)
    assert "[root] Found 2 following accounts" in messages


def test_persistent_connection_inconsistency_keeps_history_and_explores_other_branches(
    network, monkeypatch
):
    network.friends = {"root": ["bad", "good"]}
    original = network.client
    attempts = []

    def clients(username):
        client = original(username)
        if username == "bad":

            def inconsistent():
                attempts.append(1)
                yield LastFMUser("partial-result")
                raise HttpRequestError(
                    "GET",
                    "",
                    message="Invalid user.getFriends response: Record count differs from the reported total",
                )

            client.iter_user_friends = inconsistent
        return client

    network.client = clients
    monkeypatch.setattr("sonora.data.discover_lastfm.time.sleep", lambda _: None)
    state = network.run(max_users=4)
    assert state["status"] == "exhausted"
    assert state["collected_users"] == 3
    assert state["users"]["bad"]["extracted"]
    assert state["users"]["bad"]["connections_status"] == "unavailable"
    assert (
        state["users"]["bad"]["connections_unavailable_reason"]
        == "inconsistent_pagination"
    )
    assert state["users"]["good"]["extracted"]
    assert "partial-result" not in state["users"]
    assert len(attempts) == 3


def test_empty_dataset_bootstraps_seed_and_stops_before_fetching_connections(network):
    state = network.run(max_users=1)
    assert state["status"] == "target_reached"
    assert state["collected_users"] == 1
    assert network.extract_calls == ["root"]
    assert network.friend_calls == []
    assert state["users"]["root"]["similar_user_share"] == 0
    network.run(max_users=1)
    assert network.extract_calls == ["root"]
    assert network.top_calls == ["root"]


@pytest.mark.parametrize("phase", ["top_artists", "extract_history", "connections"])
def test_profile_failures_backtrack_and_preserve_completed_users(
    network, monkeypatch, phase
):
    network.friends = {"root": ["bad", "good"]}
    client = network.client

    def fail(**kwargs):
        raise HttpRequestError("GET", "", status_code=404, provider_code=6)

    def clients(username):
        result = client(username)
        if username == "bad":
            if phase == "top_artists":
                result.iter_user_top_artists = fail
            if phase == "connections":
                result.iter_user_friends = fail
        return result

    network.client = clients
    if phase == "extract_history":
        extract = network.extract

        def guarded(**kwargs):
            if kwargs["lastfm"].username == "bad":
                raise LastFMRecentTracksAccessError("private history")
            return extract(**kwargs)

        monkeypatch.setattr(storage, "acquire_user_history", guarded)
    state = network.run(max_users=4)
    assert state["status"] == "exhausted"
    assert state["users"]["good"]["extracted"]
    bad = state["users"]["bad"]
    assert bad["last_error"]["operation"] == phase
    if phase == "connections":
        assert bad["connections_status"] == "unavailable"
        assert bad["extracted"]
        assert state["collected_users"] == 3
    else:
        assert not bad["extracted"]
        assert state["collected_users"] == 2
    if phase == "extract_history":
        assert bad["decision"] == "accepted"


@pytest.mark.parametrize("interrupted", [False, True])
def test_campaign_records_failure_and_resumes_without_exposing_error_text(
    network, interrupted
):
    original = network.client

    def clients(username):
        result = original(username)

        def fail(**kwargs):
            if interrupted:
                raise KeyboardInterrupt()
            raise HttpRequestError(
                "GET", "", provider_code=10, fatal=True, message="private-api-key"
            )

        result.iter_user_top_artists = fail
        return result

    network.client = clients
    with pytest.raises((HttpRequestError, KeyboardInterrupt)):
        network.run(max_users=1)
    saved = network.saved()
    assert saved["status"] == ("interrupted" if interrupted else "failed")
    assert saved["last_error"]["operation"] == "top_artists"
    assert saved["last_error"]["username"] == "root"
    assert "private-api-key" not in json.dumps(saved)
    network.client = original
    assert network.run(max_users=1)["status"] == "target_reached"


def test_increasing_target_resumes_frontier_and_cached_connections(network):
    network.friends = {"root": ["a", "b"]}
    first = network.run(max_users=2)
    queue = first["users"]["root"]["connections"]
    assert network.extract_calls == ["root", queue[0]]
    second = network.run(max_users=3)
    assert network.extract_calls == ["root", *queue]
    assert second["status"] == "target_reached"
    assert network.friend_calls.count("root") == 1
    assert len(set(network.top_calls)) == len(network.top_calls)


@pytest.mark.parametrize("overlap, accepted", [(9, True), (10, False)])
def test_local_overlap_boundary(network, overlap, accepted):
    network.friends = {"root": ["candidate"]}
    network.artists["candidate"] = artists("root", overlap) + artists(
        "new", 20 - overlap
    )
    state = network.run(max_users=2)
    node = state["users"]["candidate"]
    assert node["local_overlap"] == overlap
    assert node["decision"] == ("accepted" if accepted else "rejected")
    if not accepted:
        assert node["similar_user_share"] is None
        assert state["status"] == "exhausted"


@pytest.mark.parametrize("similar, accepted", [(1, True), (2, False)])
def test_dataset_share_accepts_exactly_twenty_percent(network, similar, accepted):
    for name in ["root", "old1", "old2", "old3", "old4"]:
        network.add_collected(name)
    for index in range(1, similar + 1):
        network.artists[f"old{index}"] = artists("shared", 10) + artists(
            f"unique{index}", 10
        )
    network.artists["candidate"] = artists("shared", 10) + artists("new", 10)
    network.friends = {"root": ["candidate"]}
    state = network.run(max_users=6)
    node = state["users"]["candidate"]
    assert node["compared_users"] == 5
    assert node["similar_user_share"] == similar / 5
    assert node["decision"] == ("accepted" if accepted else "rejected")
    assert "root" not in network.extract_calls


def test_small_dataset_rejects_one_similar_existing_user(network):
    network.add_collected("old")
    network.artists["root"] = artists("old", 10) + artists("new", 10)
    state = network.run(max_users=2)
    assert state["users"]["root"]["reason"] == "dataset_overlap"
    assert state["collected_users"] == 1
    assert network.extract_calls == []


def test_backtracks_handles_cycles_and_uses_next_seed(network):
    network.friends = {
        "root": ["child", "ROOT", "CHILD"],
        "child": ["root"],
        "second": ["leaf"],
    }
    state = network.run(seeds=["root", "second"], max_users=20)
    assert state["status"] == "exhausted"
    assert network.extract_calls == ["root", "child", "second", "leaf"]
    assert len(state["users"]) == 4
    assert state["stack"] == []


def test_ineligible_seed_moves_to_next_seed(network):
    network.artists["small"] = artists("small", 19)
    state = network.run(seeds=["small", "root"], max_users=1)
    assert state["users"]["small"]["reason"] == "fewer_than_20_artists"
    assert network.extract_calls == ["root"]
    assert not network.friend_calls


def test_artist_matching_reuses_name_key_and_collects_twenty_distinct_names(network):
    network.artists["root"] = [
        "  Artist   One ",
        "artist one",
        *artists("distinct", 19),
    ]
    state = network.run(max_users=1)
    assert len(state["users"]["root"]["top_artists"]) == 20
    assert state["users"]["root"]["top_artists"][0]["artist_name"] == "  Artist   One "


def test_failed_extraction_keeps_acceptance_and_does_not_count_user(network):
    network.friends = {"root": ["candidate"]}
    network.fail_extract.add("candidate")
    with pytest.raises(OSError):
        network.run(max_users=2)
    saved = network.saved()
    node = saved["users"]["candidate"]
    assert node["decision"] == "accepted"
    assert not node["extracted"]
    assert saved["collected_users"] == 1
    network.fail_extract.clear()
    network.artists["candidate"] = artists("root")
    state = network.run(max_users=2, cutoff=None)
    assert state["collected_users"] == 2
    assert network.top_calls.count("candidate") == 1
    assert state["users"]["candidate"]["evaluated_at"] == node["evaluated_at"]


def test_rejected_candidates_keep_decisions_on_later_runs(network):
    network.friends = {"root": ["rejected"]}
    network.artists["rejected"] = artists("root")
    first = network.run(max_users=2)
    network.artists["rejected"] = artists("different")
    second = network.run(max_users=3)
    assert first["users"]["rejected"] == second["users"]["rejected"]
    assert network.top_calls.count("rejected") == 1
    assert network.extract_calls == ["root"]


def test_top_artist_failure_is_resumable(network):
    network.fail_top.add("root")
    with pytest.raises(RuntimeError):
        network.run(max_users=1)
    assert network.saved()["users"]["root"]["decision"] is None
    network.fail_top.clear()
    assert network.run(max_users=1)["collected_users"] == 1


def test_partial_connection_failure_does_not_commit_partial_frontier(network):
    network.friends = {"root": ["candidate"]}
    network.fail_friends.add("root")
    with pytest.raises(RuntimeError):
        network.run(max_users=2)
    assert "candidate" not in network.saved()["users"]
    network.fail_friends.clear()
    assert network.run(max_users=2)["collected_users"] == 2
    assert network.extract_calls == ["root", "candidate"]


def test_existing_users_can_be_traversed_without_reextraction(network):
    network.add_collected("bridge")
    network.friends = {"root": ["bridge"], "bridge": ["candidate"]}
    state = network.run(max_users=3)
    assert network.extract_calls == ["root", "candidate"]
    assert state["users"]["bridge"]["decision"] == "existing"
    assert network.friend_calls == ["root", "bridge"]


def test_published_extraction_is_recovered_without_reextracting(network, monkeypatch):
    original = storage.acquire_user_history

    def lost_ack(**kwargs):
        original(**kwargs)
        raise OSError("acknowledgement lost")

    with monkeypatch.context() as patch:
        patch.setattr(storage, "acquire_user_history", lost_ack)
        with pytest.raises(OSError):
            network.run(max_users=1)
    assert network.run(max_users=1)["collected_users"] == 1
    assert network.extract_calls == ["root"]


def test_preexisting_target_makes_no_api_requests(network):
    for index in range(50):
        network.add_collected(f"user{index}")
    state = network.run(max_users=50)
    assert state["collected_users"] == 50
    assert not network.top_calls
    assert not network.friend_calls
    assert not network.extract_calls


@pytest.mark.parametrize(
    "settings",
    [
        {"seeds": ["other"]},
        {"random_seed": 1},
        {"overlap_threshold": 9},
        {"max_similar_share": 0.3},
        {"cutoff": datetime(2024, 3, 2, tzinfo=UTC)},
    ],
)
def test_campaign_settings_are_frozen(network, settings):
    network.run(max_users=1)
    before = network.saved()
    with pytest.raises(ValueError):
        network.run(max_users=2, **settings)
    assert network.saved() == before


def test_concurrent_discovery_does_not_remove_existing_lock(network):
    root = network.paths.raw_lastfm_dir
    root.mkdir(parents=True)
    lock = root / "discovery.lock"
    with writer_lock(lock):
        before = lock.read_bytes()
        with pytest.raises(FileExistsError):
            network.run()
        assert lock.read_bytes() == before


@pytest.mark.parametrize(
    "settings",
    [
        {"max_users": 0},
        {"max_users": True},
        {"random_seed": False},
        {"overlap_threshold": 21},
        {"max_similar_share": float("nan")},
        {"max_similar_share": True},
        {"max_similar_share": -0.1},
        {"seeds": []},
        {"seeds": "root"},
        {"cutoff": datetime(2024, 3, 1, tzinfo=UTC).replace(tzinfo=None)},
    ],
)
def test_invalid_settings_make_no_requests(network, settings):
    with pytest.raises((TypeError, ValueError)):
        network.run(**settings)
    assert not network.top_calls
    assert not network.friend_calls
    assert not network.extract_calls


def test_randomized_order_is_reproducible_across_resume_and_api_order(
    network, monkeypatch, tmp_path
):
    network.friends = {"root": ["c", "a", "b"]}
    network.run(max_users=2)
    network.run(max_users=4)
    resumed_order = network.extract_calls.copy()
    other = Network(monkeypatch, tmp_path / "other")
    other.friends = {"root": ["b", "a", "c"]}
    other.run(max_users=4)
    assert other.extract_calls == resumed_order


def test_depth_is_not_limited(network):
    network.friends = {"root": ["user0"]}
    for index in range(60):
        network.friends[f"user{index}"] = [f"user{index + 1}"]
        network.artists[f"user{index}"] = artists(f"user{index}-")
    state = network.run(max_users=61)
    assert state["collected_users"] == 61
    assert len(state["stack"]) == 61


def test_discovery_publishes_real_history_before_counting_user(network, monkeypatch):
    from lastfm_export.integrity import WindowReport, WindowResult
    from lastfm_export.models import Scrobble

    monkeypatch.setattr(storage, "acquire_user_history", network.real_acquire)
    monkeypatch.setattr(storage, "iter_completed_users", network.real_iter_completed)
    client_for_user = network.client
    extraction_calls = []

    def client(username):
        result = client_for_user(username)
        result.get_user_history_start_unix = lambda: int(
            datetime(2024, 2, 1, tzinfo=UTC).timestamp()
        )

        def fetch(*, from_unix, to_unix, page_size):
            extraction_calls.append(from_unix)
            records = [Scrobble("Artist", "Song", None, to_unix)] * 2
            return WindowResult(
                records,
                WindowReport(
                    from_unix,
                    to_unix,
                    api_total=2,
                    materialized_count=2,
                    page_count=1,
                ),
            )

        result.fetch_recent_tracks_window = fetch
        return result

    state = discover_users(
        client_for_user=client,
        seeds=["root"],
        paths=network.paths,
        max_users=1,
        cutoff=datetime(2024, 3, 1, tzinfo=UTC),
    )
    snapshot = storage.read_user_snapshot("root", paths=network.paths)
    assert state["collected_users"] == 1
    assert snapshot.is_full_history
    assert snapshot.manifest["record_count"] == 4
    assert state["users"]["root"]["user_id"] == snapshot.user_id
    assert len(extraction_calls) == 2
