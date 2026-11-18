from datetime import UTC, datetime
from uuid import uuid4

import polars as pl
import pytest

from sonora.data import acquire_lastfm as storage
from sonora.data.paths import DataPaths
from sonora.data.pilot_analysis import (
    acquisition_progress,
    analyze_listening_events,
    discovery_summary,
    rejection_counts,
    top_artist_overlaps,
)


@pytest.fixture
def listening_data():
    users = pl.DataFrame(
        {"user_id": ["a", "b", "empty"], "username": ["A", "B", "Empty"]}
    )
    events = pl.DataFrame(
        {
            "user_id": ["a", "a", "b", "b"],
            "artist_id": ["shared", "shared", "shared", "solo"],
            "track_id": ["song", "song", "song", "other"],
            "listened_at": [datetime(2024, 1, 1, tzinfo=UTC)] * 4,
            "album_name": [None] * 4,
            "source": ["lastfm"] * 4,
        },
        schema_overrides={"album_name": pl.String},
    )
    clean = events.with_columns(pl.lit(None, dtype=pl.String).alias("artist_mbid"))
    artists = pl.DataFrame(
        {"artist_id": ["shared", "solo"], "canonical_name": ["Shared", "Solo"]}
    )
    return events, users, clean, artists


def test_metrics_count_listens_and_listeners_separately_and_keep_empty_users(
    listening_data,
):
    events, users, clean, artists = listening_data
    result = analyze_listening_events(events, users=users, clean=clean, artists=artists)
    assert result.summary == {
        "users": 3,
        "active_users": 2,
        "listens": 4,
        "artists": 2,
        "shared_artists": 1,
        "shared_artist_share": 0.5,
        "largest_user_listen_share": 0.5,
        "repeated_clean_rows": 1,
        "repeated_curated_rows": 1,
    }
    shared = result.artists.filter(pl.col("artist_id") == "shared").row(0, named=True)
    assert shared["listeners"] == 2
    assert shared["listens"] == 3
    assert shared["largest_listener_share"] == pytest.approx(2 / 3)
    empty = result.activity.filter(pl.col("user_id") == "empty").row(0, named=True)
    assert empty["listens"] == empty["artists"] == empty["active_days"] == 0
    assert empty["first_listen"] is None
    assert result.listener_distribution.to_dicts() == [
        {"listeners": 1, "artists": 1},
        {"listeners": 2, "artists": 1},
    ]
    assert (
        result.metadata.filter(pl.col("column") == "artist_mbid")[
            "missing_share"
        ].item()
        == 1
    )


def test_empty_listening_data_is_defined(listening_data):
    events, users, clean, artists = listening_data
    result = analyze_listening_events(
        events.head(0), users=users, clean=clean.head(0), artists=artists
    )
    assert result.summary["listens"] == 0
    assert result.summary["shared_artist_share"] is None
    assert result.summary["repeated_clean_rows"] == 0
    assert result.activity["listen_share"].sum() == 0
    assert result.metadata["missing_share"].null_count() == clean.width


@pytest.mark.parametrize(
    "failure", ["unknown_user", "duplicate_user", "unknown_artist", "count"]
)
def test_invalid_data_is_rejected(listening_data, failure):
    events, users, clean, artists = listening_data
    if failure == "unknown_user":
        users = users.filter(pl.col("user_id") != "a")
    elif failure == "duplicate_user":
        users = pl.concat([users, users.head(1)])
    elif failure == "unknown_artist":
        artists = artists.head(1)
    else:
        clean = clean.head(1)
    with pytest.raises(ValueError):
        analyze_listening_events(events, users=users, clean=clean, artists=artists)


def test_discovery_metrics_use_evaluated_denominator_and_only_collected_pairs():
    def node(username, names, decision, extracted, **kwargs):
        return {
            "username": username,
            "top_artists": [{"artist_name": name} for name in names],
            "decision": decision,
            "extracted": extracted,
            **kwargs,
        }

    state = {
        "collected_users": 2,
        "max_users": 50,
        "status": "running",
        "users": {
            "a": node("A", [" Artist   One ", "Other"], "accepted", True),
            "b": node("B", ["artist one", "Distinct"], "existing", True),
            "pending": node("Pending", ["Other"], "accepted", False),
            "rejected": node(
                "Rejected", [], "rejected", False, reason="fewer_than_20_artists"
            ),
            "discovered": {"decision": None},
        },
    }
    result = discovery_summary(state)
    assert result["discovered"] == 5
    assert result["evaluated"] == 3
    assert result["rejection_share"] == pytest.approx(1 / 3)
    assert result["accepted"] == 2
    assert result["collected"] == 2
    assert rejection_counts(state).to_dicts() == [
        {"reason": "fewer_than_20_artists", "users": 1}
    ]
    assert top_artist_overlaps(state).to_dicts() == [
        {"username_left": "A", "username_right": "B", "shared_top_artists": 1}
    ]


def test_empty_discovery_has_typed_empty_tables():
    assert discovery_summary({})["rejection_share"] is None
    assert rejection_counts({}).schema == {"reason": pl.String, "users": pl.Int64}
    assert top_artist_overlaps({}).height == 0


def test_acquisition_progress_reads_metadata_without_scanning_histories(tmp_path):
    paths = DataPaths(tmp_path)
    directory = storage._user_directory("A", paths)
    generation_id = str(uuid4())
    generation = storage._generation_directory(directory, generation_id)
    generation.mkdir(parents=True)
    manifest = {
        "username": "A",
        "generation_id": generation_id,
        "record_count": 4,
        "windows": [{"record_count": 4}],
        "rejected_windows": [],
        "last_full_extraction_at": "2024-01-01T00:00:00+00:00",
        "last_successful_sync_at": None,
    }
    storage._atomic_json(generation / "manifest.json", manifest)
    storage._atomic_json(
        directory / "current.json",
        {
            "generation_id": generation_id,
            "manifest_sha256": storage._sha256(generation / "manifest.json"),
        },
    )
    storage._atomic_json(directory / "pending.json", manifest)
    first = acquisition_progress(paths=paths).row(0, named=True)
    assert first["status"] == "completed"
    assert first["published_listens"] == 4
    storage._atomic_json(
        directory / "pending.json",
        {
            **manifest,
            "generation_id": str(uuid4()),
            "operation": "sync",
            "windows": [{"record_count": 2}],
        },
    )
    second = acquisition_progress(paths=paths).row(0, named=True)
    assert second["status"] == "syncing"
    assert second["saved_listens"] == 2
    assert second["published_listens"] == 4


def test_empty_acquisition_progress(tmp_path):
    assert acquisition_progress(paths=DataPaths(tmp_path)).height == 0
