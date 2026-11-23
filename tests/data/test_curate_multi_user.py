from datetime import UTC, datetime

import polars as pl
import pytest
from lastfm_export.integrity import WindowReport, WindowResult
from lastfm_export.models import Scrobble

from sonora.data import curate_multi_user as curation
from sonora.data.acquire_lastfm import acquire_user_history
from sonora.data.locking import writer_lock
from sonora.data.paths import DataPaths


class FakeLastFM:
    def __init__(self, username, records):
        self.username = username
        self.records = records

    def get_user_history_start_unix(self):
        default = int(datetime(2024, 2, 1, tzinfo=UTC).timestamp())
        return min(
            default, min((r.timestamp_unix for r in self.records), default=default)
        )

    def fetch_recent_tracks_window(self, *, from_unix, to_unix, page_size):
        records = sorted(
            [r for r in self.records if from_unix <= r.timestamp_unix <= to_unix],
            key=lambda r: r.timestamp_unix,
            reverse=True,
        )
        return WindowResult(
            records,
            WindowReport(
                from_unix,
                to_unix,
                api_total=len(records),
                materialized_count=len(records),
                page_count=1,
            ),
        )


def record(artist="Artist", track="Song", *, raw=None):
    return Scrobble(
        artist,
        track,
        None,
        int(datetime(2024, 2, 2, tzinfo=UTC).timestamp()),
        raw=raw,
    )


def collect(paths, username, records, **kwargs):
    return acquire_user_history(
        lastfm=FakeLastFM(username, records),
        paths=paths,
        cutoff=datetime(2024, 2, 28, tzinfo=UTC),
        user_id=kwargs.pop("user_id", f"{username}-id"),
        **kwargs,
    )


@pytest.fixture
def histories(tmp_path):
    paths = DataPaths(tmp_path / "multi_user")
    collect(paths, "first", [record(), record()])
    collect(paths, "second", [record(), record("Other Artist")])
    return paths


def test_combines_users_and_preserves_duplicates_with_shared_canonical_ids(histories):
    dataset = curation.build_multi_user_dataset(paths=histories)
    events = pl.read_parquet(dataset.paths.curated_listening_events)
    clean = pl.read_parquet(dataset.paths.listening_events_clean)
    assert events.height == clean.height == dataset.manifest["record_count"] == 4

    assert events.filter(pl.col("user_id") == "first-id").height == 2
    aliases = pl.read_parquet(dataset.paths.curated_artist_aliases)
    artist_id = aliases.filter(pl.col("observed_artist_name") == "Artist")[
        "artist_id"
    ].item()
    shared_events = events.filter(pl.col("artist_id") == artist_id)
    assert shared_events.height == 3
    assert shared_events["user_id"].n_unique() == 2
    assert shared_events["track_id"].n_unique() == 1
    assert events["track_id"].n_unique() == 2
    assert events.schema["listened_at"] == pl.Datetime("us", "UTC")
    assert clean["artist_mbid"].null_count() == 4
    assert {s["username"] for s in dataset.manifest["sources"]} == {"first", "second"}
    assert (
        curation.read_multi_user_dataset(paths=histories).directory == dataset.directory
    )


def test_keeps_punctuation_only_artists_as_distinct_exact_names(tmp_path):
    paths = DataPaths(tmp_path)
    collect(paths, "first", [record("!!!"), record("!!!"), record("@"), record()])
    first = curation.build_multi_user_dataset(paths=paths)
    aliases = pl.read_parquet(first.paths.curated_artist_aliases)
    assert aliases["artist_id"].n_unique() == 3

    collect(paths, "second", [record("!!!"), record("?")])
    second = curation.build_multi_user_dataset(paths=paths)
    updated = pl.read_parquet(second.paths.curated_artist_aliases)
    assert updated["artist_id"].n_unique() == 4
    assert aliases.join(updated, on=aliases.columns).height == aliases.height
    events = pl.read_parquet(second.paths.curated_listening_events)
    artist_id = updated.filter(pl.col("observed_artist_name") == "!!!")[
        "artist_id"
    ].item()
    assert events.filter(pl.col("artist_id") == artist_id).height == 3


def test_rebuild_keeps_existing_artist_and_track_ids_when_new_user_is_added(tmp_path):
    paths = DataPaths(tmp_path)
    collect(paths, "first", [record()])
    first = curation.build_multi_user_dataset(paths=paths)
    before = pl.read_parquet(first.paths.curated_listening_events).row(0, named=True)
    collect(paths, "second", [record()])
    second = curation.build_multi_user_dataset(paths=paths)
    events = pl.read_parquet(second.paths.curated_listening_events)
    assert events["artist_id"].unique().to_list() == [before["artist_id"]]
    assert events["track_id"].unique().to_list() == [before["track_id"]]
    assert pl.read_parquet(first.paths.curated_listening_events).height == 1


def test_empty_users_remain_in_provenance_and_missing_optional_metadata_is_safe(
    histories,
):
    collect(histories, "empty", [])
    collect(histories, "minimal", [record(raw={"artist": {"#text": "Artist"}})])
    dataset = curation.build_multi_user_dataset(paths=histories)
    sources = {s["username"]: s for s in dataset.manifest["sources"]}
    assert sources["empty"]["record_count"] == 0
    assert dataset.manifest["record_count"] == 5
    clean = pl.read_parquet(dataset.paths.listening_events_clean)
    assert clean["album_mbid"].null_count() == 5


def test_failed_build_keeps_all_previous_tables_published(histories, monkeypatch):
    first = curation.build_multi_user_dataset(paths=histories)
    pointer = histories.data_dir / "datasets/current.json"
    before = pointer.read_bytes()

    def fail(**kwargs):
        raise RuntimeError("track resolution failed")

    monkeypatch.setattr(curation, "build_curated_track_tables", fail)
    with pytest.raises(RuntimeError):
        curation.build_multi_user_dataset(paths=histories)
    assert pointer.read_bytes() == before
    assert (
        curation.read_multi_user_dataset(paths=histories).directory == first.directory
    )


def test_invalid_clean_values_fail_before_publication(tmp_path):
    paths = DataPaths(tmp_path)
    collect(paths, "invalid", [record(artist=" ")])
    with pytest.raises(ValueError, match="missing required values"):
        curation.build_multi_user_dataset(paths=paths)
    assert curation.read_multi_user_dataset(paths=paths) is None


def test_duplicate_user_ids_are_rejected(histories):
    collect(histories, "collision", [record()], user_id="first-id")
    with pytest.raises(ValueError, match="distinct Sonora user IDs"):
        curation.build_multi_user_dataset(paths=histories)


def test_empty_dataset_does_not_publish(tmp_path):
    paths = DataPaths(tmp_path)
    with pytest.raises(ValueError, match="No completed full histories"):
        curation.build_multi_user_dataset(paths=paths)
    collect(paths, "empty", [])
    with pytest.raises(ValueError, match="no listening events"):
        curation.build_multi_user_dataset(paths=paths)
    assert curation.read_multi_user_dataset(paths=paths) is None


def test_range_exports_are_excluded(tmp_path):
    paths = DataPaths(tmp_path)
    collect(
        paths,
        "range",
        [record()],
        from_unix=int(datetime(2024, 2, 1, tzinfo=UTC).timestamp()),
    )
    with pytest.raises(ValueError, match="No completed full histories"):
        curation.build_multi_user_dataset(paths=paths)


def test_corrupt_tables_are_detected_before_reuse(histories):
    first = curation.build_multi_user_dataset(paths=histories)
    first.paths.curated_artists.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum differs"):
        curation.read_multi_user_dataset(paths=histories)


def test_existing_single_user_outputs_are_untouched(histories):
    histories.curated_dir.mkdir(parents=True)
    histories.interim_dir.mkdir(parents=True)
    histories.curated_artists.write_bytes(b"original artist table")
    histories.listening_events_clean.write_bytes(b"original clean table")
    curation.build_multi_user_dataset(paths=histories)
    assert histories.curated_artists.read_bytes() == b"original artist table"
    assert histories.listening_events_clean.read_bytes() == b"original clean table"


def test_existing_writer_guard_is_preserved(histories):
    root = histories.data_dir / "datasets"
    root.mkdir()
    lock = root / ".writer.lock"
    with writer_lock(lock):
        before = lock.read_bytes()
        with pytest.raises(FileExistsError):
            curation.build_multi_user_dataset(paths=histories)
        assert lock.read_bytes() == before


def test_rebuild_uses_latest_synced_histories_without_changing_previous_dataset(
    histories,
):
    from sonora.data.sync_lastfm import synchronize_user_history

    first = curation.build_multi_user_dataset(paths=histories)
    synchronize_user_history(
        lastfm=FakeLastFM("first", []),
        paths=histories,
        cutoff=datetime(2024, 2, 29, tzinfo=UTC),
    )
    second = curation.build_multi_user_dataset(paths=histories)
    assert second.manifest["record_count"] == 2
    assert pl.read_parquet(second.paths.curated_listening_events)[
        "user_id"
    ].unique().to_list() == ["second-id"]
    assert pl.read_parquet(first.paths.curated_listening_events).height == 4
    assert (
        second.manifest["identity_source"]["generation_id"]
        == first.manifest["generation_id"]
    )
    before = {s["username"]: s for s in first.manifest["sources"]}
    after = {s["username"]: s for s in second.manifest["sources"]}
    assert before["first"]["generation_id"] != after["first"]["generation_id"]
    assert before["second"] == after["second"]


def test_failed_publication_preserves_previous_dataset(histories, monkeypatch):
    first = curation.build_multi_user_dataset(paths=histories)
    atomic = curation.storage._atomic_json

    def fail_pointer(path, value):
        if path.name == "current.json":
            raise OSError("publication failed")
        atomic(path, value)

    monkeypatch.setattr(curation.storage, "_atomic_json", fail_pointer)
    with pytest.raises(OSError):
        curation.build_multi_user_dataset(paths=histories)
    assert (
        curation.read_multi_user_dataset(paths=histories).directory == first.directory
    )


def test_pre_service_records_are_quarantined_with_occurrences_and_original_timestamp(
    tmp_path,
):
    paths = DataPaths(tmp_path)
    undated = Scrobble(
        "Other Artist", "Unknown date", None, curation._DATED_HISTORY_START - 1
    )
    boundary = Scrobble("Artist", "At cutoff", None, curation._DATED_HISTORY_START)
    acquire_user_history(
        lastfm=FakeLastFM("first", [undated, undated, boundary]),
        paths=paths,
        cutoff=datetime(2002, 1, 1, tzinfo=UTC),
        user_id="first-id",
    )
    dataset = curation.build_multi_user_dataset(paths=paths)
    assert curation.read_multi_user_dataset(paths=paths) == dataset
    assert dataset.manifest["record_count"] == 1
    assert dataset.manifest["undated_record_count"] == 2
    assert dataset.manifest["sources"][0]["record_count"] == 3
    assert dataset.manifest["sources"][0]["undated_record_count"] == 2
    quarantined = pl.read_parquet(dataset.paths.undated_listening_events)
    assert (
        quarantined["timestamp_unix"].to_list()
        == [curation._DATED_HISTORY_START - 1] * 2
    )
    assert quarantined["listened_at"].null_count() == 2
    assert quarantined["date_status"].unique().to_list() == ["before_lastfm_start"]
    assert quarantined["user_id"].unique().to_list() == ["first-id"]
    dated = pl.read_parquet(dataset.paths.curated_listening_events)
    assert dated["listened_at"].to_list() == [datetime(2002, 1, 1, tzinfo=UTC)]
