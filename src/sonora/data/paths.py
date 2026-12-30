from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class DataPaths:
    """Filesystem contract for Sonora datasets."""

    data_dir: Path = Path("data")

    @property
    def raw_lastfm_dir(self) -> Path:
        return self.data_dir / "raw" / "lastfm"

    @property
    def raw_lastfm_scrobbles(self) -> Path:
        return self.raw_lastfm_dir / "scrobbles.ndjson"

    @property
    def raw_lastfm_integrity(self) -> Path:
        return self.raw_lastfm_dir / "scrobbles.integrity.json"

    @property
    def raw_lastfm_users_dir(self) -> Path:
        return self.raw_lastfm_dir / "users"

    @property
    def raw_artist_rankings(self) -> Path:
        return self.raw_lastfm_dir / "artist_rankings"

    @property
    def artist_rankings(self) -> Path:
        return self.data_dir / "artist_rankings"

    @property
    def curated_user_artists(self) -> Path:
        return self.curated_dir / "user_artists.parquet"

    @property
    def raw_lastfm_artist_tags_dir(self) -> Path:
        return self.raw_lastfm_dir / "artist_tags"

    @property
    def raw_lastfm_artist_descriptions_dir(self) -> Path:
        return self.raw_lastfm_dir / "artist_descriptions"

    @property
    def interim_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def listening_events_clean(self) -> Path:
        return self.interim_dir / "listening_events_clean.parquet"

    @property
    def curated_dir(self) -> Path:
        return self.data_dir / "curated"

    @property
    def curated_artists(self) -> Path:
        return self.curated_dir / "artists.parquet"

    @property
    def curated_artist_tags(self) -> Path:
        return self.curated_dir / "artist_tags.parquet"

    @property
    def curated_artist_descriptions(self) -> Path:
        return self.curated_dir / "artist_descriptions.parquet"

    @property
    def curated_artist_aliases(self) -> Path:
        return self.curated_dir / "artist_aliases.parquet"

    @property
    def curated_tracks(self) -> Path:
        return self.curated_dir / "tracks.parquet"

    @property
    def curated_track_aliases(self) -> Path:
        return self.curated_dir / "track_aliases.parquet"

    @property
    def curated_listening_events(self) -> Path:
        return self.curated_dir / "listening_events.parquet"

    @property
    def undated_listening_events(self) -> Path:
        return self.curated_dir / "undated_listening_events.parquet"

    @property
    def artist_summary_embeddings(self) -> Path:
        return (
            self.data_dir
            / "processed"
            / "similarity"
            / "artist_summary_embeddings.parquet"
        )

    @property
    def artist_summary_embeddings_metadata(self) -> Path:
        return self.artist_summary_embeddings.with_suffix(".json")

    @property
    def artist_tag_embeddings(self) -> Path:
        return (
            self.data_dir / "processed" / "similarity" / "artist_tag_embeddings.parquet"
        )

    @property
    def artist_tag_embeddings_metadata(self) -> Path:
        return self.artist_tag_embeddings.with_suffix(".json")

    @property
    def artist_similarity_references(self) -> Path:
        return self.data_dir / "evaluation" / "artist_similarity_references.json"

    @property
    def artist_similarity_llm_references(self) -> Path:
        return self.data_dir / "evaluation" / "artist_similarity_llm_references.csv"

    @property
    def artist_similarity_reference_metadata(self) -> Path:
        return (
            self.data_dir / "evaluation" / "artist_similarity_reference_metadata.json"
        )

    @property
    def artist_similarity_evaluation(self) -> Path:
        return (
            self.data_dir
            / "processed"
            / "similarity"
            / "artist_similarity_evaluation.json"
        )

    @property
    def breakout_dir(self) -> Path:
        return self.data_dir / "processed" / "breakout"

    @property
    def breakout_events(self) -> Path:
        return self.breakout_dir / "first_breakout_events.parquet"

    @property
    def daily_breakout_targets(self) -> Path:
        return self.breakout_dir / "daily_targets.parquet"

    @property
    def breakout_build_metadata(self) -> Path:
        return self.breakout_dir / "build_metadata.json"


DEFAULT_DATA_PATHS = DataPaths()
DEFAULT_MULTI_USER_PATHS = DataPaths(data_dir=Path("data/multi_user"))
