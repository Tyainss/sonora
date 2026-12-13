import json
from datetime import UTC, datetime

import pytest
import requests
from lastfm_export.integrity import WindowReport, WindowResult
from lastfm_export.models import Scrobble

from sonora.data.benchmark_lastfm import (
    BenchmarkHttpClient,
    _request_stats,
    compare_histories,
    run_benchmark,
)


def _write(path, records):
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8"
    )


def _record(timestamp, artist="A", track="Song"):
    return Scrobble(artist, track, None, timestamp).to_record(include_raw=True)


def test_comparison_counts_occurrences_and_ignores_metadata_changes(tmp_path):
    original = tmp_path / "reference.ndjson"
    candidate = tmp_path / "candidate.ndjson"
    _write(original, [_record(1), _record(1)])
    changed_metadata = {**_record(1), "album_name": "New album", "mbid": "new"}
    _write(candidate, [changed_metadata, _record(1, artist="B"), _record(3)])
    result = compare_histories(original, [candidate], from_unix=0, to_unix=2)
    assert result["matched_occurrences"] == 1
    assert result["missing_occurrences"] == 1
    assert result["extra_occurrences"] == 1
    assert result["out_of_range_records"] == 1
    assert result["extra_artists"] == ["B"]
    assert result["daily_differences"][0]["missing"] == 1


class FakeLastFM:
    username = "u"
    http = None

    def __init__(
        self, records, *, fail_large=False, interrupt_at=None, interrupt_fast=False
    ):
        self.records = records
        self.calls = []
        self.fail_large = fail_large
        self.interrupt_at = interrupt_at
        self.interrupt_fast = interrupt_fast

    def fetch_recent_tracks_window(self, *, from_unix, to_unix, page_size):
        self.calls.append((from_unix, to_unix))
        if self.interrupt_at == from_unix:
            raise RuntimeError("interrupted")
        records = [
            Scrobble(**row)
            for row in self.records
            if from_unix <= row["timestamp_unix"] <= to_unix
        ]
        report = WindowReport(
            from_unix,
            to_unix,
            api_total=len(records),
            materialized_count=len(records),
            page_count=1,
        )
        if self.fail_large and to_unix - from_unix >= 86_400:
            report.violations.append("simulated paging mismatch")
        return WindowResult(records, report)

    def iter_recent_tracks(self, *, from_unix, to_unix, on_page=None, **kwargs):
        self.calls.append((from_unix, to_unix))
        for row in self.records:
            if from_unix <= row["timestamp_unix"] <= to_unix:
                yield Scrobble(**row)
                if self.interrupt_fast:
                    raise RuntimeError("interrupted")


@pytest.fixture
def source(tmp_path):
    start = int(datetime(2024, 1, 31, tzinfo=UTC).timestamp())
    end = int(datetime(2024, 2, 3, tzinfo=UTC).timestamp()) - 1
    records = [_record(end), _record(end), _record(start)]
    reference, metadata = tmp_path / "reference.ndjson", tmp_path / "integrity.json"
    _write(reference, records)
    metadata.write_text(
        json.dumps(
            {
                "status": "ok",
                "from_unix": start,
                "to_unix": end,
                "record_count": 3,
                "lastfm_export_version": "reference",
            }
        )
    )
    return records, reference, metadata, start, end


def _run(tmp_path, source, client, **kwargs):
    return run_benchmark(
        lastfm=client,
        reference=source[1],
        reference_metadata=source[2],
        out=tmp_path / "run",
        notify=lambda _: None,
        **kwargs,
    )


def test_month_fallback_preserves_duplicates_and_reuses_completed_output(
    tmp_path, source
):
    before = source[1].read_bytes()
    client = FakeLastFM(source[0], fail_large=True)
    report = _run(tmp_path, source, client)
    assert report["status"] == "completed"
    monthly = report["strategies"]["monthly"]
    assert monthly["fallback_months"] == 1
    assert monthly["comparison"]["candidate_records"] == 3
    assert monthly["comparison"]["missing_occurrences"] == 0
    calls = len(client.calls)
    assert _run(tmp_path, source, client, resume=True)["status"] == "completed"
    assert len(client.calls) == calls
    assert source[1].read_bytes() == before


def test_interruption_resumes_only_uncommitted_month(tmp_path, source):
    first = FakeLastFM(source[0], interrupt_at=source[3])
    with pytest.raises(RuntimeError, match="interrupted"):
        _run(tmp_path, source, first, strategies=("monthly",))
    assert not (tmp_path / "run" / ".writer.lock").exists()
    resumed = FakeLastFM(source[0])
    report = _run(tmp_path, source, resumed, strategies=("monthly",), resume=True)
    assert resumed.calls == [
        (source[3], int(datetime(2024, 2, 1, tzinfo=UTC).timestamp()) - 1)
    ]
    assert report["strategies"]["monthly"]["comparison"]["candidate_records"] == 3


def test_interrupted_fast_pass_restarts_without_appending_partial_events(
    tmp_path, source
):
    with pytest.raises(RuntimeError, match="interrupted"):
        _run(
            tmp_path,
            source,
            FakeLastFM(source[0], interrupt_fast=True),
            strategies=("fast",),
        )
    report = _run(
        tmp_path, source, FakeLastFM(source[0]), strategies=("fast",), resume=True
    )
    comparison = report["strategies"]["fast"]["comparison"]
    assert comparison["candidate_records"] == 3
    assert comparison["extra_occurrences"] == 0


def test_resume_rejects_changed_reference_or_corrupt_checkpoint(tmp_path, source):
    _run(tmp_path, source, FakeLastFM(source[0]))
    with pytest.raises(FileExistsError):
        _run(tmp_path, source, FakeLastFM(source[0]))
    data = next((tmp_path / "run" / "fast").glob("*.ndjson"))
    data.write_text("corrupt")
    with pytest.raises(ValueError, match="checksum"):
        _run(tmp_path, source, FakeLastFM(source[0]), resume=True)
    _write(source[1], [_record(1)])
    with pytest.raises(ValueError, match="changed"):
        _run(tmp_path, source, FakeLastFM(source[0]), resume=True)


def test_request_log_counts_wire_retries_without_credentials(tmp_path, monkeypatch):
    statuses = iter([503, 200])

    def request(*args, **kwargs):
        response = requests.Response()
        response.status_code = next(statuses)
        response._content = b'{"ok":true}'
        return response

    monkeypatch.setattr(requests.Session, "request", request)
    monkeypatch.setattr("lastfm_export.clients.http.time.sleep", lambda _: None)
    log = tmp_path / "requests.ndjson"
    client = BenchmarkHttpClient(log=log, min_interval_secs=0)
    client.recorder.strategy = "fast"
    client.get_response(
        "https://example.com", params={"api_key": "secret-key", "page": 1}
    )
    stats = _request_stats(log, "fast")
    assert stats["wire_requests"] == 2
    assert stats["retry_requests"] == 1
    assert "secret-key" not in log.read_text()
