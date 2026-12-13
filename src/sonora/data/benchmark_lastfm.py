from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
import tracemalloc
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import requests
from dotenv import load_dotenv
from lastfm_export.clients import http as http_module
from lastfm_export.clients import lastfm as lastfm_module
from lastfm_export.clients.http import HttpClient
from lastfm_export.clients.lastfm import LastFMClient
from lastfm_export.models import Scrobble
from lastfm_export.pipelines import lastfm_export as pipeline_module
from lastfm_export.pipelines import scrobble_windows as windows_module
from lastfm_export.pipelines.lastfm_export import export_scrobbles, iter_utc_windows
from lastfm_export.pipelines.scrobble_windows import iter_verified_scrobble_windows

from sonora.data.paths import DEFAULT_DATA_PATHS


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path: Path, value: dict) -> None:
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(partial, path)


def _read_records(paths: Iterable[Path]) -> Iterator[dict]:
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def compare_histories(
    reference: Path, candidates: list[Path], *, from_unix: int, to_unix: int
) -> dict:
    """Compare event occurrences, ignoring mutable album/MBID metadata."""

    def counts(paths):
        result = Counter()
        outside = 0
        for record in _read_records(paths):
            timestamp = int(record["timestamp_unix"])
            if from_unix <= timestamp <= to_unix:
                result[(timestamp, record["artist_name"], record["track_name"])] += 1
            else:
                outside += 1
        return result, outside

    expected, _ = counts([reference])
    observed, outside = counts(candidates)
    missing, extra = expected - observed, observed - expected

    def artists(events):
        result = Counter()
        for (_, artist, _), count in events.items():
            result[artist] += count
        return result

    expected_artists, observed_artists = artists(expected), artists(observed)

    def ranked(values):
        return sorted(values, key=lambda name: (-values[name], name))[:20]

    expected_top, observed_top = ranked(expected_artists), ranked(observed_artists)
    monthly = {}
    daily = {}
    for label, values in (
        ("reference", expected),
        ("candidate", observed),
        ("missing", missing),
        ("extra", extra),
    ):
        for (timestamp, _, _), count in values.items():
            date = datetime.fromtimestamp(timestamp, UTC).date().isoformat()
            for groups, key in ((monthly, date[:7]), (daily, date)):
                groups.setdefault(key, Counter())[label] += count

    def differences(groups):
        return [
            {
                "period": key,
                **{
                    field: values[field]
                    for field in ("reference", "candidate", "missing", "extra")
                },
            }
            for key, values in sorted(groups.items())
            if values["missing"] or values["extra"]
        ]

    return {
        "reference_records": expected.total(),
        "candidate_records": observed.total(),
        "matched_occurrences": (expected & observed).total(),
        "missing_occurrences": missing.total(),
        "extra_occurrences": extra.total(),
        "out_of_range_records": outside,
        "reference_artists": len(expected_artists),
        "candidate_artists": len(observed_artists),
        "missing_artists": sorted(expected_artists.keys() - observed_artists.keys()),
        "extra_artists": sorted(observed_artists.keys() - expected_artists.keys()),
        "reference_top20": expected_top,
        "candidate_top20": observed_top,
        "top20_overlap": len(set(expected_top) & set(observed_top)),
        "artist_playcount_changes": [
            {
                "artist": artist,
                "reference": expected_artists[artist],
                "candidate": observed_artists[artist],
            }
            for artist in sorted(expected_artists.keys() | observed_artists.keys())
            if expected_artists[artist] != observed_artists[artist]
        ],
        "monthly_differences": differences(monthly),
        "daily_differences": differences(daily),
    }


class _RecordingSession(requests.Session):
    """Record each wire attempt without URLs, credentials or response bodies."""

    def __init__(self, log: Path):
        super().__init__()
        self.log = log
        self.strategy = ""
        self.logical_request = ""

    def request(self, method, url, **kwargs):
        params = kwargs.get("params") or {}
        entry = {
            key: params.get(key) for key in ("method", "page", "from", "to", "limit")
        }
        entry.update(strategy=self.strategy, logical_request=self.logical_request)
        started = time.perf_counter()
        try:
            response = super().request(method, url, **kwargs)
            entry["http_status"] = response.status_code
            return response
        except requests.RequestException as exc:
            entry["error_type"] = type(exc).__name__
            raise
        finally:
            entry["network_seconds"] = time.perf_counter() - started
            with self.log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry) + "\n")


class BenchmarkHttpClient(HttpClient):
    def __init__(self, *, log: Path, min_interval_secs: float = 1.0):
        self.recorder = _RecordingSession(log)
        super().__init__(
            user_agent="sonora-acquisition-benchmark",
            session=self.recorder,
            min_interval_secs=min_interval_secs,
        )

    def get_response(self, *args, **kwargs):
        self.recorder.logical_request = uuid4().hex
        return super().get_response(*args, **kwargs)


def _write_scrobbles(path: Path, scrobbles: Iterable[Scrobble]) -> dict:
    partial = path.with_suffix(path.suffix + ".partial")
    count = 0
    with partial.open("w", encoding="utf-8", newline="\n") as stream:
        for scrobble in scrobbles:
            stream.write(
                json.dumps(scrobble.to_record(include_raw=True), ensure_ascii=False)
                + "\n"
            )
            count += 1
    os.replace(partial, path)
    return {"file": path.name, "sha256": _sha256(path), "records": count}


def _read_checkpoint(path: Path) -> dict | None:
    if not path.exists():
        return None
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    if _sha256(path.parent / checkpoint["file"]) != checkpoint["sha256"]:
        raise ValueError(f"Checkpoint data checksum differs: {path.name}")
    return checkpoint


def _collect_month(lastfm, start, end, page_size, notify):
    rejected = []

    def on_rejected(report):
        rejected.append(report.to_record())
        if len(rejected) == 2:
            notify("Monthly checks failed twice; using daily fallback")

    records, reports = [], []
    for result in iter_verified_scrobble_windows(
        lastfm=lastfm,
        from_unix=start,
        to_unix=end,
        page_size=page_size,
        on_rejected=on_rejected,
    ):
        reports.append(result.report.to_record())
        records.extend(result.scrobbles)
    return records, reports, rejected, len(rejected) >= 2


def _request_stats(path: Path, strategy: str) -> dict:
    entries = (
        [entry for entry in _read_records([path]) if entry["strategy"] == strategy]
        if path.exists()
        else []
    )
    logical = len({entry["logical_request"] for entry in entries})
    return {
        "wire_requests": len(entries),
        "logical_requests": logical,
        "retry_requests": len(entries) - logical,
        "network_seconds": sum(entry["network_seconds"] for entry in entries),
    }


def run_benchmark(
    *,
    lastfm: LastFMClient,
    reference: Path,
    reference_metadata: Path,
    out: Path,
    from_unix: int | None = None,
    to_unix: int | None = None,
    strategies: tuple[str, ...] = ("fast", "monthly"),
    page_size: int = 200,
    resume: bool = False,
    notify: Callable[[str], None] = print,
) -> dict:
    """Collect isolated benchmark artifacts; resume completed monthly checkpoints.

    An interrupted fast pass restarts at page one to avoid treating page numbers
    as durable source positions. Completed strategy outputs are reused on resume.
    """
    metadata = json.loads(reference_metadata.read_text(encoding="utf-8"))
    if metadata.get("status") != "ok":
        raise ValueError("The reference must have a successful integrity report")
    lower = metadata["from_unix"] if from_unix is None else from_unix
    upper = metadata["to_unix"] if to_unix is None else to_unix
    if not metadata["from_unix"] <= lower <= upper <= metadata["to_unix"]:
        raise ValueError("Benchmark bounds must be inside the reference interval")
    if (
        not strategies
        or len(set(strategies)) != len(strategies)
        or set(strategies) - {"fast", "monthly"}
    ):
        raise ValueError("Select distinct fast/monthly strategies")
    if not 1 <= page_size <= 200:
        raise ValueError("page_size must be between 1 and 200")
    config = {
        "schema_version": 1,
        "username": lastfm.username,
        "from_unix": lower,
        "to_unix": upper,
        "page_size": page_size,
        "strategies": list(strategies),
        "reference_sha256": _sha256(reference),
        "reference_metadata_sha256": _sha256(reference_metadata),
        "python": platform.python_version(),
        "lastfm_export_version": version("lastfm-export"),
        "min_interval_secs": getattr(lastfm.http, "min_interval_secs", None),
        "benchmark_source_sha256": _sha256(Path(__file__)),
        "lastfm_source_sha256": {
            name: _sha256(Path(module.__file__))
            for name, module in (
                ("client", lastfm_module),
                ("http", http_module),
                ("pipeline", pipeline_module),
                ("windows", windows_module),
            )
        },
    }
    if out.exists():
        if not resume:
            raise FileExistsError("Choose a new benchmark directory or use --resume")
    else:
        if resume:
            raise FileNotFoundError("No benchmark directory to resume")
        out.mkdir(parents=True)
        _write_json(out / "manifest.json", config)
    if json.loads((out / "manifest.json").read_text(encoding="utf-8")) != config:
        raise ValueError("Benchmark configuration, reference or package source changed")
    lock = out / ".writer.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        report = {
            "status": "collecting",
            "config": config,
            "reference_metadata": {
                key: metadata.get(key)
                for key in (
                    "lastfm_export_version",
                    "record_count",
                    "from_unix",
                    "to_unix",
                )
            },
            "strategies": {},
        }
        for strategy in strategies:
            directory = out / strategy
            directory.mkdir(exist_ok=True)
            if isinstance(lastfm.http, BenchmarkHttpClient):
                lastfm.http.recorder.strategy = strategy
            checkpoints = []
            windows = (
                [(lower, upper)]
                if strategy == "fast"
                else list(
                    iter_utc_windows(from_unix=lower, to_unix=upper, period="month")
                )
            )
            for start, end in windows:
                stem = f"{start}-{end}"
                checkpoint_path = directory / f"{stem}.json"
                cached = _read_checkpoint(checkpoint_path)
                if cached is not None:
                    checkpoints.append(cached)
                    continue
                label = datetime.fromtimestamp(start, UTC).strftime("%Y-%m")
                notify(f"{strategy}: collecting {label} UTC")
                tracemalloc.start()
                started = time.perf_counter()
                try:
                    if strategy == "fast":

                        def on_page(page, count):
                            if page % 25 == 0:
                                notify(f"fast: {page} pages, {count:,} scrobbles")

                        records = export_scrobbles(
                            lastfm=lastfm,
                            from_unix=start,
                            to_unix=end,
                            page_size=page_size,
                            on_page=on_page,
                        )
                        reports, rejected, fallback = [], [], False
                    else:
                        records, reports, rejected, fallback = _collect_month(
                            lastfm, start, end, page_size, notify
                        )
                    checkpoint = _write_scrobbles(directory / f"{stem}.ndjson", records)
                    checkpoint.update(
                        from_unix=start,
                        to_unix=end,
                        reports=reports,
                        rejected_reports=rejected,
                        used_daily_fallback=fallback,
                        elapsed_seconds=time.perf_counter() - started,
                        peak_traced_python_bytes=tracemalloc.get_traced_memory()[1],
                    )
                finally:
                    tracemalloc.stop()
                _write_json(checkpoint_path, checkpoint)
                checkpoints.append(checkpoint)
                notify(f"{strategy}: saved {checkpoint['records']:,} scrobbles")
            notify(
                f"{strategy}: comparing event occurrences against the saved reference"
            )
            comparison = compare_histories(
                reference,
                [directory / item["file"] for item in checkpoints],
                from_unix=lower,
                to_unix=upper,
            )
            report["strategies"][strategy] = {
                "comparison": comparison,
                "checkpoints": checkpoints,
                "collection_elapsed_seconds": sum(
                    item["elapsed_seconds"] for item in checkpoints
                ),
                "peak_traced_python_bytes": max(
                    item["peak_traced_python_bytes"] for item in checkpoints
                ),
                "fallback_months": sum(
                    item["used_daily_fallback"] for item in checkpoints
                ),
                **_request_stats(out / "requests.ndjson", strategy),
            }
            _write_json(out / "report.json", report)
        if _sha256(reference) != config["reference_sha256"]:
            raise ValueError("Reference changed during the benchmark")
        report["status"] = "completed"
        report["completed_at"] = datetime.now(UTC).isoformat()
        report["limitations"] = [
            "Historical edits can differ from the saved reference.",
            "The old daily exporter excluded each day's final second.",
            "Memory measures traced Python allocations, not process RSS.",
            "Collection timings exclude interrupted attempts; request logs include their wire attempts.",
        ]
        _write_json(out / "report.json", report)
        return report
    finally:
        lock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Last.fm history export methods."
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Folder for benchmark results."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=DEFAULT_DATA_PATHS.raw_lastfm_scrobbles,
        help="Saved listening history to compare against.",
    )
    parser.add_argument(
        "--reference-metadata",
        type=Path,
        default=DEFAULT_DATA_PATHS.raw_lastfm_integrity,
        help="Integrity report for the saved history.",
    )
    parser.add_argument(
        "--username", help="Last.fm username (default: LASTFM_USERNAME)."
    )
    parser.add_argument(
        "--from-unix", type=int, help="Inclusive start timestamp in UTC seconds."
    )
    parser.add_argument(
        "--to-unix", type=int, help="Inclusive end timestamp in UTC seconds."
    )
    parser.add_argument(
        "--strategy",
        choices=("both", "fast", "monthly"),
        default="both",
        help="Export methods to compare (default: both).",
    )
    parser.add_argument(
        "--min-interval-secs",
        type=float,
        default=1.0,
        help="Minimum seconds between requests (default: 1).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an existing benchmark with the same settings.",
    )
    args = parser.parse_args()
    load_dotenv()
    username = args.username or os.getenv("LASTFM_USERNAME")
    key = os.getenv("LASTFM_API_KEY")
    if not username or not key:
        parser.error("Set LASTFM_USERNAME and LASTFM_API_KEY, or supply --username")
    # The run creates this directory; HTTP logging starts only after validation.
    http = BenchmarkHttpClient(
        log=args.out / "requests.ndjson", min_interval_secs=args.min_interval_secs
    )
    lastfm = LastFMClient(
        api_key=key,
        username=username,
        user_agent="sonora-acquisition-benchmark",
        http=http,
    )
    strategies = ("fast", "monthly") if args.strategy == "both" else (args.strategy,)
    run_benchmark(
        lastfm=lastfm,
        reference=args.reference,
        reference_metadata=args.reference_metadata,
        out=args.out,
        from_unix=args.from_unix,
        to_unix=args.to_unix,
        strategies=strategies,
        resume=args.resume,
        notify=lambda message: print(message, flush=True),
    )
    print(f"Report: {args.out / 'report.json'}")


if __name__ == "__main__":
    main()
