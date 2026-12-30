"""Replay paid artist previews against direct acquisition on the detailed pilot."""

import argparse
import json
from itertools import batched
from pathlib import Path

import numpy as np
import polars as pl

from sonora.data.paths import DEFAULT_MULTI_USER_PATHS, DataPaths
from sonora.similarity.behavioral.dataset import digest, load_interactions
from sonora.similarity.behavioral.splits import prepare_evaluation

OUTPUT = Path(".cache/artist-screening")
BUDGETS = (16, 32, 48)
# A separate preview requires a fresh strict collection for multipage rankings.
POLICIES = {
    "direct": (0, False),
    "coverage20": (20, False),
    "coverage500": (500, False),
    "diversity500": (500, False),
    "combined500": (500, False),
    "coverage500_reuse": (500, True),
}


def choose(previews, known, support, policy):
    """Only preview artists and already acquired libraries are visible here."""

    def score(i):
        preview = previews[i]
        hits = np.count_nonzero(support[preview] == 1)
        if policy.startswith("coverage"):
            return hits
        # Fraction absent from the closest equally sized library prefix.
        size = len(preview)
        overlap = max((len(set(preview) & set(row[:size])) for row in known), default=0)
        diversity = 1 - overlap / size
        return diversity if policy == "diversity500" else hits * diversity

    return max(range(len(previews)), key=score)


def replay(base, pool, profiles, initial, policy, budget):
    """Return one event per request. Credit only finished profiles."""
    width, reuse = POLICIES[policy]
    support = initial.copy()
    known = [profiles[i] for i in base]
    events = []

    def add(i):
        known.append(profiles[i])
        support[profiles[i]] += 1

    for batch in batched(pool, 2 if width else 1):
        choices = []
        previews = []
        for i in batch:
            if width:
                preview = profiles[i][:width]
                complete = len(profiles[i]) <= width
                events.append(
                    (
                        "complete_preview" if complete else "screen",
                        i if complete else None,
                    )
                )
                if complete:
                    add(i)
                else:
                    previews.append(preview)
                    choices.append(i)
                if len(events) == budget:
                    return events
            else:
                choices.append(i)
        if not choices:
            continue
        i = choices[choose(previews, known, support, policy)] if width else choices[0]
        pages = (len(profiles[i]) + 499) // 500
        for page in range(int(reuse), pages):
            kind = "repeat" if width and page == 0 else "fetch"
            events.append((kind, i if page == pages - 1 else None))
            if len(events) == budget:
                return events
        add(i)
    return events


def ceiling(pool, profiles, initial, budget):
    """Optimistic knapsack bound for second listeners. Overlapping gains count twice."""
    best = np.zeros(budget + 1, dtype=int)
    for i in pool:
        cost = (len(profiles[i]) + 499) // 500
        if cost <= budget:
            hits = np.count_nonzero(initial[profiles[i]] == 1)
            best[cost:] = np.maximum(best[cost:], best[:-cost] + hits)
    return best


def simulate(training, seed):
    # Local integer IDs avoid allocating an artist-by-artist matrix.
    ids, artists = np.unique(training["artist_id"].to_numpy(), return_inverse=True)
    users, idx = np.unique(training["user_id"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(users))
    base, pool = order[:16], order[16:]
    plays = training["listens"].to_numpy()
    profiles = []
    for i in range(len(users)):
        rows = np.flatnonzero(idx == i)
        ranked = np.lexsort((rng.random(len(rows)), -plays[rows].astype(int)))
        profiles.append(artists[rows[ranked]])
    initial = np.bincount(
        np.concatenate([profiles[i] for i in base]), minlength=len(ids)
    )
    upper = ceiling(pool, profiles, initial, max(BUDGETS))
    # Full-library Jaccard is an outcome only, independent of preview scoring.
    libraries = [set(p) for p in profiles]
    closest = {}
    for policy in POLICIES:
        events = replay(base, pool, profiles, initial, policy, max(BUDGETS))
        for budget in BUDGETS:
            if len(events) < budget:
                raise ValueError(f"Pool exhausted for {policy} before {budget}")
            spent = events[:budget]
            acquired = [i for _, i in spent if i is not None]
            support = initial.copy()
            distances = []
            for i in acquired:
                if i not in closest:
                    closest[i] = max(
                        len(libraries[i] & libraries[j])
                        / len(libraries[i] | libraries[j])
                        for j in base
                    )
                distances.append(1 - closest[i])
                support[profiles[i]] += 1
            yield {
                "seed": seed,
                "policy": policy,
                "budget": budget,
                "selected": users[list(base) + acquired].tolist(),
                "screens": sum(kind == "screen" for kind, _ in spent),
                "repeats": sum(kind == "repeat" for kind, _ in spent),
                "additions": len(acquired),
                "interactions": int((support - initial).sum()),
                "second": int(((initial == 1) & (support >= 2)).sum()),
                "ceiling": int(upper[budget]),
                "five": int(((initial > 0) & (initial < 5) & (support >= 5)).sum()),
                "ten": int(((initial > 0) & (initial < 10) & (support >= 10)).sum()),
                "new": int(((initial == 0) & (support > 0)).sum()),
                "new_shared": int(((initial == 0) & (support >= 2)).sum()),
                "distance": float(np.mean(distances)) if distances else None,
            }


def pilot():
    snapshot = DEFAULT_MULTI_USER_PATHS.data_dir / "pilot_snapshot"
    pairs, meta = load_interactions(DataPaths(snapshot))
    return prepare_evaluation(pairs), meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    out = parser.parse_args().output
    if (
        out.resolve().is_relative_to(DEFAULT_MULTI_USER_PATHS.data_dir.resolve())
        or out.exists()
    ):
        parser.error("Choose a fresh directory outside multi-user data")
    data, meta = pilot()
    rows = []
    for fold in range(5):
        training = data.training(fold)
        for seed in range(16):
            rows.extend(dict(fold=fold, **r) for r in simulate(training, seed))
        print(f"Finished fold {fold}", flush=True)
    results = pl.DataFrame(rows)
    out.mkdir(parents=True)
    data.assignments.write_parquet(out / "assignments.parquet")
    results.write_parquet(out / "runs.parquet")
    meta.update(
        seed=data.seed, queries=data.queries.height, code=digest(Path(__file__))
    )
    (out / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
