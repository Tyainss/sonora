import numpy as np
import polars as pl
import pytest

from sonora.similarity.behavioral.screening import ceiling, choose, replay
from sonora.similarity.behavioral.screening_report import coverage, restricted
from sonora.similarity.behavioral.splits import prepare_evaluation


def test_paid_rejection_and_partial_download():
    profiles = [np.arange(500), np.arange(500, 1001), np.arange(1002)]
    support = np.zeros(1002, dtype=int)
    support[:500] = 1

    def run(policy, budget=5):
        return replay([0], [1, 2], profiles, support, policy, budget)

    expected = [
        ("screen", None),
        ("screen", None),
        ("repeat", None),
        ("fetch", None),
        ("fetch", 2),
    ]
    assert run("coverage500") == expected
    assert run("coverage500", 4) == expected[:4]
    assert run("coverage500_reuse") == expected[:2] + expected[3:]
    assert run("direct", 2) == [("fetch", None), ("fetch", 1)]
    assert support.sum() == 500


def test_complete_page_and_short_preview():
    profiles = [np.arange(20), np.arange(21)]
    initial = np.zeros(21, dtype=int)
    assert replay([], range(2), profiles, initial, "coverage20", 3) == [
        ("complete_preview", 0),
        ("screen", None),
        ("repeat", 1),
    ]
    assert replay([], range(2), profiles, initial, "coverage500", 2) == [
        ("complete_preview", 0),
        ("complete_preview", 1),
    ]


def test_hidden_tail_cannot_change_selection():
    initial = np.zeros(2000, dtype=int)
    initial[0] = 1
    for tail in (np.arange(1000, 1010), np.arange(1000, 2000)):
        rows = [np.arange(510), np.concatenate([np.arange(500, 1000), tail])]
        assert replay([], range(2), rows, initial, "coverage500", 4)[-1] == ("fetch", 0)
    previews = [np.arange(5), np.arange(5, 10)]
    assert choose(previews, [previews[0]], initial, "diversity500") == 1
    assert choose(previews, [previews[0]], initial, "coverage500") == 0


def test_ceiling_has_no_free_profiles():
    profiles = [np.arange(501), np.arange(300)]
    assert ceiling(range(2), profiles, np.ones(501), 3).tolist() == [0, 300, 501, 801]


def test_targets_stay_fixed_and_holdouts_are_rejected():
    data = prepare_evaluation(
        pl.DataFrame(
            {
                "user_id": [str(i) for i in range(25)],
                "artist_id": ["a"] * 25,
                "listens": [12] * 25,
                "active_days": [2] * 25,
            }
        )
    )
    train = data.training(0)["user_id"].to_list()
    sample = restricted(data, {0: train[:17]})
    assert sample.queries is data.queries
    assert sample.interactions is data.interactions
    assert sample.training(0).height == 17
    held = next(iter(set(data.interactions["user_id"]) - set(train)))
    with pytest.raises(ValueError):
        restricted(data, {0: [held]}).training(0)
    run = pl.DataFrame({"fold": [0], "selected": [train[:17]]})
    assert coverage(data, run)["served"].item() == 0
