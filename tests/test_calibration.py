"""Ensemble weights: shrinkage, the acceptance guard, and safe loading."""

import json

import numpy as np
import pandas as pd
import pytest

from fpl_engine.models import calibration as cal


def _frame(n_gws: int = 20, per_gw: int = 200, flip_last: int = 0) -> pd.DataFrame:
    """`composed` tracks the truth and the rest are noise; `flip_last` GWs reverse that."""
    rng = np.random.default_rng(0)
    parts = []
    for gw in range(1, n_gws + 1):
        truth = rng.gamma(2.0, 1.5, per_gw)
        good, bad = truth + rng.normal(0, 0.2, per_gw), rng.gamma(2.0, 1.5, per_gw)
        if gw > n_gws - flip_last:
            good, bad = bad, good
        parts.append(
            pd.DataFrame(
                {"season": "2026-27", "event": gw, "actual": truth, "composed_xp": good}
                | {f"{m}_xp": bad for m in ("direct", "tweedie", "hurdle")}
            )
        )
    return pd.concat(parts, ignore_index=True)


def test_better_learner_gains_weight_but_cannot_take_over():
    w = cal.fit_weights(_frame())
    assert w["composed"] > w["direct"]
    assert w["composed"] < 0.95
    assert all(v >= 0 for v in w.values())


def test_strong_shrinkage_returns_equal_weights():
    w = cal.fit_weights(_frame(), shrinkage=1e6)
    assert w == pytest.approx(cal.EQUAL_WEIGHTS, abs=1e-3)


def test_accepted_when_it_holds_up_on_the_latest_gameweeks():
    r = cal.calibrate(_frame())
    assert r["accepted"] and r["holdout_rmse"] < r["holdout_rmse_equal"]
    assert r["through"] == "2026-27 GW20"


def test_falls_back_to_equal_weights_when_the_fit_does_not_generalise():
    r = cal.calibrate(_frame(flip_last=6))
    assert not r["accepted"]
    assert r["weights"] == cal.EQUAL_WEIGHTS


def test_too_little_data_keeps_equal_weights():
    r = cal.calibrate(_frame(n_gws=8, per_gw=20))
    assert not r["accepted"] and r["weights"] == cal.EQUAL_WEIGHTS


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "c" / "weights.json"
    result = cal.calibrate(_frame())
    cal.save(result, path)
    assert cal.load_weights(path) == result["weights"]


@pytest.mark.parametrize(
    "content",
    [
        None,
        "not json",
        "[]",
        json.dumps({"weights": {"composed": 1.0}}),
        json.dumps({"weights": {m: 5.0 for m in cal.LEARNERS}}),
        json.dumps({"weights": {m: float("nan") for m in cal.LEARNERS}}),
    ],
)
def test_unusable_file_means_equal_weights(tmp_path, content):
    path = tmp_path / "weights.json"
    if content is not None:
        path.write_text(content)
    assert cal.load_weights(path) == cal.EQUAL_WEIGHTS
