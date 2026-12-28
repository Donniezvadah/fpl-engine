"""Ensemble weights: fitted on recent walk-forward predictions, refreshed twice a week.

The ensemble averages several learners that make different mistakes. Equal weights
are hard to beat with data this noisy, so the fit is a non-negative least squares
pulled strongly toward equal weights: it can lean on a learner that has been doing
better, but one odd month cannot hand it the whole blend.

A new fit is only accepted if weights fitted without the latest gameweeks also held
up on those gameweeks. Otherwise the ensemble falls back to equal weights.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

LEARNERS = ("composed", "direct", "tweedie", "hurdle")
EQUAL_WEIGHTS = {name: 1.0 / len(LEARNERS) for name in LEARNERS}

CALIBRATION_PATH = Path("calibration") / "weights.json"
WINDOW_GWS = 38  # a season's worth, so weights do not chase short runs of form
HOLDOUT_GWS = 6
SHRINKAGE = 3.0  # strength of the pull toward equal weights
MAX_REGRESSION = 1.002  # tolerated holdout RMSE relative to equal weights
MIN_ROWS = 1500  # below this the fit is mostly noise: keep equal weights


def fit_weights(df: pd.DataFrame, shrinkage: float = SHRINKAGE) -> dict[str, float]:
    """Non-negative weights minimising squared error, shrunk toward equal weights.

    Squared error, not absolute error: points are skewed, and minimising absolute
    error targets the median, which underrates the hauls that decide a gameweek.
    """
    k, n = len(LEARNERS), len(df)
    ridge = np.sqrt(shrinkage * n)
    x = np.vstack([df[[f"{m}_xp" for m in LEARNERS]].to_numpy(float), ridge * np.eye(k)])
    y = np.concatenate([df["actual"].to_numpy(float), np.full(k, ridge / k)])
    return {m: float(w) for m, w in zip(LEARNERS, nnls(x, y)[0])}


def blend(df: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    return sum(weights[m] * df[f"{m}_xp"].to_numpy(float) for m in LEARNERS)


def rmse(df: pd.DataFrame, weights: dict[str, float]) -> float:
    return float(np.sqrt(np.mean((blend(df, weights) - df["actual"].to_numpy(float)) ** 2)))


def calibrate(df: pd.DataFrame, holdout_gws: int = HOLDOUT_GWS) -> dict:
    """`df`: walk-forward rows with season, event, actual and one `<learner>_xp` each."""
    order = df[["season", "event"]].drop_duplicates().sort_values(["season", "event"])
    recent = order.tail(holdout_gws)
    held = pd.MultiIndex.from_frame(df[["season", "event"]]).isin(pd.MultiIndex.from_frame(recent))
    train, test = df[~held], df[held]
    result = {
        "weights": dict(EQUAL_WEIGHTS),
        "accepted": False,
        "gameweeks": int(len(order)),
        "rows": int(len(df)),
        "through": f"{order.iloc[-1]['season']} GW{int(order.iloc[-1]['event'])}",
    }
    if len(train) < MIN_ROWS or test.empty:
        return result
    result["holdout_rmse"] = round(rmse(test, fit_weights(train)), 4)
    result["holdout_rmse_equal"] = round(rmse(test, EQUAL_WEIGHTS), 4)
    if result["holdout_rmse"] <= result["holdout_rmse_equal"] * MAX_REGRESSION:
        result["accepted"] = True
        result["weights"] = {m: round(w, 4) for m, w in fit_weights(df).items()}
    return result


def save(result: dict, path: Path = CALIBRATION_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    stamped = {"calibrated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **result}
    path.write_text(json.dumps(stamped, indent=2) + "\n", encoding="utf-8")
    return path


def load_weights(path: Path = CALIBRATION_PATH) -> dict[str, float]:
    """Calibrated weights, or equal weights if none are saved or the file is unusable."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))["weights"]
        weights = {m: float(saved[m]) for m in LEARNERS}
    except (OSError, ValueError, KeyError, TypeError):
        return dict(EQUAL_WEIGHTS)
    ok = all(0.0 <= w <= 1.0 for w in weights.values()) and 0.8 <= sum(weights.values()) <= 1.2
    return weights if ok else dict(EQUAL_WEIGHTS)
