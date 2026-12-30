"""Tests for src/research/exposure.py on made-up data (no project data needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.research.draft_models import F0LocationModel, F1LocationModel, F2LocationModel, build_draft_design
from src.research.exposure import (
    calibration_slope,
    constant_predictions,
    crps_gain,
    h1_coefficients,
    point_metrics,
    rolling_predictions,
    shuffle_draft_rows,
    tune_penalty,
    verdict_gain,
    verdict_negative_coef,
)


def _toy(n_games: int = 900, n_champs: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    champs = [f"c{i:02d}" for i in range(n_champs)]
    rows, acts = [], []
    for gi in range(n_games):
        key = (f"s{gi // 3}", "1", f"g{gi}")
        rows.append({"series_id": key[0], "session": key[1], "game_id": key[2],
                     "lineup_elo_diff": float(rng.normal(0, 60)), "block": 1 + gi * 9 // n_games})
        for j, c in enumerate(rng.choice(n_champs, size=10, replace=False)):
            acts.append({"series_id": key[0], "session": key[1], "game_id": key[2], "action_type": "pick",
                         "side": "blue" if j < 5 else "red", "champion_id": champs[c]})
    games = pd.DataFrame(rows)
    labels = pd.DataFrame({"champion_id": champs,
                           "scaling": rng.integers(1, 4, n_champs).astype(float),
                           "engage": rng.integers(0, 3, n_champs).astype(float),
                           "hard_cc": rng.integers(0, 3, n_champs).astype(float)})
    design = build_draft_design(games, pd.DataFrame(acts), labels=labels)
    return games, design, rng


def test_rolling_predictions_use_only_earlier_blocks():
    games, design, rng = _toy()
    blocks = games["block"].to_numpy()
    y = rng.normal(0, 2000, design.n_games)
    mu1, _ = rolling_predictions(design, y, blocks, F0LocationModel)
    # Changing outcomes in block 9 must not change predictions for blocks 3-9.
    y2 = y.copy()
    y2[blocks == 9] += 1e6
    mu2, _ = rolling_predictions(design, y2, blocks, F0LocationModel)
    scored = np.isin(blocks, range(3, 10))
    assert np.allclose(mu1[scored], mu2[scored])
    assert np.isnan(mu1[blocks <= 2]).all()


def test_constant_predictions_are_training_moments():
    games, design, rng = _toy()
    blocks = games["block"].to_numpy()
    y = rng.normal(100, 2000, design.n_games)
    mu, sd = constant_predictions(y, blocks)
    b = 6
    assert mu[blocks == b][0] == pytest.approx(y[blocks < b].mean())
    assert sd[blocks == b][0] == pytest.approx(y[blocks < b].std(ddof=1))


def test_tune_penalty_uses_tuning_blocks_only_and_prefers_shrinkage_under_noise():
    games, design, rng = _toy()
    blocks = games["block"].to_numpy()
    y = rng.normal(0, 2000, design.n_games)
    lam, scores = tune_penalty(design, y, blocks, F2LocationModel)
    assert lam >= 30.0
    y2 = y.copy()
    y2[np.isin(blocks, (6, 7, 8, 9))] = 0.0  # confirmation outcomes must not matter
    lam2, scores2 = tune_penalty(design, y2, blocks, F2LocationModel)
    assert lam2 == lam and scores2 == scores


def test_planted_scaling_effect_is_detected_by_h1_and_f1():
    games, design, rng = _toy(n_games=1800, seed=3)
    blocks = games["block"].to_numpy()
    y = -900.0 * design.X_label_diff[:, 0] + 4.0 * design.elo_diff + rng.normal(0, 1900, design.n_games)
    conf = np.isin(blocks, (6, 7, 8, 9))
    coef = h1_coefficients(design.subset(np.where(conf)[0]), y[conf])
    assert coef[0] == pytest.approx(-900.0, rel=0.35)
    mu0, sd0 = rolling_predictions(design, y, blocks, F0LocationModel)
    mu1, sd1 = rolling_predictions(design, y, blocks, F1LocationModel)
    gain = crps_gain(y[conf], mu0[conf], sd0[conf], mu1[conf], sd1[conf], games["series_id"].to_numpy()[conf])
    assert gain["gain"] > 0


def test_shuffle_keeps_rating_and_moves_whole_drafts():
    _, design, _ = _toy(n_games=50)
    sh = shuffle_draft_rows(design, np.random.default_rng(1))
    assert np.array_equal(sh.elo_diff, design.elo_diff)
    assert sorted(map(tuple, sh.blue_picks)) == sorted(map(tuple, design.blue_picks))
    # labels follow their picks
    i = 7
    j = [k for k in range(design.n_games) if np.array_equal(design.blue_picks[k], sh.blue_picks[i])
         and np.array_equal(design.red_picks[k], sh.red_picks[i])][0]
    assert np.allclose(sh.X_label_diff[i], design.X_label_diff[j])


def test_verdict_rules():
    assert verdict_gain({"gain": 5, "lo": 1, "hi": 9}, 1.0) == "supported"
    assert verdict_gain({"gain": 5, "lo": 1, "hi": 9}, 1.5) == "inconclusive"
    assert verdict_gain({"gain": 2, "lo": -1, "hi": 5}, 1.0) == "inconclusive"
    assert verdict_gain({"gain": -2, "lo": -5, "hi": 1}, 1.0) == "not supported"
    assert verdict_negative_coef(-500, -900, -100) == "supported"
    assert verdict_negative_coef(-500, -900, 100) == "inconclusive"
    assert verdict_negative_coef(100, -300, 500) == "not supported"


def test_point_metrics_and_calibration_slope():
    rng = np.random.default_rng(9)
    mu = rng.normal(0, 1000, 5000)
    y = mu + rng.normal(0, 1000, 5000)
    m = point_metrics(y, mu, np.full(5000, 1000.0))
    assert m["coverage80"] == pytest.approx(0.80, abs=0.02)
    assert calibration_slope(y, mu) == pytest.approx(1.0, abs=0.05)
    assert calibration_slope(y, 2 * mu) == pytest.approx(0.5, abs=0.03)
