"""Tests for src/research/recovery.py on made-up data (no project data needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.research.draft_models import build_draft_design
from src.research.recovery import (
    bootstrap_logit,
    cluster_logit,
    combined_verdict,
    fit_logit,
    h_design,
    matched_p_resilience,
    verdict_positive,
    win_prob_behind,
)


def _toy(n_games: int = 3000, n_champs: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    champs = [f"c{i:02d}" for i in range(n_champs)]
    rows, acts = [], []
    for gi in range(n_games):
        key = (f"s{gi // 3}", "1", f"g{gi}")
        rows.append({"series_id": key[0], "session": key[1], "game_id": key[2],
                     "lineup_elo_diff": float(rng.normal(0, 60))})
        for j, c in enumerate(rng.choice(n_champs, size=10, replace=False)):
            acts.append({"series_id": key[0], "session": key[1], "game_id": key[2], "action_type": "pick",
                         "side": "blue" if j < 5 else "red", "champion_id": champs[c]})
    labels = pd.DataFrame({"champion_id": champs,
                           "scaling": rng.integers(1, 4, n_champs).astype(float),
                           "engage": rng.integers(0, 3, n_champs).astype(float),
                           "hard_cc": rng.integers(0, 3, n_champs).astype(float)})
    design = build_draft_design(pd.DataFrame(rows), pd.DataFrame(acts), labels=labels)
    g15 = rng.normal(0, 2000, n_games)
    return pd.DataFrame(rows), design, g15, rng


def _simulate(design, g15, rng, theta_tilt):
    Z, names = h_design(design, g15)
    coef = dict(intercept=0.1, rating=0.7, g15=0.6, engage_diff=0.0, engage_tilt=theta_tilt)
    eta = Z @ np.array([coef[n] for n in names])
    return (rng.random(len(eta)) < 1 / (1 + np.exp(-eta))).astype(float), names


def test_tilt_column_is_zero_for_the_team_ahead():
    _, design, _, _ = _toy(n_games=200)
    g = np.full(design.n_games, 1500.0)  # blue ahead everywhere
    Z, names = h_design(design, g)
    tilt = Z[:, names.index("engage_tilt")]
    zr = design.team_labels_red[:, 1] - design.label_centers["engage"]
    assert np.allclose(tilt, -zr * 1.5)  # only red's (the behind team's) term


def test_planted_engage_tilt_is_recovered_and_supported():
    games, design, g15, rng = _toy(seed=1)
    y, names = _simulate(design, g15, rng, theta_tilt=1.2)
    Z, _ = h_design(design, g15)
    cl = cluster_logit(Z, y, games["series_id"].to_numpy(), names)
    assert cl["engage_tilt"]["est"] == pytest.approx(1.2, abs=0.5)
    assert verdict_positive(cl["engage_tilt"]["lo"], cl["engage_tilt"]["hi"], cl["engage_tilt"]["est"]) == "supported"


def test_no_tilt_gives_interval_around_zero_mostly():
    supported = 0
    for s in range(10):
        games, design, g15, rng = _toy(n_games=1500, seed=10 + s)
        y, names = _simulate(design, g15, rng, theta_tilt=0.0)
        Z, _ = h_design(design, g15)
        cl = cluster_logit(Z, y, games["series_id"].to_numpy(), names)
        supported += cl["engage_tilt"]["lo"] > 0
    assert supported <= 2


def test_fit_logit_matches_statsmodels():
    games, design, g15, rng = _toy(n_games=1500, seed=3)
    y, names = _simulate(design, g15, rng, theta_tilt=0.5)
    Z, _ = h_design(design, g15)
    cl = cluster_logit(Z, y, games["series_id"].to_numpy(), names)
    th = fit_logit(Z, y)
    assert np.allclose(th, [cl[n]["est"] for n in names], atol=1e-4)


def test_bootstrap_resamples_series_and_is_reproducible():
    games, design, g15, rng = _toy(n_games=600, seed=4)
    y, _ = _simulate(design, g15, rng, theta_tilt=0.0)
    Z, _ = h_design(design, g15)
    a = bootstrap_logit(Z, y, games["series_id"].to_numpy(), n_boot=5, seed=7)
    b = bootstrap_logit(Z, y, games["series_id"].to_numpy(), n_boot=5, seed=7)
    assert np.allclose(a, b)


def test_win_prob_behind_is_side_symmetric_and_engage_helps_with_positive_tilt():
    theta = dict(intercept=0.2, rating=0.7, g15=0.6, engage_diff=0.0, engage_tilt=0.5)
    base = win_prob_behind(theta, 2000, 0.0)
    # With no side advantage the average equals the plain logistic
    th0 = dict(theta, intercept=0.0)
    assert win_prob_behind(th0, 2000, 0.0) == pytest.approx(1 / (1 + np.exp(1.2)))
    assert win_prob_behind(theta, 2000, 0.3) > base
    assert win_prob_behind(dict(theta, engage_tilt=0.0), 2000, 0.3) == pytest.approx(base)
    assert matched_p_resilience(theta, np.array([1000.0, 3000.0]), 0.3) > matched_p_resilience(theta, np.array([1000.0, 3000.0]), -0.3)


def test_verdicts():
    assert verdict_positive(0.1, 0.9, 0.5) == "supported"
    assert verdict_positive(-0.1, 0.9, 0.4) == "inconclusive"
    assert verdict_positive(-0.9, -0.1, -0.5) == "not supported"
    assert verdict_positive(-0.5, 0.3, -0.1) == "not supported"
    assert combined_verdict("supported", "supported") == "supported"
    assert combined_verdict("supported", "inconclusive").startswith("borderline")


def test_rating_x_deficit_column_sign():
    _, design, _, _ = _toy(n_games=50)
    g = np.full(design.n_games, -2000.0)
    Z, names = h_design(design, g, rating_x_deficit=True)
    col = Z[:, names.index("rating_x_deficit")]
    assert np.allclose(col, design.elo_diff / 400 * 2.0)
