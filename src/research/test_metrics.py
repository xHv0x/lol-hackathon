"""Unit tests for src/research/metrics.py on synthetic data only."""

from __future__ import annotations

import math

import numpy as np
import pytest
import statsmodels.api as sm

from src.research.metrics import (
    brier_score,
    calibration_intercept_slope,
    crps_normal,
    crps_samples,
    interval_coverage,
    log_loss,
    paired_series_bootstrap,
    per_game_brier_score,
    per_game_crps_normal,
    per_game_crps_samples,
    per_game_log_loss,
)


def test_log_loss_and_brier_match_hand_calculations():
    y = [1, 0, 1, 0]
    p = [0.8, 0.2, 0.5, 0.5]

    expected_ll = [
        -math.log(0.8),
        -math.log(0.8),
        -math.log(0.5),
        -math.log(0.5),
    ]
    assert per_game_log_loss(y, p) == pytest.approx(expected_ll)
    assert log_loss(y, p) == pytest.approx(sum(expected_ll) / 4.0)

    expected_brier = [0.04, 0.04, 0.25, 0.25]
    assert per_game_brier_score(y, p) == pytest.approx(expected_brier)
    assert brier_score(y, p) == pytest.approx(sum(expected_brier) / 4.0)


def test_log_loss_constant_half_is_ln2():
    assert log_loss([1, 0, 1, 1, 0], [0.5] * 5) == pytest.approx(math.log(2.0))


def test_calibration_perfect_and_matches_statsmodels():
    # Exact proportions: at p=0.2, 2 of 10 are 1; at p=0.8, 8 of 10 are 1.
    y_perf = [1] * 2 + [0] * 8 + [1] * 8 + [0] * 2
    p_perf = [0.2] * 10 + [0.8] * 10
    cal_perf = calibration_intercept_slope(y_perf, p_perf)
    assert cal_perf["intercept"] == pytest.approx(0.0, abs=1e-6)
    assert cal_perf["slope"] == pytest.approx(1.0, abs=1e-6)

    # Non-trivial miscalibrated example: verify exact match with statsmodels Logit.
    y_mis = np.array([0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1], dtype=float)
    p_mis = np.array([0.1, 0.2, 0.3, 0.35, 0.4, 0.55, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9])
    cal_mis = calibration_intercept_slope(y_mis, p_mis)

    logits = np.log(p_mis / (1.0 - p_mis))
    sm_fit = sm.Logit(y_mis, sm.add_constant(logits)).fit(disp=False)
    assert cal_mis["intercept"] == pytest.approx(float(sm_fit.params[0]), abs=1e-6)
    assert cal_mis["slope"] == pytest.approx(float(sm_fit.params[1]), abs=1e-6)


def test_calibration_handles_constant_prediction_and_single_class():
    cal_const = calibration_intercept_slope([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5])
    assert math.isnan(cal_const["intercept"])
    assert math.isnan(cal_const["slope"])

    cal_one_class = calibration_intercept_slope([1, 1, 1], [0.2, 0.5, 0.8])
    assert math.isnan(cal_one_class["intercept"])
    assert math.isnan(cal_one_class["slope"])


def test_crps_normal_hand_computed():
    # At y == mu (z = 0): CRPS = sigma * (sqrt(2) - 1) / sqrt(pi)
    sigma = 2.0
    expected_z0 = sigma * (math.sqrt(2.0) - 1.0) / math.sqrt(math.pi)
    assert crps_normal([5.0], [5.0], [sigma]) == pytest.approx(expected_z0, rel=1e-9)

    # Multiple observations
    vals = per_game_crps_normal([0.0, 2.0], [0.0, 2.0], [1.0, 2.0])
    expected_unit = (math.sqrt(2.0) - 1.0) / math.sqrt(math.pi)
    assert vals == pytest.approx([expected_unit, 2.0 * expected_unit], rel=1e-9)
    assert crps_normal([0.0, 2.0], [0.0, 2.0], [1.0, 2.0]) == pytest.approx(
        1.5 * expected_unit, rel=1e-9
    )

    with pytest.raises(ValueError, match="strictly positive"):
        crps_normal([0.0], [0.0], [0.0])


def test_crps_samples_hand_computed_and_converges_to_normal():
    # M = 1 reduces to MAE
    assert per_game_crps_samples([1.0, 5.0], [[3.0], [2.0]]) == pytest.approx([2.0, 3.0])

    # M = 2, samples = [0, 2], y = 1:
    # term1 = mean(|0-1|, |2-1|) = 1.0
    # term2 = (1 / (2 * 4)) * (|0-2| + |2-0|) = 4 / 8 = 0.5
    # CRPS = 1.0 - 0.5 = 0.5
    assert crps_samples([1.0], [[0.0, 2.0]]) == pytest.approx(0.5)

    # Large Gaussian sample should match closed-form normal CRPS closely
    rng = np.random.default_rng(123)
    mu, sigma, y = 1.5, 2.5, 3.0
    draws = rng.normal(loc=mu, scale=sigma, size=(1, 20000))
    assert crps_samples([y], draws) == pytest.approx(
        crps_normal([y], [mu], [sigma]), abs=0.02
    )


def test_interval_coverage():
    y = [0.0, 1.0, 2.0, 3.0, 4.0]
    lo = [0.0, 0.5, 2.5, 3.0, 5.0]
    hi = [1.0, 1.5, 3.5, 3.0, 6.0]
    # Included: 0.0 in [0,1], 1.0 in [0.5,1.5], 3.0 in [3,3] -> 3 of 5 = 0.6
    assert interval_coverage(y, lo, hi) == pytest.approx(0.6)

    with pytest.raises(ValueError, match="lower must be <= upper"):
        interval_coverage([1.0], [2.0], [1.0])


def test_paired_series_bootstrap_never_splits_series_and_is_deterministic():
    # Two series, each with 2 games whose diffs cancel (+10 and -10).
    # If any bootstrap resample ever split a series, some draws would be non-zero.
    series = ["S1", "S1", "S2", "S2"]
    scores_a = [10.0, 0.0, 10.0, 0.0]
    scores_b = [0.0, 10.0, 0.0, 10.0]
    res = paired_series_bootstrap(
        series, scores_a, scores_b, n_resamples=500, seed=7, return_samples=True
    )
    assert res["point_estimate"] == pytest.approx(0.0)
    assert res["ci_low"] == pytest.approx(0.0)
    assert res["ci_high"] == pytest.approx(0.0)
    assert np.all(res["samples"] == 0.0)
    assert res["n_games"] == 4
    assert res["n_series"] == 2

    # Unequal series lengths:
    # S1 has 1 game (diff = 0.0); S2 has 3 games (diffs = [1.0, 1.0, 1.0], sum = 3.0).
    # Drawing 2 series with replacement can only yield (S1,S1)->0.0, (S1,S2)->3/4, (S2,S2)->1.0.
    series2 = ["S1", "S2", "S2", "S2"]
    a2 = [0.0, 1.0, 1.0, 1.0]
    b2 = [0.0, 0.0, 0.0, 0.0]
    r1 = paired_series_bootstrap(
        series2, a2, b2, n_resamples=1000, seed=99, return_samples=True
    )
    r2 = paired_series_bootstrap(
        series2, a2, b2, n_resamples=1000, seed=99, return_samples=True
    )
    assert np.array_equal(r1["samples"], r2["samples"])
    assert set(np.round(r1["samples"], 12)) <= {0.0, 0.75, 1.0}
    assert r1["point_estimate"] == pytest.approx(0.75)
