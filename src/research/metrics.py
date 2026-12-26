"""Evaluation metrics and paired series bootstrap (PROTOCOL.md §6-7).

All binary and continuous scoring rules operate at the game level.
Model comparisons resample whole series so games within a series are never split.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import optimize, stats

DEFAULT_EPS: float = 1e-15
DEFAULT_BOOTSTRAP_RESAMPLES: int = 2000
DEFAULT_BOOTSTRAP_SEED: int = 42


def _as_1d_float(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if np.isnan(arr).any():
        raise ValueError(f"{name} contains NaN values")
    return arr


def _check_same_length(*arrays: tuple[str, np.ndarray]) -> None:
    lengths = {name: len(arr) for name, arr in arrays}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"Input arrays must have the same length, got {lengths}")


def _validate_binary_targets(y_true: np.ndarray) -> None:
    if not np.all((y_true == 0.0) | (y_true == 1.0)):
        raise ValueError("y_true must contain only 0 and 1 values")


def _clip_probs(p_pred: np.ndarray, eps: float) -> np.ndarray:
    if not (0.0 < eps < 0.5):
        raise ValueError(f"eps must be in (0, 0.5), got {eps}")
    return np.clip(p_pred, eps, 1.0 - eps)


def per_game_log_loss(
    y_true: Any,
    p_pred: Any,
    *,
    eps: float = DEFAULT_EPS,
) -> np.ndarray:
    """Binary log loss for each game."""
    y = _as_1d_float(y_true, "y_true")
    p = _as_1d_float(p_pred, "p_pred")
    _check_same_length(("y_true", y), ("p_pred", p))
    _validate_binary_targets(y)
    p_clipped = _clip_probs(p, eps)
    return -(y * np.log(p_clipped) + (1.0 - y) * np.log(1.0 - p_clipped))


def log_loss(
    y_true: Any,
    p_pred: Any,
    *,
    eps: float = DEFAULT_EPS,
) -> float:
    """Mean binary log loss across games."""
    return float(np.mean(per_game_log_loss(y_true, p_pred, eps=eps)))


def per_game_brier_score(y_true: Any, p_pred: Any) -> np.ndarray:
    """Squared error (Brier score) for each game."""
    y = _as_1d_float(y_true, "y_true")
    p = _as_1d_float(p_pred, "p_pred")
    _check_same_length(("y_true", y), ("p_pred", p))
    _validate_binary_targets(y)
    return (p - y) ** 2


def brier_score(y_true: Any, p_pred: Any) -> float:
    """Mean Brier score across games."""
    return float(np.mean(per_game_brier_score(y_true, p_pred)))


def calibration_intercept_slope(
    y_true: Any,
    p_pred: Any,
    *,
    eps: float = DEFAULT_EPS,
) -> dict[str, float]:
    """Fit logistic regression of y_true on logit(p_pred).

    Model: P(y = 1) = sigmoid(intercept + slope * logit(p_pred)).
    A perfectly calibrated model has intercept = 0 and slope = 1.

    Returns ``{"intercept": float, "slope": float}``. If ``y_true`` has only
    one class or ``logit(p_pred)`` is constant (zero variance), returns NaN
    for both parameters because the two-parameter logistic regression is
    unidentified.
    """
    y = _as_1d_float(y_true, "y_true")
    p = _as_1d_float(p_pred, "p_pred")
    _check_same_length(("y_true", y), ("p_pred", p))
    _validate_binary_targets(y)

    if np.unique(y).size < 2:
        return {"intercept": float("nan"), "slope": float("nan")}

    p_clipped = _clip_probs(p, eps)
    x = np.log(p_clipped / (1.0 - p_clipped))

    if float(np.std(x)) < 1e-12:
        return {"intercept": float("nan"), "slope": float("nan")}

    def neg_log_lik_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = params[0], params[1]
        eta = a + b * x
        # Numerically stable log(1 + exp(eta)) - y * eta
        nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        prob = 1.0 / (1.0 + np.exp(-np.clip(eta, -500.0, 500.0)))
        diff = prob - y
        grad = np.array([float(np.sum(diff)), float(np.sum(diff * x))], dtype=float)
        return nll, grad

    res = optimize.minimize(
        neg_log_lik_and_grad,
        x0=np.array([0.0, 1.0], dtype=float),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-10, "maxiter": 500},
    )
    if not res.success and float(np.max(np.abs(res.jac))) > 1e-4:
        return {"intercept": float("nan"), "slope": float("nan")}
    return {"intercept": float(res.x[0]), "slope": float(res.x[1])}


def per_game_crps_normal(y_true: Any, mu: Any, sigma: Any) -> np.ndarray:
    """Closed-form CRPS for Gaussian predictive distributions N(mu, sigma^2)."""
    y = _as_1d_float(y_true, "y_true")
    m = _as_1d_float(mu, "mu")
    s = _as_1d_float(sigma, "sigma")
    _check_same_length(("y_true", y), ("mu", m), ("sigma", s))
    if np.any(s <= 0.0):
        raise ValueError("sigma must be strictly positive")

    z = (y - m) / s
    cdf_z = stats.norm.cdf(z)
    pdf_z = stats.norm.pdf(z)
    return s * (z * (2.0 * cdf_z - 1.0) + 2.0 * pdf_z - 1.0 / math.sqrt(math.pi))


def crps_normal(y_true: Any, mu: Any, sigma: Any) -> float:
    """Mean CRPS for Gaussian predictive distributions."""
    return float(np.mean(per_game_crps_normal(y_true, mu, sigma)))


def per_game_crps_samples(y_true: Any, samples: Any) -> np.ndarray:
    """Empirical CRPS for predictive sample ensembles.

    Parameters
    ----------
    y_true:
        1D array of observed outcomes of length N.
    samples:
        2D array of shape (N, M) containing M predictive draws per observation.
    """
    y = _as_1d_float(y_true, "y_true")
    s = np.asarray(samples, dtype=float)
    if s.ndim != 2:
        raise ValueError(f"samples must be 2-dimensional (N, M), got shape {s.shape}")
    if s.shape[0] != y.shape[0]:
        raise ValueError(
            f"samples first dimension ({s.shape[0]}) must match len(y_true) ({y.shape[0]})"
        )
    if s.shape[1] == 0:
        raise ValueError("samples must have at least 1 draw per observation")
    if np.isnan(s).any():
        raise ValueError("samples contains NaN values")

    n_draws = s.shape[1]
    term1 = np.mean(np.abs(s - y[:, None]), axis=1)

    # Exact O(M log M) computation of (1 / (2 M^2)) * sum_{i,j} |x_i - x_j|
    s_sorted = np.sort(s, axis=1)
    weights = (2.0 * np.arange(n_draws, dtype=float) - n_draws + 1.0) / (n_draws * n_draws)
    term2 = s_sorted @ weights
    return term1 - term2


def crps_samples(y_true: Any, samples: Any) -> float:
    """Mean empirical CRPS across observations."""
    return float(np.mean(per_game_crps_samples(y_true, samples)))


def interval_coverage(y_true: Any, lower: Any, upper: Any) -> float:
    """Fraction of observations falling inside [lower, upper] (inclusive)."""
    y = _as_1d_float(y_true, "y_true")
    lo = _as_1d_float(lower, "lower")
    hi = _as_1d_float(upper, "upper")
    _check_same_length(("y_true", y), ("lower", lo), ("upper", hi))
    if np.any(lo > hi):
        raise ValueError("lower must be <= upper for all observations")
    return float(np.mean((y >= lo) & (y <= hi)))


def paired_series_bootstrap(
    series_ids: Any,
    scores_a: Any,
    scores_b: Any,
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
    return_samples: bool = False,
) -> dict[str, Any]:
    """Paired bootstrap of mean(scores_a - scores_b), resampling whole series.

    Each bootstrap replicate draws K series with replacement (where K is the
    number of distinct series) and computes the per-game mean difference across
    all games in the drawn series. Games within the same series are always
    included or excluded together.

    For loss metrics (log loss, Brier, CRPS), a negative difference means
    model A is better (lower loss) than model B.
    """
    a = _as_1d_float(scores_a, "scores_a")
    b = _as_1d_float(scores_b, "scores_b")
    s_arr = np.asarray(series_ids)
    if s_arr.ndim != 1:
        raise ValueError(f"series_ids must be 1-dimensional, got shape {s_arr.shape}")
    _check_same_length(("series_ids", s_arr), ("scores_a", a), ("scores_b", b))
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    diffs = a - b
    point_estimate = float(np.mean(diffs))

    # Group by unique series in sorted order for determinism.
    unique_series, inverse = np.unique(s_arr, return_inverse=True)
    n_series = int(unique_series.size)
    series_diff_sums = np.bincount(inverse, weights=diffs, minlength=n_series)
    series_counts = np.bincount(inverse, minlength=n_series).astype(float)

    rng = np.random.default_rng(seed)
    draw_idx = rng.integers(0, n_series, size=(n_resamples, n_series))
    boot_sums = series_diff_sums[draw_idx].sum(axis=1)
    boot_counts = series_counts[draw_idx].sum(axis=1)
    boot_means = boot_sums / boot_counts

    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    std_error = float(np.std(boot_means, ddof=1)) if n_resamples > 1 else 0.0

    result: dict[str, Any] = {
        "point_estimate": point_estimate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "std_error": std_error,
        "n_games": int(diffs.size),
        "n_series": n_series,
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "alpha": float(alpha),
    }
    if return_samples:
        result["samples"] = boot_means
    return result
