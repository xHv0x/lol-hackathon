"""Simulation engine for C0 power check (BRIEF_C0_POWER_CHECK.md §1, §3, §4).

Uses real development drafts, ratings, blocks and series (Draft universe,
blocks 1–9; vault is never read) with simulated G15 and win outcomes. Real
outcomes are read ONLY for blocks 1–5 and ONLY once to estimate the base
parameters.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from src.research.draft_models import (
    ELO_SCALE,
    G15_SCALE,
    DraftDesign,
    _sigmoid,
)

BASE_SEED: int = 20261229
ZERO_N_REPS: int = 100
DEFAULT_N_REPS: int = 50
T3_MIN_COOCCUR: int = 15
T3_N_SYNERGY_PAIRS: int = 10
T3_N_COUNTER_PAIRS: int = 10
WIN_SERIES_SD_GRID: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8)


@dataclass(frozen=True)
class ScenarioSpec:
    """Definition of one C0 simulation scenario."""

    scenario_id: int
    name: str
    truth: str  # "zero", "T1", "T2", "T3"
    kind: str  # "zero", "L", "S", "R", "W"
    size: float
    size_label: str
    is_decision_size: bool
    n_reps: int
    phase: int  # 1 (zero, T2, T3) or 2 (T1)


ALL_SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(0, "zero", "zero", "zero", 0.0, "0", True, ZERO_N_REPS, 1),
    # T1: label-aligned (Phase 2)
    ScenarioSpec(1, "T1_L_250", "T1", "L", 250.0, "250g", False, DEFAULT_N_REPS, 2),
    ScenarioSpec(2, "T1_L_500", "T1", "L", 500.0, "500g", True, DEFAULT_N_REPS, 2),
    ScenarioSpec(3, "T1_L_1000", "T1", "L", 1000.0, "1000g", False, DEFAULT_N_REPS, 2),
    ScenarioSpec(4, "T1_S_10", "T1", "S", 0.10, "10%", False, DEFAULT_N_REPS, 2),
    ScenarioSpec(5, "T1_S_15", "T1", "S", 0.15, "15%", True, DEFAULT_N_REPS, 2),
    ScenarioSpec(6, "T1_S_20", "T1", "S", 0.20, "20%", False, DEFAULT_N_REPS, 2),
    ScenarioSpec(7, "T1_R_5", "T1", "R", 5.0, "5pp", False, DEFAULT_N_REPS, 2),
    ScenarioSpec(8, "T1_R_7.5", "T1", "R", 7.5, "7.5pp", True, DEFAULT_N_REPS, 2),
    ScenarioSpec(9, "T1_R_10", "T1", "R", 10.0, "10pp", False, DEFAULT_N_REPS, 2),
    # T2: champion-specific (Phase 1)
    ScenarioSpec(10, "T2_L_250", "T2", "L", 250.0, "250g", False, DEFAULT_N_REPS, 1),
    ScenarioSpec(11, "T2_L_500", "T2", "L", 500.0, "500g", True, DEFAULT_N_REPS, 1),
    ScenarioSpec(12, "T2_L_1000", "T2", "L", 1000.0, "1000g", False, DEFAULT_N_REPS, 1),
    ScenarioSpec(13, "T2_S_10", "T2", "S", 0.10, "10%", False, DEFAULT_N_REPS, 1),
    ScenarioSpec(14, "T2_S_15", "T2", "S", 0.15, "15%", True, DEFAULT_N_REPS, 1),
    ScenarioSpec(15, "T2_S_20", "T2", "S", 0.20, "20%", False, DEFAULT_N_REPS, 1),
    ScenarioSpec(16, "T2_R_5", "T2", "R", 5.0, "5pp", False, DEFAULT_N_REPS, 1),
    ScenarioSpec(17, "T2_R_7.5", "T2", "R", 7.5, "7.5pp", True, DEFAULT_N_REPS, 1),
    ScenarioSpec(18, "T2_R_10", "T2", "R", 10.0, "10pp", False, DEFAULT_N_REPS, 1),
    # T3: interaction pairs (Phase 1)
    ScenarioSpec(19, "T3_L_250", "T3", "L", 250.0, "250g/pair", False, DEFAULT_N_REPS, 1),
    ScenarioSpec(20, "T3_L_500", "T3", "L", 500.0, "500g/pair", True, DEFAULT_N_REPS, 1),
    ScenarioSpec(21, "T3_W_5", "T3", "W", 5.0, "5pp/pair", False, DEFAULT_N_REPS, 1),
    ScenarioSpec(22, "T3_W_10", "T3", "W", 10.0, "10pp/pair", True, DEFAULT_N_REPS, 1),
)

SCENARIOS_BY_NAME: dict[str, ScenarioSpec] = {s.name: s for s in ALL_SCENARIOS}


@dataclass(frozen=True)
class BaseParameters:
    """Frozen base simulation parameters estimated once on blocks 1–5."""

    mu0: float
    mu1: float  # per raw Elo point
    sigma: float  # game-level G15 noise SD (after removing series-team u)
    sigma_u: float  # per-team per-series G15 random-effect SD
    a0: float
    a1: float  # per raw Elo point
    b: float  # per 1,000 G15 gold
    sigma_v: float  # per-team per-series win-logit random-effect SD
    n_games: int
    n_series: int
    n_within_series_pairs: int
    g15_total_resid_sd: float
    g15_within_series_cov: float
    win_within_series_pearson_corr: float
    win_sigma_v_sim_corrs: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BaseParameters:
        return cls(
            mu0=float(data["mu0"]),
            mu1=float(data["mu1"]),
            sigma=float(data["sigma"]),
            sigma_u=float(data["sigma_u"]),
            a0=float(data["a0"]),
            a1=float(data["a1"]),
            b=float(data["b"]),
            sigma_v=float(data["sigma_v"]),
            n_games=int(data["n_games"]),
            n_series=int(data["n_series"]),
            n_within_series_pairs=int(data["n_within_series_pairs"]),
            g15_total_resid_sd=float(data["g15_total_resid_sd"]),
            g15_within_series_cov=float(data["g15_within_series_cov"]),
            win_within_series_pearson_corr=float(data["win_within_series_pearson_corr"]),
            win_sigma_v_sim_corrs={
                str(k): float(v) for k, v in data["win_sigma_v_sim_corrs"].items()
            },
        )


def make_rep_rng(
    scenario_id: int,
    rep_idx: int,
    *,
    base_seed: int = BASE_SEED,
    stream: int = 0,
) -> np.random.Generator:
    """Deterministic RNG per ``(scenario_id, rep_idx, stream)``."""
    ss = np.random.SeedSequence([int(base_seed), int(scenario_id), int(rep_idx), int(stream)])
    return np.random.default_rng(ss)


def make_rep_int_seed(
    scenario_id: int,
    rep_idx: int,
    *,
    base_seed: int = BASE_SEED,
    stream: int = 1,
) -> int:
    """Deterministic 31-bit integer seed for bootstrap or L-BFGS initialization."""
    ss = np.random.SeedSequence([int(base_seed), int(scenario_id), int(rep_idx), int(stream)])
    return int(ss.generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)


def _within_series_pairs(
    series_ids: Sequence[Any] | np.ndarray,
    blue_team_ids: Sequence[Any] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return arrays ``(idx_i, idx_j, side_sign)`` for all unordered within-series pairs.

    ``side_sign[k] == +1.0`` when the same team is on blue in both games, and
    ``-1.0`` when the two teams swapped sides between games.
    """
    s_arr = np.asarray(series_ids, dtype=object)
    b_arr = np.asarray(blue_team_ids, dtype=object)
    by_series: dict[Any, list[int]] = {}
    for idx, sid in enumerate(s_arr):
        by_series.setdefault(sid, []).append(idx)

    ii: list[int] = []
    jj: list[int] = []
    signs: list[float] = []
    for indices in by_series.values():
        m = len(indices)
        if m < 2:
            continue
        for a in range(m):
            ia = indices[a]
            for b in range(a + 1, m):
                ib = indices[b]
                ii.append(ia)
                jj.append(ib)
                signs.append(1.0 if b_arr[ia] == b_arr[ib] else -1.0)
    return (
        np.asarray(ii, dtype=int),
        np.asarray(jj, dtype=int),
        np.asarray(signs, dtype=float),
    )


def team_aligned_within_series_cov(
    residuals: np.ndarray,
    series_ids: Sequence[Any] | np.ndarray,
    blue_team_ids: Sequence[Any] | np.ndarray,
) -> tuple[float, int]:
    """Mean team-aligned covariance ``mean(s_{gh} * r_g * r_h)`` across within-series pairs."""
    r = np.asarray(residuals, dtype=float)
    ii, jj, signs = _within_series_pairs(series_ids, blue_team_ids)
    n_pairs = int(len(ii))
    if n_pairs == 0:
        return 0.0, 0
    cov = float(np.mean(signs * r[ii] * r[jj]))
    return cov, n_pairs


def team_aligned_within_series_corr(
    residuals: np.ndarray,
    series_ids: Sequence[Any] | np.ndarray,
    blue_team_ids: Sequence[Any] | np.ndarray,
) -> tuple[float, int]:
    """Team-aligned within-series residual correlation ``cov / mean(r^2)``."""
    r = np.asarray(residuals, dtype=float)
    cov, n_pairs = team_aligned_within_series_cov(r, series_ids, blue_team_ids)
    if n_pairs == 0:
        return 0.0, 0
    denom = float(np.mean(r ** 2))
    if denom <= 1e-12:
        return 0.0, n_pairs
    return cov / denom, n_pairs


def _draw_series_team_effects(
    series_ids: Sequence[Any] | np.ndarray,
    blue_team_ids: Sequence[Any] | np.ndarray,
    red_team_ids: Sequence[Any] | np.ndarray,
    sd: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw one ``N(0, sd^2)`` random effect per ``(series_id, team_id)`` and return ``blue - red``."""
    n = len(series_ids)
    if sd <= 0.0:
        return np.zeros(n, dtype=float)

    s_list = [str(x) for x in series_ids]
    b_list = [str(x) for x in blue_team_ids]
    r_list = [str(x) for x in red_team_ids]

    # Deterministic sorted key ordering so draws depend only on rng + data
    keys = sorted({(s, t) for s, t in zip(s_list, b_list)} | {(s, t) for s, t in zip(s_list, r_list)})
    draws = rng.normal(0.0, float(sd), size=len(keys))
    effect_map = dict(zip(keys, draws.tolist()))

    out = np.empty(n, dtype=float)
    for idx, (s, bt, rt) in enumerate(zip(s_list, b_list, r_list)):
        out[idx] = effect_map[(s, bt)] - effect_map[(s, rt)]
    return out


def estimate_base_parameters(
    games_b15: pd.DataFrame,
    g15_b15: np.ndarray,
    y_win_b15: np.ndarray,
    *,
    elo_col: str = "lineup_elo_diff",
    sigma_v_grid: Sequence[float] = WIN_SERIES_SD_GRID,
    n_mc_sigma_v: int = 400,
    seed: int = BASE_SEED,
) -> BaseParameters:
    """Estimate C0 base simulation parameters strictly on blocks 1–5 real outcomes.

    Raises ``ValueError`` if any vault row or block > 5 row is present.
    """
    if games_b15.empty:
        raise ValueError("games_b15 must not be empty")
    for col in ("eval_split", "split"):
        if col in games_b15.columns and (games_b15[col].astype(str) == "vault").any():
            raise ValueError("Vault rows are forbidden in estimate_base_parameters")
    if "block" in games_b15.columns and (games_b15["block"].astype(int) > 5).any():
        raise ValueError(
            "Blocks 6–9 real outcomes must NEVER be read in estimate_base_parameters"
        )

    required = {"series_id", "blue_team_id", "red_team_id", elo_col}
    missing = required - set(games_b15.columns)
    if missing:
        raise ValueError(f"games_b15 missing required columns: {sorted(missing)}")

    n = len(games_b15)
    elo = games_b15[elo_col].to_numpy(dtype=float)
    g15 = np.asarray(g15_b15, dtype=float)
    y = np.asarray(y_win_b15, dtype=float)
    if g15.shape != (n,) or y.shape != (n,):
        raise ValueError("g15_b15 and y_win_b15 must match len(games_b15)")

    series_ids = games_b15["series_id"].astype(str).to_numpy()
    blue_ids = games_b15["blue_team_id"].astype(str).to_numpy()
    red_ids = games_b15["red_team_id"].astype(str).to_numpy()

    # 1. G15 linear model (OLS)
    X_g = np.column_stack([np.ones(n), elo / ELO_SCALE])
    beta_g = np.linalg.solve(X_g.T @ X_g, X_g.T @ g15)
    mu0 = float(beta_g[0])
    mu1 = float(beta_g[1]) / ELO_SCALE
    r_g = g15 - (mu0 + mu1 * elo)
    total_var_g = float(np.sum(r_g ** 2) / max(n - 2, 1))
    cov_g, n_pairs = team_aligned_within_series_cov(r_g, series_ids, blue_ids)
    # Var(u_blue - u_red) = 2 * sigma_u^2
    sigma_u_sq = max(0.0, cov_g / 2.0)
    # Cap 2*sigma_u^2 below total_var_g so sigma stays positive
    sigma_u_sq = min(sigma_u_sq, 0.95 * total_var_g)
    sigma_u = math.sqrt(sigma_u_sq)
    sigma = math.sqrt(max(total_var_g - 2.0 * sigma_u_sq, 1e-6))

    # 2. Win logistic model
    g15_k = g15 / G15_SCALE
    X_w = np.column_stack([np.ones(n), elo / ELO_SCALE, g15_k])

    def win_nll_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        eta = X_w @ params
        nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        diff = _sigmoid(eta) - y
        return nll, X_w.T @ diff

    res = optimize.minimize(
        win_nll_grad,
        x0=np.array([0.0, 0.5, 0.6], dtype=float),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-10, "maxiter": 500},
    )
    a0 = float(res.x[0])
    a1 = float(res.x[1]) / ELO_SCALE
    b = float(res.x[2])

    eta_base = a0 + a1 * elo + b * g15_k
    p_hat = _sigmoid(eta_base)
    denom = np.sqrt(np.maximum(p_hat * (1.0 - p_hat), 1e-12))
    pearson_real = (y - p_hat) / denom
    rho_real, _ = team_aligned_within_series_corr(pearson_real, series_ids, blue_ids)

    # Match simulated within-series Pearson residual correlation over sigma_v_grid
    rng = np.random.default_rng(seed)
    ii, jj, signs = _within_series_pairs(series_ids, blue_ids)
    sim_corrs: dict[str, float] = {}
    for sv in sigma_v_grid:
        sv_f = float(sv)
        if n_pairs == 0:
            sim_corrs[f"{sv_f:g}"] = 0.0
            continue
        corrs = np.empty(n_mc_sigma_v, dtype=float)
        for m in range(n_mc_sigma_v):
            v_diff = _draw_series_team_effects(series_ids, blue_ids, red_ids, sv_f, rng)
            p_sim = _sigmoid(eta_base + v_diff)
            y_sim = rng.binomial(1, p_sim).astype(float)
            e_sim = (y_sim - p_hat) / denom
            e_var = float(np.mean(e_sim ** 2))
            corrs[m] = (
                float(np.mean(signs * e_sim[ii] * e_sim[jj])) / e_var
                if e_var > 1e-12
                else 0.0
            )
        sim_corrs[f"{sv_f:g}"] = float(np.mean(corrs))

    if rho_real <= 0.0 or n_pairs == 0:
        sigma_v = 0.0
    else:
        sigma_v = min(
            (float(sv) for sv in sigma_v_grid),
            key=lambda sv: abs(sim_corrs[f"{sv:g}"] - rho_real),
        )

    return BaseParameters(
        mu0=mu0,
        mu1=mu1,
        sigma=sigma,
        sigma_u=sigma_u,
        a0=a0,
        a1=a1,
        b=b,
        sigma_v=sigma_v,
        n_games=int(n),
        n_series=int(len(np.unique(series_ids))),
        n_within_series_pairs=n_pairs,
        g15_total_resid_sd=math.sqrt(total_var_g),
        g15_within_series_cov=cov_g,
        win_within_series_pearson_corr=rho_real,
        win_sigma_v_sim_corrs=sim_corrs,
    )


# ---------------------------------------------------------------------------
# Planted effect-size solvers & T3 pair pool
# ---------------------------------------------------------------------------


def spread_kappa(size_fraction: float) -> float:
    """Return ``kappa = ln(1 + size_fraction)`` for G15 spread effects."""
    if size_fraction <= -1.0:
        raise ValueError(f"size_fraction must be > -1, got {size_fraction}")
    return math.log(1.0 + float(size_fraction))


def solve_recovery_theta(
    size_points: float,
    a0: float,
    b: float,
    *,
    deficit_gold: float = 2000.0,
) -> float:
    """Solve ``theta`` so a team at ``z_R = +1`` vs ``0``, behind by ``deficit_gold``
    at minute 15 with ``elo_diff = 0``, gains ``size_points`` percentage points of
    win probability under the base curve ``logit P = a0 + b * (G15/1000)``.
    """
    d_k = float(deficit_gold) / G15_SCALE
    eta0 = float(a0) - float(b) * d_k
    p0 = float(_sigmoid(np.array([eta0]))[0])
    p1 = p0 + float(size_points) / 100.0
    if not (0.0 < p1 < 1.0):
        raise ValueError(
            f"Target probability p1={p1:.4f} out of (0, 1) for size={size_points}pp at p0={p0:.4f}"
        )
    eta1 = math.log(p1 / (1.0 - p1))
    return (eta1 - eta0) / d_k


def solve_win_pair_logit(size_points: float, a0: float) -> float:
    """Solve logit shift ``delta_W`` giving ``+size_points`` pp at ``G15 = 0, elo_diff = 0``."""
    p0 = float(_sigmoid(np.array([float(a0)]))[0])
    p1 = p0 + float(size_points) / 100.0
    if not (0.0 < p1 < 1.0):
        raise ValueError(f"Target probability p1={p1:.4f} out of (0, 1)")
    return math.log(p1 / (1.0 - p1)) - float(a0)


def compute_t3_candidate_pairs(
    design: DraftDesign,
    *,
    min_cooccur: int = T3_MIN_COOCCUR,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return ``(synergy_pairs, counter_pairs)`` co-occurring in ``>= min_cooccur`` dev games.

    Each pair is an ordered index tuple ``(i, j)`` with ``i < j``.
    """
    B = design.blue_picks
    R = design.red_picks
    co_same = (B.T @ B) + (R.T @ R)
    co_cross = (B.T @ R) + (R.T @ B)
    n_c = design.n_champs

    syn_pairs: list[tuple[int, int]] = []
    cnt_pairs: list[tuple[int, int]] = []
    for i in range(n_c):
        for j in range(i + 1, n_c):
            if int(round(co_same[i, j])) >= min_cooccur:
                syn_pairs.append((i, j))
            if int(round(co_cross[i, j])) >= min_cooccur:
                cnt_pairs.append((i, j))
    return syn_pairs, cnt_pairs


def _standardize_1d(arr: np.ndarray) -> tuple[np.ndarray, float, float]:
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=0))
    if sd <= 1e-12:
        raise ValueError("Cannot standardize a constant draft score vector")
    return (arr - mean) / sd, mean, sd


# ---------------------------------------------------------------------------
# Replication Simulator
# ---------------------------------------------------------------------------


@dataclass
class SimulatedDataset:
    """One simulated replication of G15 and win outcomes plus planted truth metadata."""

    spec: ScenarioSpec
    rep_idx: int
    g15: np.ndarray
    blue_won: np.ndarray
    u_diff: np.ndarray
    v_diff: np.ndarray
    z_game: np.ndarray | None = None
    z_team_blue: np.ndarray | None = None
    z_team_red: np.ndarray | None = None
    raw_sd: float | None = None
    true_param: float | None = None  # size (L), kappa (S), theta (R), delta_W (T3-W)
    true_champ_effects: np.ndarray | None = None  # shape (n_champs,) for T2
    planted_pairs: list[tuple[str, int, int, float]] | None = None  # (kind, i, j, sign) for T3


def simulate_replication(
    design: DraftDesign,
    games_meta: pd.DataFrame,
    base_params: BaseParameters,
    spec: ScenarioSpec,
    rep_idx: int,
    *,
    t3_candidates: tuple[list[tuple[int, int]], list[tuple[int, int]]] | None = None,
    base_seed: int = BASE_SEED,
) -> SimulatedDataset:
    """Simulate G15 and win outcomes for one ``(scenario, rep_idx)`` deterministically.

    For ``zero``, ``T2``, and ``T3``, this function never reads ``design``'s
    label matrices, guaranteeing bit-for-bit identical datasets between Phase 1
    (no labels) and Phase 2 (labels loaded).
    """
    rng = make_rep_rng(spec.scenario_id, rep_idx, base_seed=base_seed, stream=0)
    n = design.n_games
    series_ids = games_meta["series_id"].astype(str).to_numpy()
    blue_ids = games_meta["blue_team_id"].astype(str).to_numpy()
    red_ids = games_meta["red_team_id"].astype(str).to_numpy()

    u_diff = _draw_series_team_effects(
        series_ids, blue_ids, red_ids, base_params.sigma_u, rng
    )
    v_diff = _draw_series_team_effects(
        series_ids, blue_ids, red_ids, base_params.sigma_v, rng
    )

    mu_g15 = base_params.mu0 + base_params.mu1 * design.elo_diff + u_diff
    sigma_g = np.full(n, base_params.sigma, dtype=float)

    z_game: np.ndarray | None = None
    z_team_blue: np.ndarray | None = None
    z_team_red: np.ndarray | None = None
    raw_sd: float | None = None
    true_param: float | None = None
    true_champ_effects: np.ndarray | None = None
    planted_pairs: list[tuple[str, int, int, float]] | None = None

    win_intercept_shift = np.zeros(n, dtype=float)
    theta_r: float = 0.0

    if spec.truth == "T1":
        if not design.has_labels or design.team_labels_blue is None or design.team_labels_red is None:
            raise ValueError("T1 scenarios require champion labels in DraftDesign")
        if spec.kind == "L":
            # Early compositions (lower scaling) get ahead
            raw = -(design.team_labels_blue[:, 0] - design.team_labels_red[:, 0])
            z_game, _, raw_sd = _standardize_1d(raw)
            true_param = float(spec.size)
            mu_g15 = mu_g15 + true_param * z_game
        elif spec.kind == "S":
            raw = -(design.team_labels_blue[:, 0] + design.team_labels_red[:, 0])
            z_game, _, raw_sd = _standardize_1d(raw)
            true_param = spread_kappa(spec.size)
            sigma_g = base_params.sigma * np.exp(true_param * z_game)
        elif spec.kind == "R":
            raw_b = design.team_labels_blue[:, 1]
            raw_r = design.team_labels_red[:, 1]
            stacked = np.concatenate([raw_b, raw_r])
            _, mean_t, raw_sd = _standardize_1d(stacked)
            z_team_blue = (raw_b - mean_t) / raw_sd
            z_team_red = (raw_r - mean_t) / raw_sd
            theta_r = solve_recovery_theta(spec.size, base_params.a0, base_params.b)
            true_param = theta_r
        else:
            raise ValueError(f"Unsupported T1 kind {spec.kind!r}")

    elif spec.truth == "T2":
        eff = rng.normal(0.0, 1.0, size=design.n_champs)
        true_champ_effects = eff
        if spec.kind == "L":
            raw = design.X_champ_diff @ eff
            z_game, _, raw_sd = _standardize_1d(raw)
            true_param = float(spec.size)
            mu_g15 = mu_g15 + true_param * z_game
        elif spec.kind == "S":
            raw = design.X_champ_sum @ eff
            z_game, _, raw_sd = _standardize_1d(raw)
            true_param = spread_kappa(spec.size)
            sigma_g = base_params.sigma * np.exp(true_param * z_game)
        elif spec.kind == "R":
            raw_b = design.blue_picks @ eff
            raw_r = design.red_picks @ eff
            stacked = np.concatenate([raw_b, raw_r])
            _, mean_t, raw_sd = _standardize_1d(stacked)
            z_team_blue = (raw_b - mean_t) / raw_sd
            z_team_red = (raw_r - mean_t) / raw_sd
            theta_r = solve_recovery_theta(spec.size, base_params.a0, base_params.b)
            true_param = theta_r
        else:
            raise ValueError(f"Unsupported T2 kind {spec.kind!r}")

    elif spec.truth == "T3":
        if t3_candidates is None:
            syn_pool, cnt_pool = compute_t3_candidate_pairs(design)
        else:
            syn_pool, cnt_pool = t3_candidates
        if len(syn_pool) < T3_N_SYNERGY_PAIRS or len(cnt_pool) < T3_N_COUNTER_PAIRS:
            raise ValueError(
                f"Insufficient T3 candidate pairs (syn={len(syn_pool)}, cnt={len(cnt_pool)})"
            )
        syn_idx = rng.choice(len(syn_pool), size=T3_N_SYNERGY_PAIRS, replace=False)
        cnt_idx = rng.choice(len(cnt_pool), size=T3_N_COUNTER_PAIRS, replace=False)
        syn_signs = rng.choice([-1.0, 1.0], size=T3_N_SYNERGY_PAIRS)
        cnt_signs = rng.choice([-1.0, 1.0], size=T3_N_COUNTER_PAIRS)

        B = design.blue_picks
        R = design.red_picks
        pair_score = np.zeros(n, dtype=float)
        planted_pairs = []

        for idx_p, sgn in zip(syn_idx.tolist(), syn_signs.tolist()):
            i, j = syn_pool[idx_p]
            pair_score += float(sgn) * (B[:, i] * B[:, j] - R[:, i] * R[:, j])
            planted_pairs.append(("synergy", i, j, float(sgn)))

        for idx_p, sgn in zip(cnt_idx.tolist(), cnt_signs.tolist()):
            i, j = cnt_pool[idx_p]
            pair_score += float(sgn) * (B[:, i] * R[:, j] - R[:, i] * B[:, j])
            planted_pairs.append(("counter", i, j, float(sgn)))

        if spec.kind == "L":
            true_param = float(spec.size)
            mu_g15 = mu_g15 + true_param * pair_score
        elif spec.kind == "W":
            true_param = solve_win_pair_logit(spec.size, base_params.a0)
            win_intercept_shift = true_param * pair_score
        else:
            raise ValueError(f"Unsupported T3 kind {spec.kind!r}")

    elif spec.truth != "zero":
        raise ValueError(f"Unknown truth family {spec.truth!r}")

    # Draw G15 then conditional win
    g15 = mu_g15 + rng.normal(0.0, sigma_g)
    win_logit = (
        base_params.a0
        + base_params.a1 * design.elo_diff
        + base_params.b * (g15 / G15_SCALE)
        + v_diff
        + win_intercept_shift
    )
    if theta_r != 0.0 and z_team_blue is not None and z_team_red is not None:
        d_blue = np.maximum(-g15, 0.0) / G15_SCALE
        d_red = np.maximum(g15, 0.0) / G15_SCALE
        win_logit = win_logit + theta_r * (z_team_blue * d_blue - z_team_red * d_red)

    p_win = _sigmoid(win_logit)
    blue_won = rng.binomial(1, p_win).astype(float)

    return SimulatedDataset(
        spec=spec,
        rep_idx=int(rep_idx),
        g15=g15,
        blue_won=blue_won,
        u_diff=u_diff,
        v_diff=v_diff,
        z_game=z_game,
        z_team_blue=z_team_blue,
        z_team_red=z_team_red,
        raw_sd=raw_sd,
        true_param=true_param,
        true_champ_effects=true_champ_effects,
        planted_pairs=planted_pairs,
    )


# ---------------------------------------------------------------------------
# Recovery-of-truth metrics & binomial intervals
# ---------------------------------------------------------------------------


def spearman_champion_recovery(
    estimated: np.ndarray,
    true_effects: np.ndarray,
    eligible_mask: np.ndarray,
) -> float:
    """Spearman correlation between estimated and true champion effects on ``eligible_mask``."""
    est = np.asarray(estimated, dtype=float)[eligible_mask]
    tru = np.asarray(true_effects, dtype=float)[eligible_mask]
    if est.size < 3 or float(np.std(est)) < 1e-12 or float(np.std(tru)) < 1e-12:
        return float("nan")
    res = stats.spearmanr(est, tru)
    return float(res.statistic)


def t3_top_k_pair_hits(
    synergy_mat: np.ndarray,
    counter_mat: np.ndarray,
    planted_pairs: Sequence[tuple[str, int, int, float]],
    *,
    k: int = 20,
    candidate_syn_pairs: Sequence[tuple[int, int]] | None = None,
    candidate_cnt_pairs: Sequence[tuple[int, int]] | None = None,
) -> int:
    """Count how many planted T3 pairs rank among F3's top ``k`` pairs by ``|effect|``."""
    n_c = synergy_mat.shape[0]
    scored: list[tuple[float, str, int, int]] = []

    if candidate_syn_pairs is None:
        syn_iter = ((i, j) for i in range(n_c) for j in range(i + 1, n_c))
    else:
        syn_iter = iter(candidate_syn_pairs)
    for i, j in syn_iter:
        val = abs(float(synergy_mat[i, j]))
        if val > 0.0:
            scored.append((val, "synergy", i, j))

    if candidate_cnt_pairs is None:
        cnt_iter = ((i, j) for i in range(n_c) for j in range(i + 1, n_c))
    else:
        cnt_iter = iter(candidate_cnt_pairs)
    for i, j in cnt_iter:
        val = abs(float(counter_mat[i, j]))
        if val > 0.0:
            scored.append((val, "counter", i, j))

    if not scored:
        return 0

    scored.sort(key=lambda t: t[0], reverse=True)
    top_set = {(kind, i, j) for _, kind, i, j in scored[:k]}
    planted_set = {(kind, i, j) for kind, i, j, _ in planted_pairs}
    return int(len(top_set & planted_set))


def wilson_binomial_ci(
    k: int,
    n: int,
    *,
    z: float = 1.959963984540054,
) -> dict[str, float]:
    """Wilson 95% binomial confidence interval for ``k / n``."""
    if n <= 0:
        return {"rate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    p = float(k) / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return {
        "rate": p,
        "ci_low": max(0.0, center - half),
        "ci_high": min(1.0, center + half),
    }


def evaluate_family_verdict(
    detection_rate: float,
    zero_fpr: float,
    *,
    extra_fpr: float | None = None,
    min_detection: float = 0.50,
    max_fpr: float = 0.10,
) -> str:
    """Apply C0 §4 decision rule: verdict-carrying vs. 'not estimable here'."""
    if math.isnan(detection_rate) or math.isnan(zero_fpr):
        return "pending"
    ok_det = detection_rate >= min_detection - 1e-12
    ok_zero = zero_fpr <= max_fpr + 1e-12
    ok_extra = True if extra_fpr is None else (extra_fpr <= max_fpr + 1e-12)
    return "verdict-carrying" if (ok_det and ok_zero and ok_extra) else "not estimable here"


def evaluate_comparison_verdict(
    correct_rate: float,
    wrong_rate: float,
    *,
    min_correct: float = 0.50,
    max_wrong: float = 0.10,
) -> str:
    """Apply C0 §4 between-family comparison decision rule."""
    if math.isnan(correct_rate) or math.isnan(wrong_rate):
        return "pending"
    ok = (correct_rate >= min_correct - 1e-12) and (wrong_rate <= max_wrong + 1e-12)
    return "verdict-carrying" if ok else "not estimable here"


# ---------------------------------------------------------------------------
# Plotting helpers for C0_power.ipynb (aggregates only; never call plt.show())
# ---------------------------------------------------------------------------

FAMILY_COLORS: dict[str, str] = {
    "F1": "#2b6cb0",
    "F2": "#dd6b20",
    "F3": "#805ad5",
    "F4": "#2f855a",
}


def plot_c0_detection_curves(
    summary: Mapping[str, Any],
    *,
    figsize: tuple[float, float] = (14.0, 9.2),
) -> tuple[Any, Any]:
    """Detection rate vs. planted effect size: T1 (L, S, R), T2 (L, S, R), and T3 (L, W).

    Shows 95% Wilson binomial intervals and the 50% verdict threshold line.
    """
    import matplotlib.pyplot as plt

    fam_df = pd.DataFrame(summary["family_summary"])
    cmp_df = pd.DataFrame(summary["comparison_summary"])
    scope = summary["scope"]

    fig, axes = plt.subplots(2, 3, figsize=figsize, sharey=True)
    panels = [
        (axes[0, 0], "T1", "L", ("F1", "F2", "F4"), [250.0, 500.0, 1000.0], ["250g", "500g*", "1,000g"], "T1 (Label-aligned) — G15 Location (L)"),
        (axes[0, 1], "T1", "S", ("F1", "F2"), [0.10, 0.15, 0.20], ["10%", "15%*", "20%"], "T1 (Label-aligned) — G15 Spread (S)"),
        (axes[0, 2], "T1", "R", ("F1", "F2", "F4"), [5.0, 7.5, 10.0], ["5pp", "7.5pp*", "10pp"], "T1 (Label-aligned) — Recovery (R)"),
        (axes[1, 0], "T2", "L", ("F1", "F2", "F4"), [250.0, 500.0, 1000.0], ["250g", "500g*", "1,000g"], "T2 (Champion-specific) — G15 Location (L)"),
        (axes[1, 1], "T2", "S", ("F1", "F2"), [0.10, 0.15, 0.20], ["10%", "15%*", "20%"], "T2 (Champion-specific) — G15 Spread (S)"),
        (axes[1, 2], "T2", "R", ("F1", "F2", "F4"), [5.0, 7.5, 10.0], ["5pp", "7.5pp*", "10pp"], "T2 (Champion-specific) — Recovery (R)"),
    ]

    for ax, truth, kind, fams, sizes, xlabels, title in panels:
        x_base = np.arange(len(sizes), dtype=float)
        offsets = np.linspace(-0.08, 0.08, len(fams)) if len(fams) > 1 else [0.0]
        ax.axhline(0.50, color="#c53030", linestyle="--", linewidth=1.3, label="50% verdict bar")
        ax.axhline(0.10, color="#718096", linestyle=":", linewidth=1.0, alpha=0.7)

        for fam, off in zip(fams, offsets):
            sub = fam_df[
                (fam_df["truth"] == truth)
                & (fam_df["kind"] == kind)
                & (fam_df["family"] == fam)
            ].set_index("size")
            if sub.empty:
                continue
            ys = np.array([float(sub.loc[s, "detection_rate"]) for s in sizes])
            lo = np.array([float(sub.loc[s, "ci_low"]) for s in sizes])
            hi = np.array([float(sub.loc[s, "ci_high"]) for s in sizes])
            ax.errorbar(
                x_base + off,
                ys,
                yerr=[np.maximum(0.0, ys - lo), np.maximum(0.0, hi - ys)],
                fmt="o-",
                color=FAMILY_COLORS.get(fam, "#333333"),
                capsize=3.5,
                linewidth=1.8,
                markersize=5.5,
                label=fam,
            )

        # On T1-R, overlay F1 engage-tilt clustered CI rate for diagnostic contrast
        if truth == "T1" and kind == "R" and not cmp_df.empty:
            ci_sub = cmp_df[
                (cmp_df["truth"] == "T1")
                & (cmp_df["kind"] == "R")
                & (cmp_df["comparison"] == "F1_engage_tilt_ci")
            ].set_index("size")
            if not ci_sub.empty:
                ys_c = np.array([float(ci_sub.loc[s, "rate_favors_a"]) for s in sizes])
                lo_c = np.array([float(ci_sub.loc[s, "ci_a_low"]) for s in sizes])
                hi_c = np.array([float(ci_sub.loc[s, "ci_a_high"]) for s in sizes])
                ax.errorbar(
                    x_base + 0.14,
                    ys_c,
                    yerr=[np.maximum(0.0, ys_c - lo_c), np.maximum(0.0, hi_c - ys_c)],
                    fmt="s--",
                    color="#2b6cb0",
                    alpha=0.75,
                    capsize=3.0,
                    linewidth=1.3,
                    markersize=4.5,
                    label="F1 engage-tilt CI (b1-5)",
                )

        ax.set_xticks(x_base)
        ax.set_xticklabels(xlabels, fontsize=9)
        ax.set_ylim(-0.04, 1.08)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=7.8, loc="upper left", frameon=True)

    axes[0, 0].set_ylabel("Detection rate (gain vs. F0, 95% Wilson CI)")
    axes[1, 0].set_ylabel("Detection rate (gain vs. F0, 95% Wilson CI)")

    subtitle = (
        f"Level: simulation replication (n = 50 reps/scenario; {scope['n_dev_games']:,} Draft dev games: "
        f"{scope['n_train_b15_games']} train / {scope['n_test_b69_games']} test)  |  "
        f"Vault: EXCLUDED (0 real outcomes from blocks 6–9)  |  * = decision size"
    )
    fig.suptitle(f"C0 Power Check: Detection Rate vs. Planted Effect Size (T1 & T2)\n{subtitle}", fontsize=11.5, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig, axes


def plot_c0_t3_and_zero_fpr(
    summary: Mapping[str, Any],
    *,
    figsize: tuple[float, float] = (13.5, 4.8),
) -> tuple[Any, Any]:
    """Two-panel chart: (left) T3 interaction detection (F3 vs F2); (right) Zero-scenario FPRs."""
    import matplotlib.pyplot as plt

    fam_df = pd.DataFrame(summary["family_summary"])
    cmp_df = pd.DataFrame(summary["comparison_summary"])
    scope = summary["scope"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.0, 1.55]})

    # Left panel: T3 (F3 vs F2 for L and W)
    t3_rows = [
        ("T3-L 250g", "T3_L_250", "L"),
        ("T3-L 500g*", "T3_L_500", "L"),
        ("T3-W 5pp", "T3_W_5", "W"),
        ("T3-W 10pp*", "T3_W_10", "W"),
    ]
    xs = np.arange(len(t3_rows))
    vals, lo_e, hi_e = [], [], []
    for _, sc, kd in t3_rows:
        r = cmp_df[
            (cmp_df["scenario"] == sc)
            & (cmp_df["kind"] == kd)
            & (cmp_df["comparison"] == "F3_vs_F2")
        ].iloc[0]
        v = float(r["rate_favors_a"])
        vals.append(v)
        lo_e.append(max(0.0, v - float(r["ci_a_low"])))
        hi_e.append(max(0.0, float(r["ci_a_high"]) - v))

    ax1.axhline(0.50, color="#c53030", linestyle="--", linewidth=1.3, label="50% verdict bar")
    ax1.bar(xs, vals, color=FAMILY_COLORS["F3"], alpha=0.85, width=0.55)
    ax1.errorbar(xs, vals, yerr=[lo_e, hi_e], fmt="none", ecolor="#1a202c", capsize=4, linewidth=1.4)
    for xi, v, h in zip(xs, vals, hi_e):
        ax1.text(xi, v + h + 0.018, f"{v*100:.0f}%", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([r[0] for r in t3_rows], fontsize=8.5)
    ax1.set_ylim(0.0, 0.72)
    ax1.set_ylabel("Rate F3 beats F2 (95% Wilson CI)")
    ax1.set_title("T3 (Interaction) — F3 vs. F2 (n = 50 reps/scenario)", fontsize=10, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8)

    # Right panel: Zero-scenario FPRs (n = 100 reps)
    fpr_items: list[tuple[str, float, float, float, str]] = []
    for kd, fams in (("L", ("F1", "F2", "F4")), ("S", ("F1", "F2")), ("R", ("F1", "F2", "F4"))):
        for fam in fams:
            sub = fam_df[
                (fam_df["scenario"] == "zero")
                & (fam_df["kind"] == kd)
                & (fam_df["family"] == fam)
            ]
            if not sub.empty:
                r = sub.iloc[0]
                fpr_items.append(
                    (f"{fam}-{kd}", float(r["detection_rate"]), float(r["ci_low"]), float(r["ci_high"]), FAMILY_COLORS[fam])
                )
    for kd, lbl in (("L", "F3vF2-L"), ("W", "F3vF2-W")):
        sub = cmp_df[
            (cmp_df["scenario"] == "zero")
            & (cmp_df["kind"] == kd)
            & (cmp_df["comparison"] == "F3_vs_F2")
        ]
        if not sub.empty:
            r = sub.iloc[0]
            fpr_items.append(
                (lbl, float(r["rate_favors_a"]), float(r["ci_a_low"]), float(r["ci_a_high"]), FAMILY_COLORS["F3"])
            )

    xf = np.arange(len(fpr_items))
    f_vals = [x[1] for x in fpr_items]
    f_lo = [max(0.0, x[1] - x[2]) for x in fpr_items]
    f_hi = [max(0.0, x[3] - x[1]) for x in fpr_items]
    f_cols = [x[4] for x in fpr_items]

    ax2.axhline(0.10, color="#c53030", linestyle="--", linewidth=1.4, label="10% FPR cap")
    ax2.bar(xf, f_vals, color=f_cols, alpha=0.85, width=0.62)
    ax2.errorbar(xf, f_vals, yerr=[f_lo, f_hi], fmt="none", ecolor="#1a202c", capsize=3.5, linewidth=1.3)
    for xi, v, h in zip(xf, f_vals, f_hi):
        ax2.text(xi, v + h + 0.004, f"{v*100:.0f}%", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(xf)
    ax2.set_xticklabels([x[0] for x in fpr_items], rotation=30, ha="right", fontsize=8.5)
    ax2.set_ylim(0.0, 0.16)
    ax2.set_ylabel("False-positive rate (95% Wilson CI)")
    ax2.set_title("Zero Scenario: False-Positive Rates (n = 100 reps)", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8)

    subtitle = (
        f"Level: simulation replication ({scope['n_dev_games']:,} Draft dev games, "
        f"{scope['n_test_b69_games']} test games / {scope['n_test_b69_series']} series)  |  Vault: EXCLUDED"
    )
    fig.suptitle(f"C0 Power Check: T3 Interactions & Zero-Scenario False-Positive Rates\n{subtitle}", fontsize=11, y=1.01)
    fig.tight_layout()
    return fig, (ax1, ax2)
