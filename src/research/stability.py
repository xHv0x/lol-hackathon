"""A6: split-half stability of champion and composition effects.

Implements ``research/A6_champion_stability/PLAN.md``. Written by Claude
(``DECISIONS.md`` D-019); run by the owner in PyCharm.

Hard rules enforced here:

- Only Draft-universe development games of **blocks 1-5** are ever loaded with
  outcomes. No vault row and no block above 5 can enter (assertions).
- Champion and label columns come from ``draft_models.build_draft_design``,
  which reads picks only (never ``realized_role`` or other in-game columns).
- Every split assigns whole series; a bootstrap-duplicated series always lands
  in one half, by its original series id.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.research.draft_models import (
    ELO_SCALE,
    EXPECTED_LABELS_SHA256,
    DraftDesign,
    _fit_logistic_ridge,
    _solve_linear_ridge,
    build_draft_design,
    load_champion_labels,
)
from src.research.splits import GAME_KEY_COLS

PENALTY_GRID: tuple[float, ...] = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
MIN_PICKS_PER_HALF: int = 10
N_RANDOM_SPLITS: int = 200
N_BOOTSTRAP: int = 200
N_COEF_BOOTSTRAP: int = 2000
SPLIT_SEED: int = 20261230
BOOT_SEED: int = 20261231
COEF_BOOT_SEED: int = 42
SIM_SIZES: tuple[float, ...] = (0.0, 250.0, 500.0, 1000.0)
SIM_REPS: int = 100
SIM_SEED: int = 20261232
COMPOSITION_TERMS: tuple[str, ...] = ("scaling", "engage", "hard_cc", "engage_x_hard_cc")
MAX_BLOCK: int = 5


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass
class A6Data:
    """Blocks 1-5 Draft-universe games with outcomes and the draft design."""

    games: pd.DataFrame  # one row per game, aligned with design rows
    design: DraftDesign
    g15: np.ndarray
    win: np.ndarray
    labels_sha256: str


def load_a6_data(root: Path | str = ".") -> A6Data:
    """Load blocks 1-5 Draft games, their G15 and win, and the draft design.

    The design is built on all development drafts (blocks 1-9, no outcomes) so
    that the champion vocabulary and label centering match C0, then sliced to
    blocks 1-5. Outcomes are read only for blocks 1-5.
    """
    root = Path(root)
    derived = root / "derived"
    ratings = pd.read_parquet(derived / "research" / "A5" / "ratings_asof.parquet")
    dev = ratings[
        (ratings["eval_split"].astype(str) != "vault")
        & ratings["draft_eligible"].astype(bool)
    ].copy()
    assert not (dev["eval_split"].astype(str) == "vault").any(), "vault leaked"
    meta_cols = [
        *GAME_KEY_COLS,
        "league_group",
        "series_start_date",
        "eval_split",
        "block",
        "season",
        "blue_team_id",
        "red_team_id",
        "draft_eligible",
        "lineup_elo_diff",
    ]
    dev = (
        dev[meta_cols]
        .sort_values(["block", "series_start_date", "series_id", "session", "game_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    for c in GAME_KEY_COLS:
        dev[c] = dev[c].astype(str)

    labels, sha = load_champion_labels(
        derived / "research" / "labels" / "champion_labels.csv",
        expected_sha256=EXPECTED_LABELS_SHA256,
        expected_n_rows=154,
    )
    draft_actions = pd.read_parquet(derived / "draft_actions.parquet")
    design_all = build_draft_design(dev, draft_actions, labels=labels)

    keep = dev["block"].astype(int).to_numpy() <= MAX_BLOCK
    games = dev[keep].reset_index(drop=True)
    design = design_all.subset(np.where(keep)[0])
    assert (games["block"].astype(int) <= MAX_BLOCK).all()

    # Outcomes: blocks 1-5 only, joined on keys.
    keys = games[list(GAME_KEY_COLS)]
    g_raw = pd.read_parquet(
        derived / "games.parquet", columns=[*GAME_KEY_COLS, "blue_team_id", "winner_team_id"]
    )
    for c in GAME_KEY_COLS:
        g_raw[c] = g_raw[c].astype(str)
    gw = keys.merge(g_raw, on=list(GAME_KEY_COLS), how="left", validate="one_to_one")
    if gw["winner_team_id"].isna().any():
        raise ValueError("Missing winner for a blocks 1-5 game")
    win = (gw["winner_team_id"].astype(str) == gw["blue_team_id"].astype(str)).to_numpy(float)

    sg = pd.read_parquet(derived / "state_grid.parquet", columns=[*GAME_KEY_COLS, "minute", "side", "gold"])
    sg = sg[sg["minute"] == 15].copy()
    for c in GAME_KEY_COLS:
        sg[c] = sg[c].astype(str)
    sg["side"] = sg["side"].astype(str).str.strip().str.lower()
    piv = sg.pivot_table(index=list(GAME_KEY_COLS), columns="side", values="gold", aggfunc="first").reset_index()
    gg = keys.merge(piv, on=list(GAME_KEY_COLS), how="left", validate="one_to_one")
    if gg[["blue", "red"]].isna().any().any():
        raise ValueError("Missing minute-15 gold for a blocks 1-5 game")
    g15 = (gg["blue"] - gg["red"]).to_numpy(float)

    return A6Data(games=games, design=design, g15=g15, win=win, labels_sha256=sha)


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def _champ_Z(design: DraftDesign) -> np.ndarray:
    return np.column_stack([np.ones(design.n_games), design.elo_diff / ELO_SCALE, design.X_champ_diff])


def fit_champion_effects(design: DraftDesign, y: np.ndarray, kind: str, penalty: float) -> np.ndarray:
    """Ridge champion effects (one per champion, blue +1 / red -1) given the rating.

    ``kind`` is ``"g15"`` (linear) or ``"win"`` (logistic, pregame: no G15 term).
    Intercept and rating are unpenalized. Returns the champion coefficients.
    """
    Z = _champ_Z(design)
    pens = np.concatenate([np.zeros(2), np.full(design.n_champs, float(penalty))])
    if kind == "g15":
        theta, _ = _solve_linear_ridge(Z, np.asarray(y, float), pens)
    elif kind == "win":
        theta = _fit_logistic_ridge(Z, np.asarray(y, float), pens)
    else:
        raise ValueError(f"unknown kind {kind!r}")
    return theta[2:]


def _predict(design: DraftDesign, theta_full: np.ndarray, kind: str) -> np.ndarray:
    eta = _champ_Z(design) @ theta_full
    if kind == "g15":
        return eta
    return 1.0 / (1.0 + np.exp(-eta))


def _fit_full(design: DraftDesign, y: np.ndarray, kind: str, penalty: float) -> np.ndarray:
    Z = _champ_Z(design)
    pens = np.concatenate([np.zeros(2), np.full(design.n_champs, float(penalty))])
    if kind == "g15":
        theta, _ = _solve_linear_ridge(Z, np.asarray(y, float), pens)
        return theta
    return _fit_logistic_ridge(Z, np.asarray(y, float), pens)


def series_folds(series_ids: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Assign each game a fold 0..k-1 so that whole series share a fold."""
    uniq = np.unique(series_ids)
    perm = rng.permutation(len(uniq))
    fold_of = {s: int(i % k) for s, i in zip(uniq[perm], range(len(uniq)))}
    return np.array([fold_of[s] for s in series_ids], dtype=int)


def choose_penalty_cv(
    design: DraftDesign,
    y: np.ndarray,
    kind: str,
    series_ids: np.ndarray,
    *,
    grid: Sequence[float] = PENALTY_GRID,
    k: int = 5,
    seed: int = SPLIT_SEED,
) -> tuple[float, dict[str, float]]:
    """Choose the ridge penalty by k-fold cross-validation with whole series per fold."""
    folds = series_folds(np.asarray(series_ids), k, np.random.default_rng(seed))
    y = np.asarray(y, float)
    scores: dict[str, float] = {}
    for lam in grid:
        losses = []
        for f in range(k):
            tr, te = folds != f, folds == f
            theta = _fit_full(design.subset(np.where(tr)[0]), y[tr], kind, lam)
            pred = _predict(design.subset(np.where(te)[0]), theta, kind)
            if kind == "g15":
                losses.append(np.sum((y[te] - pred) ** 2))
            else:
                p = np.clip(pred, 1e-12, 1 - 1e-12)
                losses.append(-np.sum(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p)))
        scores[str(lam)] = float(np.sum(losses) / len(y))
    best = min(grid, key=lambda lam: scores[str(lam)])
    return float(best), scores


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def random_half_split(series_ids: np.ndarray, strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask (half A) assigning whole series, half of each stratum's series to A.

    ``series_ids`` and ``strata`` are per game. A series belongs to one stratum.
    With an odd number of series in a stratum, the extra one goes to A or B at random.
    """
    series_ids = np.asarray(series_ids).astype(str)
    strata = np.asarray(strata).astype(str)
    s_df = pd.DataFrame({"s": series_ids, "g": strata}).drop_duplicates("s")
    if s_df.groupby("s")["g"].nunique().max() > 1:
        raise ValueError("A series spans more than one stratum")
    in_a: set[str] = set()
    for _, grp in s_df.groupby("g", sort=True):
        ss = grp["s"].to_numpy()
        perm = rng.permutation(len(ss))
        n_a = len(ss) // 2 + (int(rng.integers(0, 2)) if len(ss) % 2 else 0)
        in_a.update(ss[perm[:n_a]].tolist())
    return np.array([s in in_a for s in series_ids], dtype=bool)


def chrono_half_split(series_ids: np.ndarray, strata: np.ndarray, start_dates: Sequence[Any]) -> np.ndarray:
    """Boolean mask (early half) splitting each stratum's series at its median start date order.

    Series are ordered by (start date, series id); the first ``n // 2`` (rounded
    up) of each stratum form the early half.
    """
    s_df = pd.DataFrame(
        {"s": np.asarray(series_ids).astype(str), "g": np.asarray(strata).astype(str), "d": pd.to_datetime(pd.Series(start_dates).to_numpy())}
    ).drop_duplicates("s")
    early: set[str] = set()
    for _, grp in s_df.groupby("g", sort=True):
        grp = grp.sort_values(["d", "s"], kind="mergesort")
        n_early = math.ceil(len(grp) / 2)
        early.update(grp["s"].iloc[:n_early].tolist())
    return np.array([s in early for s in np.asarray(series_ids).astype(str)], dtype=bool)


# ---------------------------------------------------------------------------
# Reliability
# ---------------------------------------------------------------------------


def spearman_brown(r: float) -> float:
    """Full-sample reliability from a split-half correlation; NaN unless r > 0."""
    if not np.isfinite(r) or r <= 0:
        return float("nan")
    return 2.0 * r / (1.0 + r)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def split_half_correlation(
    design: DraftDesign,
    y: np.ndarray,
    kind: str,
    mask_a: np.ndarray,
    penalty: float,
    *,
    min_picks: int = MIN_PICKS_PER_HALF,
) -> dict[str, float]:
    """Fit champion effects on each half and correlate them over well-sampled champions."""
    mask_a = np.asarray(mask_a, bool)
    ia, ib = np.where(mask_a)[0], np.where(~mask_a)[0]
    da, db = design.subset(ia), design.subset(ib)
    ya, yb = np.asarray(y, float)[ia], np.asarray(y, float)[ib]
    ea = fit_champion_effects(da, ya, kind, penalty)
    eb = fit_champion_effects(db, yb, kind, penalty)
    keep = (da.pick_counts() >= min_picks) & (db.pick_counts() >= min_picks)
    n = int(keep.sum())
    if n < 3:
        return {"pearson": float("nan"), "spearman": float("nan"), "n_champs": n}
    a, b = ea[keep], eb[keep]
    return {"pearson": float(np.corrcoef(a, b)[0, 1]), "spearman": _spearman(a, b), "n_champs": n}


def bootstrap_series_index(series_ids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row indices of one whole-series bootstrap resample."""
    series_ids = np.asarray(series_ids).astype(str)
    uniq, inv = np.unique(series_ids, return_inverse=True)
    rows_of = [np.where(inv == i)[0] for i in range(len(uniq))]
    draw = rng.integers(0, len(uniq), size=len(uniq))
    return np.concatenate([rows_of[i] for i in draw])


# ---------------------------------------------------------------------------
# Composition scores
# ---------------------------------------------------------------------------


def composition_coefficients(design: DraftDesign, y: np.ndarray, kind: str) -> np.ndarray:
    """Unpenalized coefficients of the four label scores (blue minus red), given the rating."""
    if design.X_label_diff is None:
        raise ValueError("design has no labels")
    Z = np.column_stack([np.ones(design.n_games), design.elo_diff / ELO_SCALE, design.X_label_diff])
    pens = np.zeros(Z.shape[1])
    if kind == "g15":
        theta, _ = _solve_linear_ridge(Z, np.asarray(y, float), pens)
    elif kind == "win":
        theta = _fit_logistic_ridge(Z, np.asarray(y, float), pens)
    else:
        raise ValueError(f"unknown kind {kind!r}")
    return theta[2:]


def composition_bootstrap(
    design: DraftDesign, y: np.ndarray, kind: str, series_ids: np.ndarray, *, n_boot: int, seed: int
) -> dict[str, Any]:
    """Point estimates and 95% series-bootstrap intervals of the composition coefficients."""
    est = composition_coefficients(design, y, kind)
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    draws = np.empty((n_boot, len(est)))
    for b in range(n_boot):
        idx = bootstrap_series_index(series_ids, rng)
        draws[b] = composition_coefficients(design.subset(idx), y[idx], kind)
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return {
        term: {"est": float(est[i]), "lo": float(lo[i]), "hi": float(hi[i])}
        for i, term in enumerate(COMPOSITION_TERMS)
    }


# ---------------------------------------------------------------------------
# Simulation calibration (C0's T2 generator)
# ---------------------------------------------------------------------------


def simulate_t2_g15(
    design: DraftDesign, games: pd.DataFrame, base_params: Any, size: float, rep: int, *, seed: int = SIM_SEED
) -> np.ndarray:
    """Simulated G15 on the real drafts with champion effects of the given 1-SD size (gold)."""
    from src.research.power_sim import ScenarioSpec, simulate_replication

    spec = ScenarioSpec(
        scenario_id=600 + int(size),
        name=f"A6_T2_L_{int(size)}",
        truth="T2" if size > 0 else "zero",
        kind="L" if size > 0 else "zero",
        size=float(size),
        size_label=f"{int(size)}g",
        is_decision_size=False,
        n_reps=SIM_REPS,
        phase=1,
    )
    sim = simulate_replication(design, games, base_params, spec, rep, base_seed=seed)
    return np.asarray(sim.g15, float)


def implied_size(r_obs: float, sizes: Sequence[float], r_expected: Sequence[float]) -> float | str:
    """Read an observed r against the simulated r-by-size curve by linear interpolation."""
    sizes = np.asarray(sizes, float)
    r_e = np.asarray(r_expected, float)
    if not np.isfinite(r_obs):
        return float("nan")
    if r_obs <= r_e[0]:
        return float(sizes[0])
    if r_obs >= r_e[-1]:
        return f"above {int(sizes[-1])}"
    order = np.argsort(r_e)
    return float(np.interp(r_obs, r_e[order], sizes[order]))


# ---------------------------------------------------------------------------
# Full analysis
# ---------------------------------------------------------------------------


def _summ(vals: Sequence[float]) -> dict[str, float]:
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    if len(v) == 0:
        return {"median": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    return {
        "median": float(np.median(v)),
        "lo": float(np.percentile(v, 2.5)),
        "hi": float(np.percentile(v, 97.5)),
        "n": int(len(v)),
    }


def run_a6(root: Path | str = ".", *, quick: bool = False, progress: bool = True) -> dict[str, Any]:
    """Run the whole A6 plan and return an aggregates-only summary dictionary.

    ``quick=True`` uses small repetition counts, for a smoke test only.
    """
    from src.research.power_sim import BaseParameters

    root = Path(root)
    n_splits = 10 if quick else N_RANDOM_SPLITS
    n_boot = 10 if quick else N_BOOTSTRAP
    n_coef_boot = 50 if quick else N_COEF_BOOTSTRAP
    sim_reps = 5 if quick else SIM_REPS

    data = load_a6_data(root)
    g, d = data.games, data.design
    sids = g["series_id"].astype(str).to_numpy()
    strata = g["league_group"].astype(str).to_numpy()
    dates = g["series_start_date"].to_numpy()
    outcomes = {"g15": data.g15, "win": data.win}

    def log(msg: str) -> None:
        if progress:
            print(msg, flush=True)

    out: dict[str, Any] = {
        "experiment": "A6",
        "plan": "research/A6_champion_stability/PLAN.md",
        "quick": quick,
        "universe": "Draft",
        "blocks": [1, 2, 3, 4, 5],
        "vault_read": False,
        "blocks_6_to_9_outcomes_read": False,
        "n_games": int(len(g)),
        "n_series": int(len(np.unique(sids))),
        "games_by_league_group": {k: int(v) for k, v in g["league_group"].value_counts().sort_index().items()},
        "labels_sha256": data.labels_sha256,
        "seeds": {"split": SPLIT_SEED, "bootstrap": BOOT_SEED, "coef_bootstrap": COEF_BOOT_SEED, "sim": SIM_SEED},
        "min_picks_per_half": MIN_PICKS_PER_HALF,
        "n_random_splits": n_splits,
        "n_bootstrap": n_boot,
    }

    # 1. Penalties
    penalties: dict[str, float] = {}
    out["penalty_cv"] = {}
    for kind, y in outcomes.items():
        lam, scores = choose_penalty_cv(d, y, kind, sids)
        penalties[kind] = lam
        out["penalty_cv"][kind] = {"chosen": lam, "cv_loss": scores}
        log(f"penalty {kind}: {lam}")

    # 2. Random splits
    rng = np.random.default_rng(SPLIT_SEED)
    rand: dict[str, list[dict[str, float]]] = {"g15": [], "win": []}
    sign_agree = {kind: np.zeros(len(COMPOSITION_TERMS)) for kind in outcomes}
    for i in range(n_splits):
        mask = random_half_split(sids, strata, rng)
        for kind, y in outcomes.items():
            rand[kind].append(split_half_correlation(d, y, kind, mask, penalties[kind]))
            ca = composition_coefficients(d.subset(np.where(mask)[0]), y[mask], kind)
            cb = composition_coefficients(d.subset(np.where(~mask)[0]), y[~mask], kind)
            sign_agree[kind] += (np.sign(ca) == np.sign(cb)).astype(float)
        if (i + 1) % 50 == 0:
            log(f"random splits: {i + 1}/{n_splits}")

    # 3. Chronological split (point)
    chrono_mask = chrono_half_split(sids, strata, dates)
    chrono_pt = {kind: split_half_correlation(d, y, kind, chrono_mask, penalties[kind]) for kind, y in outcomes.items()}
    early_dates = pd.to_datetime(pd.Series(dates)[chrono_mask])
    late_dates = pd.to_datetime(pd.Series(dates)[~chrono_mask])

    # 4. Bootstrap: random r, chrono r and their difference
    brng = np.random.default_rng(BOOT_SEED)
    boot = {kind: {"random": [], "chrono": [], "diff": []} for kind in outcomes}
    for b in range(n_boot):
        idx = bootstrap_series_index(sids, brng)
        d_b = d.subset(idx)
        s_b, st_b, dt_b = sids[idx], strata[idx], dates[idx]
        m_rand = random_half_split(s_b, st_b, brng)  # by original series id
        m_chr = chrono_half_split(s_b, st_b, dt_b)
        for kind, y in outcomes.items():
            yb = y[idx]
            r_r = split_half_correlation(d_b, yb, kind, m_rand, penalties[kind])["pearson"]
            r_c = split_half_correlation(d_b, yb, kind, m_chr, penalties[kind])["pearson"]
            boot[kind]["random"].append(r_r)
            boot[kind]["chrono"].append(r_c)
            boot[kind]["diff"].append(r_c - r_r)
        if (b + 1) % 50 == 0:
            log(f"bootstrap: {b + 1}/{n_boot}")

    out["champion_reliability"] = {}
    for kind in outcomes:
        pear = [x["pearson"] for x in rand[kind]]
        spear = [x["spearman"] for x in rand[kind]]
        nch = [x["n_champs"] for x in rand[kind]]
        r_med = float(np.nanmedian(pear))
        bi = _summ(boot[kind]["random"])
        out["champion_reliability"][kind] = {
            "penalty": penalties[kind],
            "random_split": {
                "pearson_median": r_med,
                "pearson_split_spread": _summ(pear),
                "spearman_median": float(np.nanmedian(spear)),
                "n_champs_median": float(np.median(nch)),
                "pearson_boot_interval": {"lo": bi["lo"], "hi": bi["hi"], "n": bi["n"]},
                "spearman_brown_full": spearman_brown(r_med),
                "spearman_brown_interval": {"lo": spearman_brown(bi["lo"]), "hi": spearman_brown(bi["hi"])},
            },
            "chrono_split": {
                "pearson": chrono_pt[kind]["pearson"],
                "spearman": chrono_pt[kind]["spearman"],
                "n_champs": chrono_pt[kind]["n_champs"],
                "pearson_boot_interval": {k: v for k, v in _summ(boot[kind]["chrono"]).items() if k in ("lo", "hi", "n")},
                "diff_chrono_minus_random_boot": _summ(boot[kind]["diff"]),
            },
        }
    out["chrono_halves"] = {
        "early_games": int(chrono_mask.sum()),
        "late_games": int((~chrono_mask).sum()),
        "early_dates": [str(early_dates.min().date()), str(early_dates.max().date())],
        "late_dates": [str(late_dates.min().date()), str(late_dates.max().date())],
    }
    log("champion reliability done")

    # 5. Simulation calibration (G15 only; win against the zero-effect run)
    bp_path = root / "derived" / "research" / "C0" / "base_parameters.json"
    with bp_path.open("r", encoding="utf-8") as fh:
        bp = BaseParameters.from_dict(json.load(fh))
    srng = np.random.default_rng(SIM_SEED)
    sim_curve: dict[str, Any] = {}
    for size in SIM_SIZES:
        rs = []
        for rep in range(sim_reps):
            y_sim = simulate_t2_g15(d, g, bp, size, rep)
            mask = random_half_split(sids, strata, srng)
            rs.append(split_half_correlation(d, y_sim, "g15", mask, penalties["g15"])["pearson"])
        sim_curve[str(int(size))] = _summ(rs)
        log(f"simulation size {int(size)}: median r {sim_curve[str(int(size))]['median']:.3f}")
    sizes = list(SIM_SIZES)
    r_exp = [sim_curve[str(int(s))]["median"] for s in sizes]
    rel_g = out["champion_reliability"]["g15"]["random_split"]
    out["simulation_calibration_g15"] = {
        "sizes_gold_per_sd": sizes,
        "r_by_size": sim_curve,
        "implied_size_point": implied_size(rel_g["pearson_median"], sizes, r_exp),
        "implied_size_interval": [
            implied_size(rel_g["pearson_boot_interval"]["lo"], sizes, r_exp),
            implied_size(rel_g["pearson_boot_interval"]["hi"], sizes, r_exp),
        ],
        "base_parameters": "derived/research/C0/base_parameters.json (frozen in C0)",
    }
    log("simulation calibration done")

    # 6. Composition scores
    comp: dict[str, Any] = {}
    for kind, y in outcomes.items():
        comp[kind] = {
            "all_750": composition_bootstrap(d, y, kind, sids, n_boot=n_coef_boot, seed=COEF_BOOT_SEED),
            "early": composition_bootstrap(
                d.subset(np.where(chrono_mask)[0]), y[chrono_mask], kind, sids[chrono_mask], n_boot=n_coef_boot, seed=COEF_BOOT_SEED
            ),
            "late": composition_bootstrap(
                d.subset(np.where(~chrono_mask)[0]), y[~chrono_mask], kind, sids[~chrono_mask], n_boot=n_coef_boot, seed=COEF_BOOT_SEED
            ),
            "sign_agreement_random_splits": {
                t: float(sign_agree[kind][i] / n_splits) for i, t in enumerate(COMPOSITION_TERMS)
            },
        }
        for t in COMPOSITION_TERMS:
            e, l = comp[kind]["early"][t], comp[kind]["late"][t]
            overlap = not (e["hi"] < l["lo"] or l["hi"] < e["lo"])
            comp[kind].setdefault("stable", {})[t] = bool(
                comp[kind]["sign_agreement_random_splits"][t] >= 0.8 and overlap
            )
        log(f"composition {kind} done")
    out["composition"] = comp
    out["composition_units"] = {
        "g15": "gold per +1.0 difference in team-average label (blue minus red)",
        "win": "log-odds per +1.0 difference in team-average label (blue minus red)",
    }
    return out


def save_summary(summary: dict[str, Any], root: Path | str = ".") -> Path:
    path = Path(root) / "derived" / "research" / "A6" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    return path
