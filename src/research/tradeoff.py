"""X1: scaling and engage across game states (exploratory, D-023).

Implements ``research/X1_scaling_tradeoff/PLAN.md``. Written by Claude (D-019);
run by the owner in PyCharm. Exploratory: no verdicts. Associations, not causal
draft effects.

- One consistent sample: Draft-universe development games, blocks 1-9 (no vault).
- Exposure model (A): G15 ~ rating + scaling diff + engage diff, shared spread.
- Conditional win model (B): win ~ rating + G15 + label diffs + behind/ahead tilts.
- Net effect: p(D) = sum_g q(g; D) pi(g; D), side-averaged, at even rating,
  against an average opponent, decomposed into exposure / conditional / interaction
  and by team state (behind < -1,500 <= level <= +1,500 < ahead).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.research.draft_models import ELO_SCALE, G15_SCALE, DraftDesign, _fit_logistic_ridge, _solve_linear_ridge
from src.research.recovery import cluster_logit, load_b5_data

SCALING_COL, ENGAGE_COL = 0, 1
BEHIND_EDGE, AHEAD_EDGE = -1500.0, 1500.0
GRID = np.arange(-10000.0, 10000.0 + 1, 50.0)
DEFICITS: tuple[int, ...] = (1500, 2000, 2500, 3000)
N_BOOT: int = 1000
BOOT_SEED: int = 42
MIN_CELL: int = 20
MIN_SUPPORT: int = 30

A_NAMES = ["intercept", "rating", "scaling_diff", "engage_diff"]
B_NAMES = ["intercept", "rating", "g15", "scaling_diff", "engage_diff",
           "scaling_tilt_behind", "scaling_tilt_ahead", "engage_tilt_behind", "engage_tilt_ahead"]
D_NAMES = ["intercept", "rating", "scaling_diff", "engage_diff"]


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# Design matrices
# ---------------------------------------------------------------------------


def centered_team_scores(design: DraftDesign) -> tuple[np.ndarray, np.ndarray]:
    """Centered team-average (scaling, engage) for blue and red, shape (n, 2)."""
    c = np.array([design.label_centers["scaling"], design.label_centers["engage"]])
    zb = design.team_labels_blue[:, [SCALING_COL, ENGAGE_COL]] - c
    zr = design.team_labels_red[:, [SCALING_COL, ENGAGE_COL]] - c
    return zb, zr


def design_a(design: DraftDesign) -> np.ndarray:
    return np.column_stack([np.ones(design.n_games), design.elo_diff / ELO_SCALE,
                            design.X_label_diff[:, SCALING_COL], design.X_label_diff[:, ENGAGE_COL]])


def design_b(design: DraftDesign, g15: np.ndarray) -> np.ndarray:
    g = np.asarray(g15, float)
    zb, zr = centered_team_scores(design)
    d_b, d_r = np.maximum(-g, 0) / G15_SCALE, np.maximum(g, 0) / G15_SCALE  # deficits
    a_b, a_r = d_r, d_b  # leads
    behind = zb * d_b[:, None] - zr * d_r[:, None]
    ahead = zb * a_b[:, None] - zr * a_r[:, None]
    return np.column_stack([np.ones(design.n_games), design.elo_diff / ELO_SCALE, g / G15_SCALE,
                            design.X_label_diff[:, SCALING_COL], design.X_label_diff[:, ENGAGE_COL],
                            behind[:, 0], ahead[:, 0], behind[:, 1], ahead[:, 1]])


def design_direct(design: DraftDesign) -> np.ndarray:
    return design_a(design)


@dataclass
class Fit:
    a: np.ndarray  # exposure coefficients (A_NAMES)
    sigma: float
    resid: np.ndarray
    b: np.ndarray  # conditional win coefficients (B_NAMES)
    direct: np.ndarray  # pregame win coefficients (D_NAMES)


def fit_all(design: DraftDesign, g15: np.ndarray, win: np.ndarray) -> Fit:
    ZA = design_a(design)
    a, sigma = _solve_linear_ridge(ZA, np.asarray(g15, float), np.zeros(ZA.shape[1]))
    resid = np.asarray(g15, float) - ZA @ a
    ZB = design_b(design, g15)
    b = _fit_logistic_ridge(ZB, np.asarray(win, float), np.zeros(ZB.shape[1]))
    ZD = design_direct(design)
    dct = _fit_logistic_ridge(ZD, np.asarray(win, float), np.zeros(ZD.shape[1]))
    return Fit(a=a, sigma=float(sigma), resid=resid, b=b, direct=dct)


# ---------------------------------------------------------------------------
# Team-view integration
# ---------------------------------------------------------------------------


def _q_blue(b: np.ndarray, g: np.ndarray, zb: np.ndarray, zr: np.ndarray) -> np.ndarray:
    """Conditional P(blue wins) on G15 values g, for centered team scores zb, zr (each (2,)), even rating."""
    d_b, d_r = np.maximum(-g, 0) / G15_SCALE, np.maximum(g, 0) / G15_SCALE
    diff = zb - zr
    eta = (b[0] + b[2] * g / G15_SCALE + b[3] * diff[0] + b[4] * diff[1]
           + b[5] * (zb[0] * d_b - zr[0] * d_r) + b[6] * (zb[0] * d_r - zr[0] * d_b)
           + b[7] * (zb[1] * d_b - zr[1] * d_r) + b[8] * (zb[1] * d_r - zr[1] * d_b))
    return _sig(eta)


def team_view(fit: Fit, shift: np.ndarray, *, noise: str = "normal") -> dict[str, dict[str, np.ndarray]]:
    """Points (team-perspective G15), weights pi and conditional win q for the team as blue and as red.

    ``shift`` = the team's centered (scaling, engage); the opponent sits at the centre (0, 0).
    """
    shift = np.asarray(shift, float)
    zero = np.zeros(2)
    out = {}
    for side in ("blue", "red"):
        if side == "blue":
            zb, zr, sgn = shift, zero, 1.0
        else:
            zb, zr, sgn = zero, shift, -1.0
        diff = zb - zr
        mu = fit.a[0] + fit.a[2] * diff[0] + fit.a[3] * diff[1]  # blue-perspective mean, even rating
        if noise == "normal":
            g = GRID
            w = stats.norm.pdf(g, mu, fit.sigma)
            w = w / w.sum()
        elif noise == "empirical":
            g = mu + fit.resid
            w = np.full(len(g), 1.0 / len(g))
        else:
            raise ValueError(noise)
        qb = _q_blue(fit.b, g, zb, zr)
        q_team = qb if side == "blue" else 1.0 - qb
        out[side] = {"g_team": sgn * g, "w": w, "q": q_team}
    return out


def band_of(g_team: np.ndarray) -> np.ndarray:
    return np.where(g_team < BEHIND_EDGE, "behind", np.where(g_team > AHEAD_EDGE, "ahead", "level"))


def net_effect(fit: Fit, shift: np.ndarray, *, noise: str = "normal") -> dict[str, Any]:
    """Side-averaged p, delta-p vs the average draft, its decomposition, and contributions by state."""
    tv_d = team_view(fit, shift, noise=noise)
    tv_0 = team_view(fit, np.zeros(2), noise=noise)
    res: dict[str, Any] = {"p_draft": 0.0, "p_average": 0.0, "exposure": 0.0, "conditional": 0.0,
                           "by_state": {s: {"pi_draft": 0.0, "pi_average": 0.0, "contrib_delta": 0.0}
                                        for s in ("behind", "level", "ahead")}}
    for side in ("blue", "red"):
        D, Z = tv_d[side], tv_0[side]
        if noise == "normal":
            q0_on_D = Z["q"]  # same grid points
            qD_on_0 = D["q"]
        else:
            # empirical points differ by side/draft: evaluate q of the other draft on these points
            fitq = lambda shift_, pts: (_q_blue(fit.b, pts, *(shift_, np.zeros(2))) if side == "blue"
                                        else 1.0 - _q_blue(fit.b, -pts, np.zeros(2), shift_))
            q0_on_D = fitq(np.zeros(2), D["g_team"])
            qD_on_0 = fitq(np.asarray(shift, float), Z["g_team"])
        pD = float(np.sum(D["w"] * D["q"]))
        p0 = float(np.sum(Z["w"] * Z["q"]))
        exp_part = float(np.sum(D["w"] * q0_on_D) - p0)
        cond_part = float(np.sum(Z["w"] * qD_on_0) - p0)
        res["p_draft"] += 0.5 * pD
        res["p_average"] += 0.5 * p0
        res["exposure"] += 0.5 * exp_part
        res["conditional"] += 0.5 * cond_part
        bD, b0 = band_of(D["g_team"]), band_of(Z["g_team"])
        for s in ("behind", "level", "ahead"):
            st = res["by_state"][s]
            st["pi_draft"] += 0.5 * float(D["w"][bD == s].sum())
            st["pi_average"] += 0.5 * float(Z["w"][b0 == s].sum())
            st["contrib_delta"] += 0.5 * (float(np.sum((D["w"] * D["q"])[bD == s]))
                                          - float(np.sum((Z["w"] * Z["q"])[b0 == s])))
    res["delta_p"] = res["p_draft"] - res["p_average"]
    res["interaction"] = res["delta_p"] - res["exposure"] - res["conditional"]
    res["mean_g15_shift_team"] = float(fit.a[2] * shift[0] + fit.a[3] * shift[1])
    return res


def direct_delta(fit: Fit, shift: np.ndarray) -> float:
    """Side-averaged pregame delta-p from the direct model (no G15)."""
    c = fit.direct
    s = np.asarray(shift, float)
    p_blue = _sig(c[0] + c[2] * s[0] + c[3] * s[1])
    p_red = 1 - _sig(c[0] - c[2] * s[0] - c[3] * s[1])
    p0 = 0.5 * (_sig(c[0]) + 1 - _sig(c[0]))
    return float(0.5 * (p_blue + p_red) - p0)


def win_when_behind(fit: Fit, deficit: float, shift: np.ndarray) -> float:
    """Side-averaged conditional P(win) for a team behind by ``deficit`` at even rating."""
    g = np.array([-float(deficit)])
    s = np.asarray(shift, float)
    p_blue = _q_blue(fit.b, g, s, np.zeros(2))[0]
    p_red = 1.0 - _q_blue(fit.b, -g, np.zeros(2), s)[0]
    return float(0.5 * (p_blue + p_red))


# ---------------------------------------------------------------------------
# Support
# ---------------------------------------------------------------------------


def team_rows(design: DraftDesign, g15: np.ndarray) -> pd.DataFrame:
    """Two rows per game (blue, red): team G15, team scaling, engage (raw averages), rating gap."""
    g = np.asarray(g15, float)
    lb, lr = design.team_labels_blue, design.team_labels_red
    return pd.DataFrame({
        "g_team": np.concatenate([g, -g]),
        "scaling": np.concatenate([lb[:, SCALING_COL], lr[:, SCALING_COL]]),
        "engage": np.concatenate([lb[:, ENGAGE_COL], lr[:, ENGAGE_COL]]),
        "rating_gap": np.concatenate([design.elo_diff, -design.elo_diff]),
    })


def support_table(tr: pd.DataFrame, lo: float = 1500, hi: float = 3000) -> pd.DataFrame:
    """Behind team-games (deficit in [lo, hi]) by tercile of engage x scaling x rating gap."""
    cuts = {c: np.quantile(tr[c], [1 / 3, 2 / 3]) for c in ("engage", "scaling", "rating_gap")}
    behind = tr[(tr["g_team"] <= -lo) & (tr["g_team"] >= -hi)].copy()
    for c in cuts:
        behind[c + "_t"] = np.digitize(behind[c], cuts[c])  # 0 low, 1 mid, 2 high
    tab = behind.groupby(["engage_t", "scaling_t", "rating_gap_t"]).size()
    full = pd.MultiIndex.from_product([[0, 1, 2]] * 3, names=["engage_t", "scaling_t", "rating_gap_t"])
    return tab.reindex(full, fill_value=0).rename("team_games").reset_index()


def support_count(tr: pd.DataFrame, deficit: float, col: str, centre: float, sd: float) -> int:
    m = (np.abs(tr["g_team"] + deficit) <= 500) & (np.abs(tr[col] - centre) <= 0.5 * sd)
    return int(m.sum())


# ---------------------------------------------------------------------------
# Full analysis
# ---------------------------------------------------------------------------


def _iv(draws: np.ndarray) -> dict[str, float]:
    return {"lo": float(np.percentile(draws, 2.5)), "hi": float(np.percentile(draws, 97.5))}


def run_x1(root: Path | str = ".", *, quick: bool = False, progress: bool = True) -> dict[str, Any]:
    root = Path(root)
    n_boot = 50 if quick else N_BOOT
    data = load_b5_data(root)
    g, d, g15, y = data.games, data.design, data.g15, data.win
    sids = g["series_id"].astype(str).to_numpy()

    def log(msg: str) -> None:
        if progress:
            print(msg, flush=True)

    tr = team_rows(d, g15)
    sd_s, sd_e = float(tr["scaling"].std(ddof=1)), float(tr["engage"].std(ddof=1))
    shifts = {"scaling +1 SD": np.array([sd_s, 0.0]), "engage +1 SD": np.array([0.0, sd_e]),
              "scaling -1 SD": np.array([-sd_s, 0.0]), "engage -1 SD": np.array([0.0, -sd_e])}

    out: dict[str, Any] = {
        "experiment": "X1", "plan": "research/X1_scaling_tradeoff/PLAN.md", "status": "exploratory", "quick": quick,
        "notice": "Exploratory, no verdicts. Associations, not causal draft effects.",
        "universe": "Draft", "vault_read": False, "n_games": int(len(g)), "n_series": int(len(np.unique(sids))),
        "labels_sha256": data.labels_sha256, "n_bootstrap": n_boot, "seed": BOOT_SEED,
        "sd_team_scaling": sd_s, "sd_team_engage": sd_e,
        "team_corr_scaling_engage": float(np.corrcoef(tr["scaling"], tr["engage"])[0, 1]),
        "state_edges": [BEHIND_EDGE, AHEAD_EDGE],
    }

    # Point fits + clustered intervals
    fit = fit_all(d, g15, y)
    import statsmodels.api as sm

    ZA = design_a(d)
    ols = sm.OLS(g15, ZA).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(sids)[0]})
    ci = np.asarray(ols.conf_int())
    out["exposure_model"] = {n: {"est": float(ols.params[i]), "lo": float(ci[i, 0]), "hi": float(ci[i, 1])}
                             for i, n in enumerate(A_NAMES)}
    out["exposure_model"]["residual_sd"] = fit.sigma
    out["conditional_model"] = cluster_logit(design_b(d, g15), y, sids, B_NAMES)
    out["direct_model"] = cluster_logit(design_direct(d), y, sids, D_NAMES)
    log("point fits done")

    # Bootstrap
    uniq, inv = np.unique(sids, return_inverse=True)
    rows_of = [np.where(inv == i)[0] for i in range(len(uniq))]
    rng = np.random.default_rng(BOOT_SEED)
    keys = ["delta_p", "exposure", "conditional", "interaction", "mean_g15_shift_team"]
    boot: dict[str, dict[str, list[float]]] = {k: {m: [] for m in keys + ["direct", "behind", "level", "ahead"]}
                                               for k in shifts}
    boot_wb: dict[str, dict[int, list[float]]] = {k: {dfc: [] for dfc in DEFICITS} for k in shifts}
    boot_wb_avg: dict[int, list[float]] = {dfc: [] for dfc in DEFICITS}
    for bi in range(n_boot):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(uniq), size=len(uniq))])
        fb = fit_all(d.subset(idx), g15[idx], y[idx])
        for k, sh in shifts.items():
            ne = net_effect(fb, sh)
            for m in keys:
                boot[k][m].append(ne[m])
            boot[k]["direct"].append(direct_delta(fb, sh))
            for s in ("behind", "level", "ahead"):
                boot[k][s].append(ne["by_state"][s]["contrib_delta"])
            for dfc in DEFICITS:
                boot_wb[k][dfc].append(win_when_behind(fb, dfc, sh))
        for dfc in DEFICITS:
            boot_wb_avg[dfc].append(win_when_behind(fb, dfc, np.zeros(2)))
        if progress and (bi + 1) % 200 == 0:
            log(f"bootstrap {bi + 1}/{n_boot}")

    # Net effects
    ne_out: dict[str, Any] = {}
    for k, sh in shifts.items():
        ne = net_effect(fit, sh)
        ne_emp = net_effect(fit, sh, noise="empirical")
        row = {m: {"est": ne[m], **_iv(np.array(boot[k][m]))} for m in keys}
        row["direct_model_delta_p"] = {"est": direct_delta(fit, sh), **_iv(np.array(boot[k]["direct"]))}
        row["by_state"] = {s: {**ne["by_state"][s], **_iv(np.array(boot[k][s]))} for s in ("behind", "level", "ahead")}
        row["p_draft"], row["p_average"] = ne["p_draft"], ne["p_average"]
        row["empirical_noise"] = {m: ne_emp[m] for m in ("delta_p", "exposure", "conditional", "interaction")}
        ne_out[k] = row
    out["net_effects"] = ne_out
    log("net effects done")

    # Win when behind + support flags
    wb: dict[str, Any] = {}
    centres = {"scaling": d.label_centers["scaling"], "engage": d.label_centers["engage"]}
    for dfc in DEFICITS:
        r = {"average": {"p": win_when_behind(fit, dfc, np.zeros(2)), **_iv(np.array(boot_wb_avg[dfc])),
                         "support_scaling": support_count(tr, dfc, "scaling", centres["scaling"], sd_s),
                         "support_engage": support_count(tr, dfc, "engage", centres["engage"], sd_e)}}
        for k, sh in shifts.items():
            col = "scaling" if "scaling" in k else "engage"
            sd = sd_s if col == "scaling" else sd_e
            centre = centres[col] + (sh[0] if col == "scaling" else sh[1])
            n_sup = support_count(tr, dfc, col, centre, sd)
            r[k] = {"p": win_when_behind(fit, dfc, sh), **_iv(np.array(boot_wb[k][dfc])),
                    "support": n_sup, "extrapolated": bool(n_sup < MIN_SUPPORT)}
        wb[str(dfc)] = r
    out["win_when_behind"] = wb
    out["min_support"] = MIN_SUPPORT

    st = support_table(tr)
    out["support_table_1500_3000"] = {
        "cells": st.to_dict(orient="records"), "n_team_games": int(st["team_games"].sum()),
        "n_cells_below_min": int((st["team_games"] < MIN_CELL).sum()), "min_cell": MIN_CELL,
        "tercile_note": "terciles over all 2 x n development team-games; 0 = low, 1 = middle, 2 = high",
    }
    log("support done")
    return out


def save_summary(summary: dict[str, Any], root: Path | str = ".") -> Path:
    path = Path(root) / "derived" / "research" / "X1" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    return path
