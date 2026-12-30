"""B5: does the draft change recovery from a bad early game? (recovery go/no-go)

Implements ``research/B5_recovery/PLAN.md`` (``DECISIONS.md`` D-012, D-016, D-018).
Written by Claude (D-019); run by the owner in PyCharm.

These are **conditional models** of the win given the gold lead at 15 (G15):
associations, not causal draft effects.

Hard rules enforced here:

- Draft-universe development games only (blocks 1-9). No vault row can enter.
- The H2/H3 coefficients are fitted once on all development games (D-018).
- Family comparisons use rolling-origin folds; penalties are tuned on blocks 3-5.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.research.draft_models import (
    DEFAULT_PENALTY_GRID,
    DEFAULT_SLOPE_PENALTY_GRID,
    ELO_SCALE,
    G15_SCALE,
    DraftDesign,
    F0WinModel,
    F1WinModel,
    F2WinModel,
    F4WinModel,
    _fit_logistic_ridge,
)
from src.research.exposure import CONFIRMATION_BLOCKS, TUNING_BLOCKS, load_b4_data
from src.research.metrics import (
    calibration_intercept_slope,
    paired_series_bootstrap,
    per_game_brier_score,
    per_game_log_loss,
)
from src.research.splits import GAME_KEY_COLS

N_BOOT: int = 2000
BOOT_SEED: int = 42
DEFICITS: tuple[int, ...] = (1500, 2000, 2500, 3000)
HEADLINE_DEFICIT: int = 2000
ENGAGE_COL: int = 1  # position of engage in the label arrays
ECC_COL: int = 3  # centered engage x hard_cc


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass
class B5Data:
    games: pd.DataFrame
    design: DraftDesign
    g15: np.ndarray
    win: np.ndarray
    labels_sha256: str


def load_b5_data(root: Path | str = ".") -> B5Data:
    """Development games (blocks 1-9, Draft universe), their design, G15 and the win."""
    root = Path(root)
    b4 = load_b4_data(root)
    keys = b4.games[list(GAME_KEY_COLS)]
    g_raw = pd.read_parquet(root / "derived" / "games.parquet",
                            columns=[*GAME_KEY_COLS, "blue_team_id", "winner_team_id"])
    for c in GAME_KEY_COLS:
        g_raw[c] = g_raw[c].astype(str)
    gw = keys.merge(g_raw, on=list(GAME_KEY_COLS), how="left", validate="one_to_one")
    if gw["winner_team_id"].isna().any():
        raise ValueError("Missing winner for a development game")
    win = (gw["winner_team_id"].astype(str) == gw["blue_team_id"].astype(str)).to_numpy(float)
    return B5Data(games=b4.games, design=b4.design, g15=b4.gold[15], win=win, labels_sha256=b4.labels_sha256)


# ---------------------------------------------------------------------------
# Focused coefficient models
# ---------------------------------------------------------------------------


def h_design(design: DraftDesign, g15: np.ndarray, *, h3: bool = False, rating_x_deficit: bool = False,
             with_rating: bool = True) -> tuple[np.ndarray, list[str]]:
    """Columns of the focused H2 (or H3) logistic model, blue's perspective."""
    if design.X_label_diff is None:
        raise ValueError("design has no labels")
    g = np.asarray(g15, float)
    tilt = design.label_tilt_matrix(g)
    cols = [np.ones(design.n_games)]
    names = ["intercept"]
    if with_rating:
        cols.append(design.elo_diff / ELO_SCALE)
        names.append("rating")
    cols += [g / G15_SCALE, design.X_label_diff[:, ENGAGE_COL], tilt[:, ENGAGE_COL]]
    names += ["g15", "engage_diff", "engage_tilt"]
    if h3:
        cols += [design.X_label_diff[:, ECC_COL], tilt[:, ECC_COL]]
        names += ["ecc_diff", "ecc_tilt"]
    if rating_x_deficit:
        cols.append((design.elo_diff / ELO_SCALE) * (np.abs(g) / G15_SCALE))
        names.append("rating_x_deficit")
    return np.column_stack(cols), names


def fit_logit(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    return _fit_logistic_ridge(Z, np.asarray(y, float), np.zeros(Z.shape[1]))


def cluster_logit(Z: np.ndarray, y: np.ndarray, groups: np.ndarray, names: list[str]) -> dict[str, dict[str, float]]:
    """Logit MLE with series-clustered (sandwich) standard errors; 95% Wald intervals."""
    import statsmodels.api as sm

    res = sm.Logit(np.asarray(y, float), Z).fit(disp=0, cov_type="cluster",
                                                cov_kwds={"groups": pd.factorize(np.asarray(groups))[0]})
    ci = np.asarray(res.conf_int(alpha=0.05))
    params = np.asarray(res.params)
    se = np.asarray(res.bse)
    return {n: {"est": float(params[i]), "se": float(se[i]), "lo": float(ci[i, 0]), "hi": float(ci[i, 1])}
            for i, n in enumerate(names)}


def bootstrap_logit(Z: np.ndarray, y: np.ndarray, series_ids: np.ndarray, *, n_boot: int, seed: int) -> np.ndarray:
    """Coefficient draws from a whole-series bootstrap (rows = resamples)."""
    y = np.asarray(y, float)
    sids = np.asarray(series_ids).astype(str)
    uniq, inv = np.unique(sids, return_inverse=True)
    rows_of = [np.where(inv == i)[0] for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, Z.shape[1]))
    for b in range(n_boot):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(uniq), size=len(uniq))])
        out[b] = fit_logit(Z[idx], y[idx])
    return out


def verdict_positive(lo: float, hi: float, est: float) -> str:
    if lo > 0:
        return "supported"
    if hi < 0 or est <= 0:
        return "not supported"
    return "inconclusive"


def combined_verdict(v_cluster: str, v_boot: str) -> str:
    """Plan rule: if the two intervals disagree on the verdict, report 'borderline'."""
    return v_cluster if v_cluster == v_boot else f"borderline (clustered: {v_cluster}; bootstrap: {v_boot})"


# ---------------------------------------------------------------------------
# Coach terms and matched-p resilience
# ---------------------------------------------------------------------------


def win_prob_behind(theta: dict[str, float], deficit: float, engage_shift: float) -> float:
    """Side-averaged P(win) for a team behind by ``deficit`` gold at 15, at even rating.

    ``engage_shift`` = the team's team-average engage minus the centre (in label points);
    the opponent sits at the centre. Uses the focused H2 model's coefficients.
    """
    d_k = deficit / G15_SCALE
    a = theta["intercept"]
    b = theta["g15"]
    c = theta["engage_diff"]
    t = theta["engage_tilt"]
    # Team as blue: G15 = -deficit; engage diff = +shift; tilt = shift * d
    p_blue = 1.0 / (1.0 + np.exp(-(a + b * (-d_k) + c * engage_shift + t * engage_shift * d_k)))
    # Team as red: G15 = +deficit; engage diff = -shift; tilt column = -(shift * d)
    logit_blue = a + b * d_k + c * (-engage_shift) - t * engage_shift * d_k
    p_red = 1.0 - 1.0 / (1.0 + np.exp(-logit_blue))
    return float(0.5 * (p_blue + p_red))


def matched_p_resilience(theta: dict[str, float], deficits: np.ndarray, engage_shift: float) -> float:
    """Mean win probability over the reference distribution of deficits (exposure held fixed)."""
    return float(np.mean([win_prob_behind(theta, d, engage_shift) for d in deficits]))


# ---------------------------------------------------------------------------
# Family comparison (descriptive)
# ---------------------------------------------------------------------------


def rolling_win_predictions(design, g15, y, blocks, factory, *, scored_blocks=TUNING_BLOCKS + CONFIRMATION_BLOCKS):
    p = np.full(len(y), np.nan)
    blocks = np.asarray(blocks, int)
    for b in scored_blocks:
        tr, te = np.where(blocks < b)[0], np.where(blocks == b)[0]
        m = factory().fit(design.subset(tr), g15[tr], y[tr])
        p[te] = m.predict(design.subset(te), g15[te])
    return p


def tune_win_penalties(design, g15, y, blocks, model_cls) -> dict[str, Any]:
    """Intercept penalty first (no slope index), then slope penalty given it; pooled tuning log loss."""
    tune = np.isin(np.asarray(blocks, int), TUNING_BLOCKS)

    def ll(factory) -> float:
        p = rolling_win_predictions(design, g15, y, blocks, factory, scored_blocks=TUNING_BLOCKS)
        return float(np.mean(per_game_log_loss(y[tune], p[tune])))

    int_scores = {str(l): ll(lambda l=l: model_cls(penalty=l, include_slope=False)) for l in DEFAULT_PENALTY_GRID}
    lam = float(min(DEFAULT_PENALTY_GRID, key=lambda l: int_scores[str(l)]))
    slope_scores = {str(s): ll(lambda s=s: model_cls(penalty=lam, slope_penalty=s, include_slope=True))
                    for s in DEFAULT_SLOPE_PENALTY_GRID}
    lam_s = float(min(DEFAULT_SLOPE_PENALTY_GRID, key=lambda s: slope_scores[str(s)]))
    return {"penalty": lam, "slope_penalty": lam_s, "tuning_ll_intercept": int_scores, "tuning_ll_slope": slope_scores}


def win_metrics(y, p) -> dict[str, float]:
    cal = calibration_intercept_slope(y, p)
    return {"n": int(len(y)), "log_loss": float(np.mean(per_game_log_loss(y, p))),
            "brier": float(np.mean(per_game_brier_score(y, p))),
            "cal_intercept": float(cal["intercept"]), "cal_slope": float(cal["slope"])}


def ll_gain(y, p_base, p_cand, series_ids, n_boot: int) -> dict[str, float]:
    res = paired_series_bootstrap(series_ids, per_game_log_loss(y, p_base), per_game_log_loss(y, p_cand),
                                  n_resamples=n_boot, seed=BOOT_SEED)
    return {"gain": res["point_estimate"], "lo": res["ci_low"], "hi": res["ci_high"]}


# ---------------------------------------------------------------------------
# Full analysis
# ---------------------------------------------------------------------------


def run_b5(root: Path | str = ".", *, quick: bool = False, progress: bool = True) -> dict[str, Any]:
    """Run the whole B5 plan and return an aggregates-only summary."""
    root = Path(root)
    n_boot = 100 if quick else N_BOOT
    data = load_b5_data(root)
    g, d, g15, y = data.games, data.design, data.g15, data.win
    sids = g["series_id"].astype(str).to_numpy()
    blocks = g["block"].astype(int).to_numpy()
    season = g["season"].astype(str).to_numpy()
    conf = np.isin(blocks, CONFIRMATION_BLOCKS)

    def log(msg: str) -> None:
        if progress:
            print(msg, flush=True)

    out: dict[str, Any] = {
        "experiment": "B5", "plan": "research/B5_recovery/PLAN.md", "quick": quick,
        "conditional_model_notice": "Win given the gold lead at 15: association, not causal draft effects.",
        "universe": "Draft", "vault_read": False, "n_games": int(len(g)), "n_series": int(len(np.unique(sids))),
        "by_season": {s: int((season == s).sum()) for s in sorted(np.unique(season))},
        "n_confirmation_games": int(conf.sum()), "labels_sha256": data.labels_sha256,
        "n_bootstrap": n_boot, "seeds": {"bootstrap": BOOT_SEED},
    }
    # Support: team-games behind by the deficits
    team_deficit = np.abs(g15)  # the behind team's deficit, one per game
    out["support_behind_at_least"] = {str(k): int((team_deficit >= k).sum()) for k in DEFICITS}
    out["support_behind_1500_3000"] = int(((team_deficit >= 1500) & (team_deficit <= 3000)).sum())

    # Engage scale: SD of team-average engage over team-games (label points)
    eng_team = np.concatenate([d.team_labels_blue[:, ENGAGE_COL], d.team_labels_red[:, ENGAGE_COL]])
    sd_eng = float(np.std(eng_team, ddof=1))
    out["sd_team_engage"] = sd_eng

    # 1. H2 and H3
    claims: dict[str, Any] = {}
    Z2, n2 = h_design(d, g15)
    cl2 = cluster_logit(Z2, y, sids, n2)
    draws2 = bootstrap_logit(Z2, y, sids, n_boot=n_boot, seed=BOOT_SEED)
    bt2 = {n: {"lo": float(np.percentile(draws2[:, i], 2.5)), "hi": float(np.percentile(draws2[:, i], 97.5))}
           for i, n in enumerate(n2)}
    th = cl2["engage_tilt"]
    v_c = verdict_positive(th["lo"], th["hi"], th["est"])
    v_b = verdict_positive(bt2["engage_tilt"]["lo"], bt2["engage_tilt"]["hi"], th["est"])
    claims["B5-H2"] = {**th, "boot_lo": bt2["engage_tilt"]["lo"], "boot_hi": bt2["engage_tilt"]["hi"],
                       "verdict_clustered": v_c, "verdict_bootstrap": v_b, "verdict": combined_verdict(v_c, v_b)}
    out["h2_model"] = {"clustered": cl2, "bootstrap": bt2}
    log(f"H2: {claims['B5-H2']['verdict']}")

    Z3, n3 = h_design(d, g15, h3=True)
    cl3 = cluster_logit(Z3, y, sids, n3)
    draws3 = bootstrap_logit(Z3, y, sids, n_boot=n_boot, seed=BOOT_SEED)
    bt3 = {n: {"lo": float(np.percentile(draws3[:, i], 2.5)), "hi": float(np.percentile(draws3[:, i], 97.5))}
           for i, n in enumerate(n3)}
    t3 = cl3["ecc_tilt"]
    v_c3 = verdict_positive(t3["lo"], t3["hi"], t3["est"])
    v_b3 = verdict_positive(bt3["ecc_tilt"]["lo"], bt3["ecc_tilt"]["hi"], t3["est"])
    claims["B5-H3"] = {**t3, "boot_lo": bt3["ecc_tilt"]["lo"], "boot_hi": bt3["ecc_tilt"]["hi"],
                       "verdict_clustered": v_c3, "verdict_bootstrap": v_b3, "verdict": combined_verdict(v_c3, v_b3)}
    out["h3_model"] = {"clustered": cl3, "bootstrap": bt3}
    out["claims"] = claims
    log(f"H3: {claims['B5-H3']['verdict']}")

    # 2. Per season (descriptive)
    out["h2_by_season"] = {}
    for s in sorted(np.unique(season)):
        m = season == s
        Zs, ns = h_design(d.subset(np.where(m)[0]), g15[m])
        cs = cluster_logit(Zs, y[m], sids[m], ns)
        out["h2_by_season"][s] = {**cs["engage_tilt"], "n_games": int(m.sum()), "n_series": int(len(np.unique(sids[m])))}

    # 3. Coach terms
    names = n2
    point = {n: cl2[n]["est"] for n in names}
    coach: dict[str, Any] = {}
    for dfc in DEFICITS:
        row = {}
        for label, shift in [("engage -1 SD", -sd_eng), ("engage average", 0.0), ("engage +1 SD", sd_eng)]:
            vals = np.array([win_prob_behind(dict(zip(names, draws2[b])), dfc, shift) for b in range(n_boot)])
            row[label] = {"p": win_prob_behind(point, dfc, shift),
                          "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5))}
        diff = np.array([win_prob_behind(dict(zip(names, draws2[b])), dfc, sd_eng)
                         - win_prob_behind(dict(zip(names, draws2[b])), dfc, 0.0) for b in range(n_boot)])
        row["difference +1 SD vs average"] = {
            "p": row["engage +1 SD"]["p"] - row["engage average"]["p"],
            "lo": float(np.percentile(diff, 2.5)), "hi": float(np.percentile(diff, 97.5))}
        coach[str(dfc)] = row
    out["coach_terms"] = coach
    log("coach terms done")

    # 4. H7: team strength and recovery
    h7: dict[str, Any] = {}
    Zr, nr = h_design(d, g15, rating_x_deficit=True)
    clr = cluster_logit(Zr, y, sids, nr)
    h7["rating_x_deficit"] = clr["rating_x_deficit"]
    h7["engage_tilt_with_rating_x_deficit"] = clr["engage_tilt"]
    Zn, nn = h_design(d, g15, with_rating=False)
    h7["engage_tilt_without_rating"] = cluster_logit(Zn, y, sids, nn)["engage_tilt"]
    h7["engage_tilt_main"] = cl2["engage_tilt"]
    out["h7"] = h7
    log("H7 done")

    # 5. Matched-p resilience under pi_ref (behind team's deficits, all development games)
    deficits = team_deficit[team_deficit > 0]
    hi_v = np.array([matched_p_resilience(dict(zip(names, draws2[b])), deficits, sd_eng) for b in range(min(n_boot, 400))])
    lo_v = np.array([matched_p_resilience(dict(zip(names, draws2[b])), deficits, -sd_eng) for b in range(min(n_boot, 400))])
    out["matched_p_resilience"] = {
        "reference": "deficits of the behind team in all development games (pi_ref), even rating",
        "n_deficits": int(len(deficits)),
        "engage +1 SD": matched_p_resilience(point, deficits, sd_eng),
        "engage -1 SD": matched_p_resilience(point, deficits, -sd_eng),
        "difference": matched_p_resilience(point, deficits, sd_eng) - matched_p_resilience(point, deficits, -sd_eng),
        "difference_lo": float(np.percentile(hi_v - lo_v, 2.5)),
        "difference_hi": float(np.percentile(hi_v - lo_v, 97.5)),
        "n_bootstrap_used": int(len(hi_v)),
    }
    log("matched-p resilience done")

    # 6. Family comparison (descriptive)
    tuned = {"F2": tune_win_penalties(d, g15, y, blocks, F2WinModel),
             "F4": tune_win_penalties(d, g15, y, blocks, F4WinModel)}
    out["family_tuning"] = tuned
    fam = {
        "F0": F0WinModel,
        "F1 (no tilts)": lambda: F1WinModel(include_tilts=False),
        "F1 (tilts)": lambda: F1WinModel(include_tilts=True),
        "F2 (no slope)": lambda: F2WinModel(penalty=tuned["F2"]["penalty"], include_slope=False),
        "F2 (slope index)": lambda: F2WinModel(penalty=tuned["F2"]["penalty"], slope_penalty=tuned["F2"]["slope_penalty"], include_slope=True),
        "F4": lambda: F4WinModel(penalty=tuned["F4"]["penalty"], slope_penalty=tuned["F4"]["slope_penalty"], include_slope=True),
    }
    preds = {k: rolling_win_predictions(d, g15, y, blocks, f) for k, f in fam.items()}
    out["family_metrics_confirmation"] = {k: win_metrics(y[conf], p[conf]) for k, p in preds.items()}
    out["family_gains_vs_F0_confirmation"] = {
        k: ll_gain(y[conf], preds["F0"][conf], p[conf], sids[conf], n_boot) for k, p in preds.items() if k != "F0"}
    out["family_gain_tilts_vs_no_tilts"] = ll_gain(y[conf], preds["F1 (no tilts)"][conf], preds["F1 (tilts)"][conf], sids[conf], n_boot)
    log("family comparison done")
    return out


def save_summary(summary: dict[str, Any], root: Path | str = ".") -> Path:
    path = Path(root) / "derived" / "research" / "B5" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    return path
