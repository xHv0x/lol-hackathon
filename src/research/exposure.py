"""B4: does the draft predict the early game? (exposure go/no-go)

Implements ``research/B4_exposure/PLAN.md`` (``DECISIONS.md`` D-018, D-022).
Written by Claude (D-019); run by the owner in PyCharm.

Hard rules enforced here:

- Draft-universe development games only (blocks 1-9). No vault row can enter.
- Each scored block b is predicted from a model fitted on blocks < b only.
- Penalties are chosen on tuning blocks 3-5 only, then frozen.
- B4-H1 is fitted on confirmation blocks 6-9 only.
- Draft features come from ``draft_models.build_draft_design`` (picks only).
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.research.draft_models import (
    DEFAULT_PENALTY_GRID,
    ELO_SCALE,
    EXPECTED_LABELS_SHA256,
    DraftDesign,
    F0LocationModel,
    F0SpreadModel,
    F1LocationModel,
    F1SpreadModel,
    F2LocationModel,
    F4LocationModel,
    _solve_linear_ridge,
    build_draft_design,
    load_champion_labels,
)
from src.research.metrics import paired_series_bootstrap, per_game_crps_normal
from src.research.splits import GAME_KEY_COLS

TUNING_BLOCKS: tuple[int, ...] = (3, 4, 5)
CONFIRMATION_BLOCKS: tuple[int, ...] = (6, 7, 8, 9)
SCORED_BLOCKS: tuple[int, ...] = TUNING_BLOCKS + CONFIRMATION_BLOCKS
N_BOOT: int = 2000
BOOT_SEED: int = 42
SHUFFLE_SEED: int = 20261233
N_SHUFFLES: int = 10
Z80: float = 1.2815515655446004  # 80% central interval half-width in SDs
CHECKPOINTS: tuple[int, ...] = (10, 15, 20)
LABEL_TERMS: tuple[str, ...] = ("scaling", "engage", "hard_cc", "engage_x_hard_cc")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass
class B4Data:
    games: pd.DataFrame  # aligned with design rows; includes block, season, league_group
    design: DraftDesign
    gold: dict[int, np.ndarray]  # minute -> blue-minus-red gold difference
    labels_sha256: str


def load_b4_data(root: Path | str = ".") -> B4Data:
    """Load Draft-universe development games (blocks 1-9), their draft design and G10/G15/G20."""
    root = Path(root)
    derived = root / "derived"
    ratings = pd.read_parquet(derived / "research" / "A5" / "ratings_asof.parquet")
    dev = ratings[
        (ratings["eval_split"].astype(str) != "vault") & ratings["draft_eligible"].astype(bool)
    ].copy()
    assert not (dev["eval_split"].astype(str) == "vault").any(), "vault leaked"
    assert dev["block"].astype(int).between(1, 9).all()
    cols = [*GAME_KEY_COLS, "league_group", "series_start_date", "eval_split", "block", "season",
            "blue_team_id", "red_team_id", "draft_eligible", "lineup_elo_diff"]
    dev = (
        dev[cols]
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
    design = build_draft_design(dev, draft_actions, labels=labels)

    sg = pd.read_parquet(derived / "state_grid.parquet", columns=[*GAME_KEY_COLS, "minute", "side", "gold"])
    sg = sg[sg["minute"].isin(CHECKPOINTS)].copy()
    for c in GAME_KEY_COLS:
        sg[c] = sg[c].astype(str)
    sg["side"] = sg["side"].astype(str).str.strip().str.lower()
    keys = dev[list(GAME_KEY_COLS)]
    gold: dict[int, np.ndarray] = {}
    for m in CHECKPOINTS:
        piv = (
            sg[sg["minute"] == m]
            .pivot_table(index=list(GAME_KEY_COLS), columns="side", values="gold", aggfunc="first")
            .reset_index()
        )
        gm = keys.merge(piv, on=list(GAME_KEY_COLS), how="left", validate="one_to_one")
        if gm[["blue", "red"]].isna().any().any():
            raise ValueError(f"Missing minute-{m} gold in development games")
        gold[m] = (gm["blue"] - gm["red"]).to_numpy(float)
    return B4Data(games=dev, design=design, gold=gold, labels_sha256=sha)


# ---------------------------------------------------------------------------
# Rolling-origin predictions
# ---------------------------------------------------------------------------

ModelFactory = Callable[[], Any]


def rolling_predictions(
    design: DraftDesign,
    y: np.ndarray,
    blocks: np.ndarray,
    factory: ModelFactory,
    *,
    scored_blocks: Sequence[int] = SCORED_BLOCKS,
    train_transform: Callable[[DraftDesign, int], DraftDesign] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict each scored block from a model fitted on all earlier blocks.

    Returns ``(mu, sigma)`` arrays over all games; NaN for unscored games.
    ``train_transform(design_train, block)`` can alter the training design
    (used by the shuffled-champion control).
    """
    y = np.asarray(y, float)
    blocks = np.asarray(blocks, int)
    mu = np.full(len(y), np.nan)
    sd = np.full(len(y), np.nan)
    for b in scored_blocks:
        tr = np.where(blocks < b)[0]
        te = np.where(blocks == b)[0]
        if len(te) == 0:
            continue
        d_tr = design.subset(tr)
        if train_transform is not None:
            d_tr = train_transform(d_tr, b)
        model = factory().fit(d_tr, y[tr])
        m, s = model.predict(design.subset(te))
        mu[te], sd[te] = m, s
    return mu, sd


def constant_predictions(y: np.ndarray, blocks: np.ndarray, scored_blocks: Sequence[int] = SCORED_BLOCKS):
    """Benchmark: training mean and SD, no context."""
    y = np.asarray(y, float)
    blocks = np.asarray(blocks, int)
    mu = np.full(len(y), np.nan)
    sd = np.full(len(y), np.nan)
    for b in scored_blocks:
        tr, te = blocks < b, blocks == b
        mu[te] = y[tr].mean()
        sd[te] = y[tr].std(ddof=1)
    return mu, sd


def tune_penalty(
    design: DraftDesign,
    y: np.ndarray,
    blocks: np.ndarray,
    model_cls: type,
    *,
    grid: Sequence[float] = DEFAULT_PENALTY_GRID,
) -> tuple[float, dict[str, float]]:
    """Choose the ridge penalty with the lowest pooled CRPS on tuning blocks 3-5."""
    y = np.asarray(y, float)
    tune_mask = np.isin(np.asarray(blocks, int), TUNING_BLOCKS)
    scores: dict[str, float] = {}
    for lam in grid:
        mu, sd = rolling_predictions(design, y, blocks, lambda lam=lam: model_cls(penalty=lam),
                                     scored_blocks=TUNING_BLOCKS)
        scores[str(lam)] = float(np.mean(per_game_crps_normal(y[tune_mask], mu[tune_mask], sd[tune_mask])))
    best = min(grid, key=lambda lam: scores[str(lam)])
    return float(best), scores


def shuffle_draft_rows(design: DraftDesign, rng: np.random.Generator) -> DraftDesign:
    """Permute whole drafts across games (picks and labels move together; rating stays)."""
    perm = rng.permutation(design.n_games)

    def p(a):
        return None if a is None else a[perm].copy()

    return dataclasses.replace(
        design,
        blue_picks=design.blue_picks[perm].copy(),
        red_picks=design.red_picks[perm].copy(),
        X_champ_diff=design.X_champ_diff[perm].copy(),
        X_champ_sum=design.X_champ_sum[perm].copy(),
        team_labels_blue=p(design.team_labels_blue),
        team_labels_red=p(design.team_labels_red),
        X_label_diff=p(design.X_label_diff),
        X_label_sum=p(design.X_label_sum),
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def calibration_slope(y: np.ndarray, mu: np.ndarray) -> float:
    """Slope of the regression of observed y on predicted mean (ideal 1)."""
    x = np.asarray(mu, float)
    y = np.asarray(y, float)
    xc = x - x.mean()
    denom = float(np.sum(xc ** 2))
    if denom <= 0:
        return float("nan")
    return float(np.sum(xc * (y - y.mean())) / denom)


def point_metrics(y: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> dict[str, float]:
    y, mu, sd = (np.asarray(a, float) for a in (y, mu, sd))
    resid = y - mu
    return {
        "n": int(len(y)),
        "crps": float(np.mean(per_game_crps_normal(y, mu, sd))),
        "mae": float(np.mean(np.abs(resid))),
        "coverage80": float(np.mean(np.abs(resid) <= Z80 * sd)),
        "r2": float(1.0 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2)),
        "calibration_slope": calibration_slope(y, mu),
    }


def crps_gain(y, mu_base, sd_base, mu_cand, sd_cand, series_ids, *, seed: int = BOOT_SEED) -> dict[str, float]:
    """CRPS(base) - CRPS(candidate) with a paired series bootstrap; positive = candidate better."""
    c_base = per_game_crps_normal(y, mu_base, sd_base)
    c_cand = per_game_crps_normal(y, mu_cand, sd_cand)
    res = paired_series_bootstrap(series_ids, c_base, c_cand, n_resamples=N_BOOT, seed=seed)
    return {"gain": res["point_estimate"], "lo": res["ci_low"], "hi": res["ci_high"],
            "n_games": int(len(c_base)), "n_series": int(len(np.unique(series_ids)))}


def verdict_gain(gain: dict[str, float], cand_cal_slope: float, *, require_calibration: bool = True) -> str:
    """PROTOCOL §7 rule for 'candidate better than base'."""
    if gain["lo"] > 0 and (not require_calibration or 0.8 <= cand_cal_slope <= 1.2):
        return "supported"
    if gain["hi"] < 0 or gain["gain"] <= 0:
        return "not supported"
    return "inconclusive"


def verdict_negative_coef(est: float, lo: float, hi: float) -> str:
    """B4-H1 rule: interval entirely below 0 -> supported."""
    if hi < 0:
        return "supported"
    if lo > 0 or est >= 0:
        return "not supported"
    return "inconclusive"


# ---------------------------------------------------------------------------
# H1 coefficient
# ---------------------------------------------------------------------------


def h1_coefficients(design: DraftDesign, y: np.ndarray, *, all_labels: bool = False) -> np.ndarray:
    """OLS of G15 on intercept, rating, and scaling difference (or all four label scores)."""
    if design.X_label_diff is None:
        raise ValueError("design has no labels")
    X_lab = design.X_label_diff if all_labels else design.X_label_diff[:, :1]
    Z = np.column_stack([np.ones(design.n_games), design.elo_diff / ELO_SCALE, X_lab])
    theta, _ = _solve_linear_ridge(Z, np.asarray(y, float), np.zeros(Z.shape[1]))
    return theta[2:]


def bootstrap_coefficients(design: DraftDesign, y: np.ndarray, series_ids: np.ndarray, *,
                           all_labels: bool = False, n_boot: int | None = None, seed: int = BOOT_SEED) -> dict[str, Any]:
    n_boot = N_BOOT if n_boot is None else n_boot
    y = np.asarray(y, float)
    sids = np.asarray(series_ids).astype(str)
    est = h1_coefficients(design, y, all_labels=all_labels)
    uniq, inv = np.unique(sids, return_inverse=True)
    rows_of = [np.where(inv == i)[0] for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, len(est)))
    for b in range(n_boot):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(uniq), size=len(uniq))])
        draws[b] = h1_coefficients(design.subset(idx), y[idx], all_labels=all_labels)
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    terms = LABEL_TERMS if all_labels else LABEL_TERMS[:1]
    return {t: {"est": float(est[i]), "lo": float(lo[i]), "hi": float(hi[i])} for i, t in enumerate(terms)}


# ---------------------------------------------------------------------------
# Full analysis
# ---------------------------------------------------------------------------


def _slices(g: pd.DataFrame, mask: np.ndarray) -> dict[str, np.ndarray]:
    out = {"all": mask}
    for s in sorted(g["season"].astype(str).unique()):
        out[f"season {s}"] = mask & (g["season"].astype(str).to_numpy() == s)
    for lg in sorted(g["league_group"].astype(str).unique()):
        out[f"league {lg}"] = mask & (g["league_group"].astype(str).to_numpy() == lg)
    for b in CONFIRMATION_BLOCKS:
        out[f"block {b}"] = mask & (g["block"].astype(int).to_numpy() == b)
    return out


def run_b4(root: Path | str = ".", *, quick: bool = False, progress: bool = True) -> dict[str, Any]:
    """Run the whole B4 plan and return an aggregates-only summary.

    ``quick=True`` shrinks bootstrap and shuffle counts, for a smoke test only.
    """
    global N_BOOT
    root = Path(root)
    data = load_b4_data(root)
    g, d = data.games, data.design
    blocks = g["block"].astype(int).to_numpy()
    sids = g["series_id"].astype(str).to_numpy()
    conf = np.isin(blocks, CONFIRMATION_BLOCKS)
    tune = np.isin(blocks, TUNING_BLOCKS)
    n_shuffles = 2 if quick else N_SHUFFLES
    saved_boot = N_BOOT
    if quick:
        N_BOOT = 100

    def log(msg: str) -> None:
        if progress:
            print(msg, flush=True)

    try:
        out: dict[str, Any] = {
            "experiment": "B4", "plan": "research/B4_exposure/PLAN.md", "quick": quick,
            "universe": "Draft", "vault_read": False,
            "n_dev_games": int(len(g)), "n_dev_series": int(len(np.unique(sids))),
            "n_tuning_games": int(tune.sum()), "n_confirmation_games": int(conf.sum()),
            "n_confirmation_series": int(len(np.unique(sids[conf]))),
            "confirmation_by_season": {k: int(v) for k, v in g[conf]["season"].value_counts().sort_index().items()},
            "confirmation_by_league": {k: int(v) for k, v in g[conf]["league_group"].value_counts().sort_index().items()},
            "labels_sha256": data.labels_sha256,
            "seeds": {"bootstrap": BOOT_SEED, "shuffle": SHUFFLE_SEED}, "n_bootstrap": N_BOOT,
        }

        y15 = data.gold[15]
        # 1. Tuning (G15)
        lam = {}
        out["tuning"] = {}
        for name, cls in [("F2", F2LocationModel), ("F4", F4LocationModel)]:
            lam[name], scores = tune_penalty(d, y15, blocks, cls)
            out["tuning"][name] = {"chosen_penalty": lam[name], "tuning_crps_by_penalty": scores}
            log(f"tuned {name}: penalty {lam[name]}")

        factories = {
            "F0": F0LocationModel,
            "F1": F1LocationModel,
            "F2": lambda: F2LocationModel(penalty=lam["F2"]),
            "F4": lambda: F4LocationModel(penalty=lam["F4"]),
        }

        # 2. Predictions per checkpoint
        preds: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        for m in CHECKPOINTS:
            y = data.gold[m]
            preds[m] = {name: rolling_predictions(d, y, blocks, f) for name, f in factories.items()}
            preds[m]["const"] = constant_predictions(y, blocks)
            if m == 15:
                preds[m]["F0-S"] = rolling_predictions(d, y, blocks, F0SpreadModel)
                preds[m]["F1-S"] = rolling_predictions(d, y, blocks, F1SpreadModel)
        log("rolling predictions done")

        # 3. Metrics table (G15, confirmation and tuning)
        def metrics_for(m: int, mask: np.ndarray) -> dict[str, Any]:
            y = data.gold[m]
            return {name: point_metrics(y[mask], mu[mask], sd[mask]) for name, (mu, sd) in preds[m].items()}

        out["metrics_g15"] = {"confirmation": metrics_for(15, conf), "tuning": metrics_for(15, tune)}

        # 4. Claims B4-1..3 (G15, confirmation)
        y = y15
        P = preds[15]
        cal = out["metrics_g15"]["confirmation"]
        claims: dict[str, Any] = {}
        for cid, cand, base in [("B4-1", "F1", "F0"), ("B4-2", "F4", "F0"), ("B4-3", "F1", "F2")]:
            gain = crps_gain(y[conf], P[base][0][conf], P[base][1][conf], P[cand][0][conf], P[cand][1][conf], sids[conf])
            v = verdict_gain(gain, cal[cand]["calibration_slope"])
            if cid == "B4-3" and v == "not supported":
                v = "not supported (F2 at least as good: descriptive only, D-018)"
            claims[cid] = {"candidate": cand, "baseline": base, **gain,
                           "candidate_calibration_slope": cal[cand]["calibration_slope"], "verdict": v}
        # Descriptive comparisons
        desc: dict[str, Any] = {}
        for nm, cand, base in [("F2 vs F0", "F2", "F0"), ("F4 vs F1", "F4", "F1"), ("F0 vs const", "F0", "const"),
                               ("F1-S vs F0-S (spread)", "F1-S", "F0-S")]:
            desc[nm] = crps_gain(y[conf], P[base][0][conf], P[base][1][conf], P[cand][0][conf], P[cand][1][conf], sids[conf])
        log("claims B4-1..3 done")

        # 5. B4-H1 (confirmation only)
        dc = d.subset(np.where(conf)[0])
        h1 = bootstrap_coefficients(dc, y[conf], sids[conf])["scaling"]
        h1["verdict"] = verdict_negative_coef(h1["est"], h1["lo"], h1["hi"])
        h1["n_games"], h1["n_series"] = int(conf.sum()), int(len(np.unique(sids[conf])))
        claims["B4-H1"] = h1
        sd_scaling = float(np.std(dc.X_label_diff[:, 0], ddof=1))
        out["h1_detail"] = {
            "sd_scaling_difference_confirmation": sd_scaling,
            "gold_per_sd": {k: h1[k] * sd_scaling for k in ("est", "lo", "hi")},
            "all_four_labels": bootstrap_coefficients(dc, y[conf], sids[conf], all_labels=True),
            "by_season": {},
        }
        for s in sorted(g[conf]["season"].astype(str).unique()):
            ms = conf & (g["season"].astype(str).to_numpy() == s)
            ds = d.subset(np.where(ms)[0])
            out["h1_detail"]["by_season"][s] = {
                **bootstrap_coefficients(ds, y[ms], sids[ms])["scaling"],
                "n_games": int(ms.sum()), "n_series": int(len(np.unique(sids[ms]))),
            }
        out["claims"] = claims
        out["descriptive_g15"] = desc
        log(f"B4-H1 done: {h1['verdict']}")

        # 6. Slices (season, league, block) for B4-1, B4-2 and F2 vs F0
        sl: dict[str, Any] = {}
        for sname, smask in _slices(g, conf).items():
            if smask.sum() == 0:
                continue
            row = {"n_games": int(smask.sum()), "n_series": int(len(np.unique(sids[smask])))}
            for nm, cand, base in [("F1 vs F0", "F1", "F0"), ("F4 vs F0", "F4", "F0"), ("F2 vs F0", "F2", "F0")]:
                row[nm] = crps_gain(y[smask], P[base][0][smask], P[base][1][smask], P[cand][0][smask], P[cand][1][smask], sids[smask])
            sl[sname] = row
        out["slices_g15"] = sl
        log("slices done")

        # 7. Shuffled-champion control (F2, F4 at frozen penalties)
        rng = np.random.default_rng(SHUFFLE_SEED)
        ctrl: dict[str, list[float]] = {"F2": [], "F4": []}
        for i in range(n_shuffles):
            for name in ("F2", "F4"):
                mu, sd = rolling_predictions(d, y, blocks, factories[name],
                                             train_transform=lambda dt, b: shuffle_draft_rows(dt, rng))
                gain = float(np.mean(per_game_crps_normal(y[conf], P["F0"][0][conf], P["F0"][1][conf])
                                     - per_game_crps_normal(y[conf], mu[conf], sd[conf])))
                ctrl[name].append(gain)
        out["shuffled_control"] = {
            name: {"gain_vs_F0_mean": float(np.mean(v)), "gain_vs_F0_max": float(np.max(v)), "n_shuffles": len(v),
                   "real_gain_vs_F0": (claims["B4-2"]["gain"] if name == "F4" else desc["F2 vs F0"]["gain"])}
            for name, v in ctrl.items()
        }
        log("shuffled control done")

        # 8. Secondary checkpoints (descriptive)
        sec: dict[str, Any] = {}
        for m in (10, 20):
            ym, Pm = data.gold[m], preds[m]
            sec[f"G{m}"] = {
                nm: crps_gain(ym[conf], Pm[base][0][conf], Pm[base][1][conf], Pm[cand][0][conf], Pm[cand][1][conf], sids[conf])
                for nm, cand, base in [("F1 vs F0", "F1", "F0"), ("F4 vs F0", "F4", "F0"), ("F2 vs F0", "F2", "F0")]
            }
            sec[f"G{m}"]["metrics"] = {name: point_metrics(ym[conf], mu[conf], sd[conf])
                                       for name, (mu, sd) in Pm.items() if name in ("F0", "F1", "F2", "F4")}
        out["secondary_checkpoints"] = sec
        out["note_secondary"] = "G10/G20 reuse the penalties tuned on G15."
        log("secondary checkpoints done")
        return out
    finally:
        N_BOOT = saved_boot


def save_summary(summary: dict[str, Any], root: Path | str = ".") -> Path:
    path = Path(root) / "derived" / "research" / "B4" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    return path
