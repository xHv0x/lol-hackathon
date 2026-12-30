"""C0 power check runner (Step 1 base params, Step 0 pilot, Phase 1, Phase 2).

Strictly follows ``research/C0_power_check/PLAN.md`` and
``docs/research/BRIEF_C0_POWER_CHECK.md``:

- Vault games are NEVER read.
- Real outcomes (win, G15) are read ONLY for blocks 1–5 and ONLY once to
  estimate and freeze the base simulation parameters.
- Blocks 6–9 contribute drafts, ratings, series, and block labels only.
- Per-replication outputs are appended incrementally to ``derived/research/C0/``
  so any interrupted run resumes cleanly without repeating finished work.

Usage
-----
    python research/C0_power_check/run.py --pilot
    python research/C0_power_check/run.py --phase 1
    python research/C0_power_check/run.py --phase 2
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.research.draft_models import (
    DEFAULT_F3_MIN_PICKS,
    DEFAULT_F3_PENALTY_GRID,
    DEFAULT_F3_RANKS,
    DEFAULT_PENALTY_GRID,
    DEFAULT_SLOPE_PENALTY_GRID,
    EXPECTED_LABELS_SHA256,
    LABELS_FREEZE_DATE,
    DraftDesign,
    build_draft_design,
    load_champion_labels,
    tune_and_fit_location,
    tune_and_fit_spread,
    tune_and_fit_win,
)
from src.research.metrics import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    paired_series_bootstrap,
    per_game_crps_normal,
    per_game_log_loss,
)
from src.research.power_sim import (
    ALL_SCENARIOS,
    BASE_SEED,
    SCENARIOS_BY_NAME,
    BaseParameters,
    ScenarioSpec,
    SimulatedDataset,
    compute_t3_candidate_pairs,
    estimate_base_parameters,
    evaluate_comparison_verdict,
    evaluate_family_verdict,
    make_rep_int_seed,
    simulate_replication,
    spearman_champion_recovery,
    t3_top_k_pair_hits,
    wilson_binomial_ci,
)
from src.research.splits import GAME_KEY_COLS

DERIVED_DIR = ROOT / "derived"
OUTPUT_DIR = DERIVED_DIR / "research" / "C0"
CACHE_DIR = OUTPUT_DIR / "cache"
BASE_PARAMS_PATH = OUTPUT_DIR / "base_parameters.json"
PILOT_PATH = OUTPUT_DIR / "pilot_timing.json"
REP_JSONL_P1 = OUTPUT_DIR / "rep_results_phase1.jsonl"
COMP_JSONL_P1 = OUTPUT_DIR / "comparisons_phase1.jsonl"
REP_JSONL_P2 = OUTPUT_DIR / "rep_results_phase2.jsonl"
COMP_JSONL_P2 = OUTPUT_DIR / "comparisons_phase2.jsonl"
T2_CORR_JSONL = OUTPUT_DIR / "t2_label_correlations.jsonl"

BOOTSTRAP_RESAMPLES = DEFAULT_BOOTSTRAP_RESAMPLES


# ---------------------------------------------------------------------------
# Strict data loaders (zero vault, zero blocks 6–9 real outcomes)
# ---------------------------------------------------------------------------


def load_dev_draft_structure(
    *, with_labels: bool
) -> tuple[pd.DataFrame, DraftDesign, str | None]:
    """Load Draft-universe dev games (blocks 1–9) without any outcome columns."""
    ratings = pd.read_parquet(DERIVED_DIR / "research" / "A5" / "ratings_asof.parquet")
    dev = ratings[
        (ratings["eval_split"].astype(str) != "vault")
        & (ratings["draft_eligible"].astype(bool))
    ].copy()
    if (dev["eval_split"].astype(str) == "vault").any():
        raise AssertionError("Vault row leaked into dev structure")
    if not dev["block"].isin(range(1, 10)).all():
        raise AssertionError("Unexpected block numbers in dev structure")

    # Keep strictly pregame metadata + given context covariate (no outcomes exist here)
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
    games_meta = (
        dev[meta_cols]
        .sort_values(
            by=["block", "series_start_date", "series_id", "session", "game_id"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    draft_actions = pd.read_parquet(DERIVED_DIR / "draft_actions.parquet")
    labels_df = None
    labels_sha: str | None = None
    if with_labels:
        labels_df, labels_sha = load_champion_labels(
            DERIVED_DIR / "research" / "labels" / "champion_labels.csv",
            expected_sha256=EXPECTED_LABELS_SHA256,
            expected_n_rows=154,
        )

    design = build_draft_design(
        games_meta,
        draft_actions,
        labels=labels_df,
        elo_col="lineup_elo_diff",
    )
    return games_meta, design, labels_sha


def estimate_or_load_base_parameters(
    games_meta: pd.DataFrame, *, force_recompute: bool = False
) -> BaseParameters:
    """Estimate base parameters once on blocks 1–5 real outcomes, then freeze to disk."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if BASE_PARAMS_PATH.exists() and not force_recompute:
        with BASE_PARAMS_PATH.open("r", encoding="utf-8") as fh:
            return BaseParameters.from_dict(json.load(fh))

    b15 = games_meta[games_meta["block"].astype(int) <= 5].copy().reset_index(drop=True)
    if (b15["block"].astype(int) > 5).any():
        raise AssertionError("Blocks 6–9 must never be read for base parameters")

    # Read real win & G15 ONLY for blocks 1–5 via inner join on b15 keys
    key_df = b15[list(GAME_KEY_COLS)].astype(str)
    games_raw = pd.read_parquet(
        DERIVED_DIR / "games.parquet",
        columns=[*GAME_KEY_COLS, "blue_team_id", "winner_team_id"],
    )
    for c in GAME_KEY_COLS:
        games_raw[c] = games_raw[c].astype(str)
    g_b15 = key_df.merge(games_raw, on=list(GAME_KEY_COLS), how="inner")
    if len(g_b15) != len(b15):
        raise ValueError(f"Expected {len(b15)} blocks 1–5 games, matched {len(g_b15)}")
    y_win_b15 = (
        g_b15["winner_team_id"].astype(str) == g_b15["blue_team_id"].astype(str)
    ).to_numpy(dtype=float)

    sg = pd.read_parquet(
        DERIVED_DIR / "state_grid.parquet",
        columns=[*GAME_KEY_COLS, "minute", "side", "gold"],
    )
    sg15 = sg[sg["minute"] == 15].copy()
    for c in GAME_KEY_COLS:
        sg15[c] = sg15[c].astype(str)
    sg15 = key_df.merge(sg15, on=list(GAME_KEY_COLS), how="inner")
    sg15["side"] = sg15["side"].astype(str).str.strip().str.lower()
    piv = (
        sg15.pivot(index=list(GAME_KEY_COLS), columns="side", values="gold")
        .reset_index()
    )
    piv = key_df.merge(piv, on=list(GAME_KEY_COLS), how="inner")
    if len(piv) != len(b15) or piv["blue"].isna().any() or piv["red"].isna().any():
        raise ValueError("Missing minute-15 gold readings in blocks 1–5")
    g15_b15 = (piv["blue"].to_numpy(dtype=float) - piv["red"].to_numpy(dtype=float))

    bp = estimate_base_parameters(
        b15,
        g15_b15,
        y_win_b15,
        elo_col="lineup_elo_diff",
        n_mc_sigma_v=400,
        seed=BASE_SEED,
    )
    with BASE_PARAMS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(bp.to_dict(), fh, indent=2)
    return bp


# ---------------------------------------------------------------------------
# Helpers for caching, dataset checksums, bootstrap scoring, and JSONL resume
# ---------------------------------------------------------------------------


def _dataset_digest(sim: SimulatedDataset) -> str:
    h = hashlib.sha256()
    h.update(sim.g15.tobytes())
    h.update(sim.blue_won.tobytes())
    return h.hexdigest()[:16]


def _cache_path(scenario_name: str, rep_idx: int) -> Path:
    return CACHE_DIR / f"{scenario_name}_rep{rep_idx:03d}.npz"


def _load_completed_keys(path: Path) -> set[tuple[str, int]]:
    done: set[tuple[str, int]] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            done.add((str(rec["scenario"]), int(rec["rep"])))
    return done


def _append_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")


def _boot_gain(
    series_ids_te: np.ndarray,
    loss_base: np.ndarray,
    loss_cand: np.ndarray,
    boot_seed: int,
) -> dict[str, Any]:
    """Paired series-bootstrap of ``gain = loss_base - loss_cand`` (positive = cand better)."""
    res = paired_series_bootstrap(
        series_ids_te,
        loss_base,
        loss_cand,
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=boot_seed,
    )
    return {
        "gain": float(res["point_estimate"]),
        "ci_low": float(res["ci_low"]),
        "ci_high": float(res["ci_high"]),
        "detected": bool(res["point_estimate"] > 0.0 and res["ci_low"] > 0.0),
        "wrong_side": bool(res["point_estimate"] < 0.0 and res["ci_high"] < 0.0),
    }


def _make_splits(games_meta: pd.DataFrame, design: DraftDesign) -> dict[str, Any]:
    blocks = games_meta["block"].to_numpy(dtype=int)
    idx_in = np.where(blocks <= 3)[0]
    idx_val = np.where((blocks >= 4) & (blocks <= 5))[0]
    idx_tr = np.where(blocks <= 5)[0]
    idx_te = np.where(blocks >= 6)[0]
    d_in = design.subset(idx_in)
    d_val = design.subset(idx_val)
    d_tr = design.subset(idx_tr)
    d_te = design.subset(idx_te)
    return {
        "idx_in": idx_in,
        "idx_val": idx_val,
        "idx_tr": idx_tr,
        "idx_te": idx_te,
        "d_in": d_in,
        "d_val": d_val,
        "d_tr": d_tr,
        "d_te": d_te,
        "series_tr": games_meta["series_id"].astype(str).to_numpy()[idx_tr],
        "series_te": games_meta["series_id"].astype(str).to_numpy()[idx_te],
        "eligible_tr_20": d_tr.pick_counts() >= DEFAULT_F3_MIN_PICKS,
    }


# ---------------------------------------------------------------------------
# Per-replication runners: Phase 1 (F0, F2, F3) & Phase 2 (F1, F4 + T1)
# ---------------------------------------------------------------------------


def run_phase1_replication(
    spec: ScenarioSpec,
    rep_idx: int,
    games_meta: pd.DataFrame,
    design: DraftDesign,
    splits: dict[str, Any],
    base_params: BaseParameters,
    t3_candidates: tuple[list[tuple[int, int]], list[tuple[int, int]]],
    *,
    penalty_grid: tuple[float, ...] = DEFAULT_PENALTY_GRID,
    slope_penalty_grid: tuple[float, ...] = DEFAULT_SLOPE_PENALTY_GRID,
    f3_ranks: tuple[int, ...] = DEFAULT_F3_RANKS,
    f3_penalty_grid: tuple[float, ...] = DEFAULT_F3_PENALTY_GRID,
    save_cache: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run F0, F2, F3 for one Phase 1 replication (zero, T2, or T3)."""
    sim = simulate_replication(
        design,
        games_meta,
        base_params,
        spec,
        rep_idx,
        t3_candidates=t3_candidates,
        base_seed=BASE_SEED,
    )
    boot_seed = make_rep_int_seed(spec.scenario_id, rep_idx, base_seed=BASE_SEED, stream=1)
    f3_seed = make_rep_int_seed(spec.scenario_id, rep_idx, base_seed=BASE_SEED, stream=2)

    idx_in, idx_val, idx_tr, idx_te = (
        splits["idx_in"],
        splits["idx_val"],
        splits["idx_tr"],
        splits["idx_te"],
    )
    d_in, d_val, d_tr, d_te = (
        splits["d_in"],
        splits["d_val"],
        splits["d_tr"],
        splits["d_te"],
    )
    series_te = splits["series_te"]
    elig20 = splits["eligible_tr_20"]

    g_in, g_val, g_tr, g_te = sim.g15[idx_in], sim.g15[idx_val], sim.g15[idx_tr], sim.g15[idx_te]
    y_in, y_val, y_tr, y_te = (
        sim.blue_won[idx_in],
        sim.blue_won[idx_val],
        sim.blue_won[idx_tr],
        sim.blue_won[idx_te],
    )

    rep_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []
    cache_arrays: dict[str, Any] = {"digest": np.array([_dataset_digest(sim)])}

    kinds_to_run = ("L", "S", "R", "W") if spec.kind == "zero" else (spec.kind,)

    # ---- Kind L ----
    if "L" in kinds_to_run:
        m_f0, info_f0 = tune_and_fit_location("F0", d_in, g_in, d_val, g_val, d_tr, g_tr)
        mu0, s0 = m_f0.predict(d_te)
        loss_f0 = per_game_crps_normal(g_te, mu0, s0)

        m_f2, info_f2 = tune_and_fit_location(
            "F2", d_in, g_in, d_val, g_val, d_tr, g_tr, penalty_grid=penalty_grid
        )
        mu2, s2 = m_f2.predict(d_te)
        loss_f2 = per_game_crps_normal(g_te, mu2, s2)
        b_f2 = _boot_gain(series_te, loss_f0, loss_f2, boot_seed)

        rec_f2 = (
            spearman_champion_recovery(m_f2.champ_coefs_, sim.true_champ_effects, elig20)
            if spec.truth == "T2" and sim.true_champ_effects is not None
            else float("nan")
        )

        m_f3, info_f3 = tune_and_fit_location(
            "F3",
            d_in,
            g_in,
            d_val,
            g_val,
            d_tr,
            g_tr,
            penalty_grid=penalty_grid,
            f3_ranks=f3_ranks,
            f3_penalty_grid=f3_penalty_grid,
            f3_main_penalty=float(info_f2["best_penalty"]),
            seed=f3_seed,
        )
        mu3, s3 = m_f3.predict(d_te)
        loss_f3 = per_game_crps_normal(g_te, mu3, s3)
        b_f3 = _boot_gain(series_te, loss_f0, loss_f3, boot_seed)
        b_f3_vs_f2 = _boot_gain(series_te, loss_f2, loss_f3, boot_seed)

        t3_hits_pool = float("nan")
        t3_hits_all = float("nan")
        if spec.truth == "T3" and sim.planted_pairs is not None:
            syn_m, cnt_m = m_f3.pair_effects()
            t3_hits_pool = float(
                t3_top_k_pair_hits(
                    syn_m,
                    cnt_m,
                    sim.planted_pairs,
                    k=20,
                    candidate_syn_pairs=t3_candidates[0],
                    candidate_cnt_pairs=t3_candidates[1],
                )
            )
            t3_hits_all = float(t3_top_k_pair_hits(syn_m, cnt_m, sim.planted_pairs, k=20))

        rep_rows.extend(
            [
                {
                    "phase": 1,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "L",
                    "size": spec.size,
                    "rep": rep_idx,
                    "family": "F0",
                    "test_loss": float(np.mean(loss_f0)),
                    "val_loss": float(info_f0["val_loss"]),
                    "gain_vs_f0": 0.0,
                    "ci_low": 0.0,
                    "ci_high": 0.0,
                    "detected": False,
                    "penalty": None,
                    "extra_param": None,
                    "recovery": float("nan"),
                    "recovery_alt": float("nan"),
                },
                {
                    "phase": 1,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "L",
                    "size": spec.size,
                    "rep": rep_idx,
                    "family": "F2",
                    "test_loss": float(np.mean(loss_f2)),
                    "val_loss": float(info_f2["val_loss"]),
                    "gain_vs_f0": b_f2["gain"],
                    "ci_low": b_f2["ci_low"],
                    "ci_high": b_f2["ci_high"],
                    "detected": b_f2["detected"],
                    "penalty": float(info_f2["best_penalty"]),
                    "extra_param": None,
                    "recovery": rec_f2,
                    "recovery_alt": float("nan"),
                },
                {
                    "phase": 1,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "L",
                    "size": spec.size,
                    "rep": rep_idx,
                    "family": "F3",
                    "test_loss": float(np.mean(loss_f3)),
                    "val_loss": float(info_f3["val_loss"]),
                    "gain_vs_f0": b_f3["gain"],
                    "ci_low": b_f3["ci_low"],
                    "ci_high": b_f3["ci_high"],
                    "detected": b_f3["detected"],
                    "penalty": float(info_f3["best_penalty"]),
                    "extra_param": int(info_f3["best_rank"]),
                    "recovery": t3_hits_pool,
                    "recovery_alt": t3_hits_all,
                },
            ]
        )
        comp_rows.append(
            {
                "phase": 1,
                "scenario": spec.name,
                "truth": spec.truth,
                "kind": "L",
                "size": spec.size,
                "rep": rep_idx,
                "comparison": "F3_vs_F2",
                "gain": b_f3_vs_f2["gain"],
                "ci_low": b_f3_vs_f2["ci_low"],
                "ci_high": b_f3_vs_f2["ci_high"],
                "favors_a": b_f3_vs_f2["detected"],
                "favors_b": b_f3_vs_f2["wrong_side"],
                "meta": None,
            }
        )
        cache_arrays["L_loss_F0"] = loss_f0
        cache_arrays["L_loss_F2"] = loss_f2
        cache_arrays["L_val_F2"] = np.array([float(info_f2["val_loss"])])

    # ---- Kind S ----
    if "S" in kinds_to_run:
        m_f0s, info_f0s = tune_and_fit_spread("F0", d_in, g_in, d_val, g_val, d_tr, g_tr)
        mu0, s0 = m_f0s.predict(d_te)
        loss_f0s = per_game_crps_normal(g_te, mu0, s0)

        m_f2s, info_f2s = tune_and_fit_spread(
            "F2", d_in, g_in, d_val, g_val, d_tr, g_tr, penalty_grid=penalty_grid
        )
        mu2, s2 = m_f2s.predict(d_te)
        loss_f2s = per_game_crps_normal(g_te, mu2, s2)
        b_f2s = _boot_gain(series_te, loss_f0s, loss_f2s, boot_seed)

        rec_f2s = (
            spearman_champion_recovery(
                m_f2s.effective_champ_weights(), sim.true_champ_effects, elig20
            )
            if spec.truth == "T2" and sim.true_champ_effects is not None
            else float("nan")
        )
        rep_rows.extend(
            [
                {
                    "phase": 1,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "S",
                    "size": spec.size,
                    "rep": rep_idx,
                    "family": "F0",
                    "test_loss": float(np.mean(loss_f0s)),
                    "val_loss": float(info_f0s["val_loss"]),
                    "gain_vs_f0": 0.0,
                    "ci_low": 0.0,
                    "ci_high": 0.0,
                    "detected": False,
                    "penalty": None,
                    "extra_param": None,
                    "recovery": float("nan"),
                    "recovery_alt": float("nan"),
                },
                {
                    "phase": 1,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "S",
                    "size": spec.size,
                    "rep": rep_idx,
                    "family": "F2",
                    "test_loss": float(np.mean(loss_f2s)),
                    "val_loss": float(info_f2s["val_loss"]),
                    "gain_vs_f0": b_f2s["gain"],
                    "ci_low": b_f2s["ci_low"],
                    "ci_high": b_f2s["ci_high"],
                    "detected": b_f2s["detected"],
                    "penalty": float(info_f2s["best_penalty"]),
                    "extra_param": None,
                    "recovery": rec_f2s,
                    "recovery_alt": float("nan"),
                },
            ]
        )
        cache_arrays["S_loss_F0"] = loss_f0s
        cache_arrays["S_loss_F2"] = loss_f2s
        cache_arrays["S_val_F2"] = np.array([float(info_f2s["val_loss"])])

    # ---- Kind R and/or W ----
    if "R" in kinds_to_run or "W" in kinds_to_run:
        m_f0w, info_f0w = tune_and_fit_win(
            "F0", d_in, g_in, y_in, d_val, g_val, y_val, d_tr, g_tr, y_tr
        )
        loss_f0w = per_game_log_loss(y_te, m_f0w.predict(d_te, g_te))

        # F2 without slope (= F2-W, also needed for F2 slope identifiability & F3 warm start)
        m_f2w, info_f2w = tune_and_fit_win(
            "F2",
            d_in,
            g_in,
            y_in,
            d_val,
            g_val,
            y_val,
            d_tr,
            g_tr,
            y_tr,
            include_slope=False,
            penalty_grid=penalty_grid,
        )
        loss_f2w = per_game_log_loss(y_te, m_f2w.predict(d_te, g_te))
        b_f2w = _boot_gain(series_te, loss_f0w, loss_f2w, boot_seed)
        best_int_lam = float(info_f2w["best_penalty"])

        # F3-W (fitted on zero, T2_R [for F3 vs F2 T2 check], and T3_W)
        m_f3w, info_f3w = tune_and_fit_win(
            "F3",
            d_in,
            g_in,
            y_in,
            d_val,
            g_val,
            y_val,
            d_tr,
            g_tr,
            y_tr,
            include_slope=False,
            penalty_grid=penalty_grid,
            f3_ranks=f3_ranks,
            f3_penalty_grid=f3_penalty_grid,
            f3_main_penalty=best_int_lam,
            seed=f3_seed,
        )
        loss_f3w = per_game_log_loss(y_te, m_f3w.predict(d_te, g_te))
        b_f3w = _boot_gain(series_te, loss_f0w, loss_f3w, boot_seed)
        b_f3w_vs_f2w = _boot_gain(series_te, loss_f2w, loss_f3w, boot_seed)

        if "R" in kinds_to_run:
            # F2-R with slope index
            m_f2r, info_f2r = tune_and_fit_win(
                "F2",
                d_in,
                g_in,
                y_in,
                d_val,
                g_val,
                y_val,
                d_tr,
                g_tr,
                y_tr,
                include_slope=True,
                penalty_grid=penalty_grid,
                slope_penalty_grid=slope_penalty_grid,
                int_penalty_override=best_int_lam,
            )
            loss_f2r = per_game_log_loss(y_te, m_f2r.predict(d_te, g_te))
            b_f2r = _boot_gain(series_te, loss_f0w, loss_f2r, boot_seed)
            b_f2_slope = _boot_gain(series_te, loss_f2w, loss_f2r, boot_seed)
            b_f3w_vs_f2r = _boot_gain(series_te, loss_f2r, loss_f3w, boot_seed)

            rec_f2r = (
                spearman_champion_recovery(
                    m_f2r.champ_slope_coefs_, sim.true_champ_effects, elig20
                )
                if spec.truth == "T2" and sim.true_champ_effects is not None
                else float("nan")
            )

            rep_rows.extend(
                [
                    {
                        "phase": 1,
                        "scenario": spec.name,
                        "truth": spec.truth,
                        "kind": "R",
                        "size": spec.size,
                        "rep": rep_idx,
                        "family": "F0",
                        "test_loss": float(np.mean(loss_f0w)),
                        "val_loss": float(info_f0w["val_loss"]),
                        "gain_vs_f0": 0.0,
                        "ci_low": 0.0,
                        "ci_high": 0.0,
                        "detected": False,
                        "penalty": None,
                        "extra_param": None,
                        "recovery": float("nan"),
                        "recovery_alt": float("nan"),
                    },
                    {
                        "phase": 1,
                        "scenario": spec.name,
                        "truth": spec.truth,
                        "kind": "R",
                        "size": spec.size,
                        "rep": rep_idx,
                        "family": "F2_noslope",
                        "test_loss": float(np.mean(loss_f2w)),
                        "val_loss": float(info_f2w["val_loss"]),
                        "gain_vs_f0": b_f2w["gain"],
                        "ci_low": b_f2w["ci_low"],
                        "ci_high": b_f2w["ci_high"],
                        "detected": b_f2w["detected"],
                        "penalty": best_int_lam,
                        "extra_param": None,
                        "recovery": float("nan"),
                        "recovery_alt": float("nan"),
                    },
                    {
                        "phase": 1,
                        "scenario": spec.name,
                        "truth": spec.truth,
                        "kind": "R",
                        "size": spec.size,
                        "rep": rep_idx,
                        "family": "F2",
                        "test_loss": float(np.mean(loss_f2r)),
                        "val_loss": float(info_f2r["val_loss"]),
                        "gain_vs_f0": b_f2r["gain"],
                        "ci_low": b_f2r["ci_low"],
                        "ci_high": b_f2r["ci_high"],
                        "detected": b_f2r["detected"],
                        "penalty": best_int_lam,
                        "extra_param": float(info_f2r["best_slope_penalty"]),
                        "recovery": rec_f2r,
                        "recovery_alt": float("nan"),
                    },
                ]
            )
            comp_rows.extend(
                [
                    {
                        "phase": 1,
                        "scenario": spec.name,
                        "truth": spec.truth,
                        "kind": "R",
                        "size": spec.size,
                        "rep": rep_idx,
                        "comparison": "F2_slope_vs_F2_noslope",
                        "gain": b_f2_slope["gain"],
                        "ci_low": b_f2_slope["ci_low"],
                        "ci_high": b_f2_slope["ci_high"],
                        "favors_a": b_f2_slope["detected"],
                        "favors_b": b_f2_slope["wrong_side"],
                        "meta": None,
                    },
                    {
                        "phase": 1,
                        "scenario": spec.name,
                        "truth": spec.truth,
                        "kind": "R",
                        "size": spec.size,
                        "rep": rep_idx,
                        "comparison": "F3_vs_F2_noslope",
                        "gain": b_f3w_vs_f2w["gain"],
                        "ci_low": b_f3w_vs_f2w["ci_low"],
                        "ci_high": b_f3w_vs_f2w["ci_high"],
                        "favors_a": b_f3w_vs_f2w["detected"],
                        "favors_b": b_f3w_vs_f2w["wrong_side"],
                        "meta": None,
                    },
                    {
                        "phase": 1,
                        "scenario": spec.name,
                        "truth": spec.truth,
                        "kind": "R",
                        "size": spec.size,
                        "rep": rep_idx,
                        "comparison": "F3_vs_F2",
                        "gain": b_f3w_vs_f2r["gain"],
                        "ci_low": b_f3w_vs_f2r["ci_low"],
                        "ci_high": b_f3w_vs_f2r["ci_high"],
                        "favors_a": b_f3w_vs_f2r["detected"],
                        "favors_b": b_f3w_vs_f2r["wrong_side"],
                        "meta": None,
                    },
                ]
            )
            cache_arrays["R_loss_F0"] = loss_f0w
            cache_arrays["R_loss_F2"] = loss_f2r
            cache_arrays["R_val_F2"] = np.array([float(info_f2r["val_loss"])])
            cache_arrays["R_loss_F2_noslope"] = loss_f2w
            cache_arrays["R_val_F2_noslope"] = np.array([float(info_f2w["val_loss"])])

        if "W" in kinds_to_run:
            t3_hits_pool_w = float("nan")
            t3_hits_all_w = float("nan")
            if spec.truth == "T3" and sim.planted_pairs is not None:
                syn_m, cnt_m = m_f3w.pair_effects()
                t3_hits_pool_w = float(
                    t3_top_k_pair_hits(
                        syn_m,
                        cnt_m,
                        sim.planted_pairs,
                        k=20,
                        candidate_syn_pairs=t3_candidates[0],
                        candidate_cnt_pairs=t3_candidates[1],
                    )
                )
                t3_hits_all_w = float(t3_top_k_pair_hits(syn_m, cnt_m, sim.planted_pairs, k=20))

            rep_rows.extend(
                [
                    {
                        "phase": 1,
                        "scenario": spec.name,
                        "truth": spec.truth,
                        "kind": "W",
                        "size": spec.size,
                        "rep": rep_idx,
                        "family": "F0",
                        "test_loss": float(np.mean(loss_f0w)),
                        "val_loss": float(info_f0w["val_loss"]),
                        "gain_vs_f0": 0.0,
                        "ci_low": 0.0,
                        "ci_high": 0.0,
                        "detected": False,
                        "penalty": None,
                        "extra_param": None,
                        "recovery": float("nan"),
                        "recovery_alt": float("nan"),
                    },
                    {
                        "phase": 1,
                        "scenario": spec.name,
                        "truth": spec.truth,
                        "kind": "W",
                        "size": spec.size,
                        "rep": rep_idx,
                        "family": "F2",
                        "test_loss": float(np.mean(loss_f2w)),
                        "val_loss": float(info_f2w["val_loss"]),
                        "gain_vs_f0": b_f2w["gain"],
                        "ci_low": b_f2w["ci_low"],
                        "ci_high": b_f2w["ci_high"],
                        "detected": b_f2w["detected"],
                        "penalty": best_int_lam,
                        "extra_param": None,
                        "recovery": float("nan"),
                        "recovery_alt": float("nan"),
                    },
                    {
                        "phase": 1,
                        "scenario": spec.name,
                        "truth": spec.truth,
                        "kind": "W",
                        "size": spec.size,
                        "rep": rep_idx,
                        "family": "F3",
                        "test_loss": float(np.mean(loss_f3w)),
                        "val_loss": float(info_f3w["val_loss"]),
                        "gain_vs_f0": b_f3w["gain"],
                        "ci_low": b_f3w["ci_low"],
                        "ci_high": b_f3w["ci_high"],
                        "detected": b_f3w["detected"],
                        "penalty": float(info_f3w["best_penalty"]),
                        "extra_param": int(info_f3w["best_rank"]),
                        "recovery": t3_hits_pool_w,
                        "recovery_alt": t3_hits_all_w,
                    },
                ]
            )
            comp_rows.append(
                {
                    "phase": 1,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "W",
                    "size": spec.size,
                    "rep": rep_idx,
                    "comparison": "F3_vs_F2",
                    "gain": b_f3w_vs_f2w["gain"],
                    "ci_low": b_f3w_vs_f2w["ci_low"],
                    "ci_high": b_f3w_vs_f2w["ci_high"],
                    "favors_a": b_f3w_vs_f2w["detected"],
                    "favors_b": b_f3w_vs_f2w["wrong_side"],
                    "meta": None,
                }
            )
            cache_arrays["W_loss_F0"] = loss_f0w
            cache_arrays["W_loss_F2"] = loss_f2w
            cache_arrays["W_val_F2"] = np.array([float(info_f2w["val_loss"])])

    if save_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(_cache_path(spec.name, rep_idx), **cache_arrays)

    return rep_rows, comp_rows


def _compute_t2_label_correlations(
    spec: ScenarioSpec, rep_idx: int, sim: SimulatedDataset, design: DraftDesign
) -> dict[str, Any] | None:
    """Realized Pearson correlations between T2 planted z and each label score."""
    if spec.truth != "T2" or not design.has_labels:
        return None
    corrs: dict[str, float] = {}
    if spec.kind == "L" and sim.z_game is not None and design.X_label_diff is not None:
        names = ("scaling", "engage", "hard_cc", "engage_x_hard_cc")
        for idx, nm in enumerate(names):
            corrs[nm] = float(np.corrcoef(sim.z_game, design.X_label_diff[:, idx])[0, 1])
    elif spec.kind == "S" and sim.z_game is not None and design.X_label_sum is not None:
        names = ("scaling", "engage", "hard_cc")
        for idx, nm in enumerate(names):
            corrs[nm] = float(np.corrcoef(sim.z_game, design.X_label_sum[:, idx])[0, 1])
    elif (
        spec.kind == "R"
        and sim.z_team_blue is not None
        and sim.z_team_red is not None
        and design.team_labels_blue is not None
        and design.team_labels_red is not None
    ):
        z_t = np.concatenate([sim.z_team_blue, sim.z_team_red])
        lbl_t = np.vstack([design.team_labels_blue, design.team_labels_red])
        names = ("scaling", "engage", "hard_cc", "engage_x_hard_cc")
        for idx, nm in enumerate(names):
            corrs[nm] = float(np.corrcoef(z_t, lbl_t[:, idx])[0, 1])
    return {
        "scenario": spec.name,
        "kind": spec.kind,
        "size": spec.size,
        "rep": rep_idx,
        "correlations": corrs,
    }


def run_phase2_replication(
    spec: ScenarioSpec,
    rep_idx: int,
    games_meta: pd.DataFrame,
    design: DraftDesign,
    splits: dict[str, Any],
    base_params: BaseParameters,
    t3_candidates: tuple[list[tuple[int, int]], list[tuple[int, int]]],
    *,
    penalty_grid: tuple[float, ...] = DEFAULT_PENALTY_GRID,
    slope_penalty_grid: tuple[float, ...] = DEFAULT_SLOPE_PENALTY_GRID,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    """Run Phase 2 families (F1, F4; plus F0 & F2 for T1) and between-family comparisons."""
    sim = simulate_replication(
        design,
        games_meta,
        base_params,
        spec,
        rep_idx,
        t3_candidates=t3_candidates,
        base_seed=BASE_SEED,
    )
    boot_seed = make_rep_int_seed(spec.scenario_id, rep_idx, base_seed=BASE_SEED, stream=1)

    idx_in, idx_val, idx_tr, idx_te = (
        splits["idx_in"],
        splits["idx_val"],
        splits["idx_tr"],
        splits["idx_te"],
    )
    d_in, d_val, d_tr, d_te = (
        splits["d_in"],
        splits["d_val"],
        splits["d_tr"],
        splits["d_te"],
    )
    series_tr = splits["series_tr"]
    series_te = splits["series_te"]
    elig20 = splits["eligible_tr_20"]

    g_in, g_val, g_tr, g_te = sim.g15[idx_in], sim.g15[idx_val], sim.g15[idx_tr], sim.g15[idx_te]
    y_in, y_val, y_tr, y_te = (
        sim.blue_won[idx_in],
        sim.blue_won[idx_val],
        sim.blue_won[idx_tr],
        sim.blue_won[idx_te],
    )

    cached: dict[str, np.ndarray] | None = None
    if spec.phase == 1:
        cp = _cache_path(spec.name, rep_idx)
        if cp.exists():
            with np.load(cp) as npz:
                cached = {k: npz[k] for k in npz.files}
            expected_digest = str(cached["digest"][0])
            actual_digest = _dataset_digest(sim)
            if expected_digest != actual_digest:
                raise AssertionError(
                    f"Phase 2 dataset mismatch for {spec.name} rep {rep_idx}: "
                    f"Phase 1 {expected_digest} != Phase 2 {actual_digest}"
                )

    rep_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []
    t2_corr = _compute_t2_label_correlations(spec, rep_idx, sim, design)

    kinds_to_run = ("L", "S", "R", "W") if spec.kind == "zero" else (spec.kind,)

    # ---- Kind L ----
    if "L" in kinds_to_run:
        if cached is not None and "L_loss_F0" in cached:
            loss_f0 = cached["L_loss_F0"]
            loss_f2 = cached["L_loss_F2"]
            val_f2 = float(cached["L_val_F2"][0])
        else:
            m_f0, info_f0 = tune_and_fit_location("F0", d_in, g_in, d_val, g_val, d_tr, g_tr)
            mu0, s0 = m_f0.predict(d_te)
            loss_f0 = per_game_crps_normal(g_te, mu0, s0)

            m_f2, info_f2 = tune_and_fit_location(
                "F2", d_in, g_in, d_val, g_val, d_tr, g_tr, penalty_grid=penalty_grid
            )
            mu2, s2 = m_f2.predict(d_te)
            loss_f2 = per_game_crps_normal(g_te, mu2, s2)
            val_f2 = float(info_f2["val_loss"])
            b_f2 = _boot_gain(series_te, loss_f0, loss_f2, boot_seed)
            rep_rows.extend(
                [
                    {
                        "phase": 2,
                        "scenario": spec.name,
                        "truth": spec.truth,
                        "kind": "L",
                        "size": spec.size,
                        "rep": rep_idx,
                        "family": "F0",
                        "test_loss": float(np.mean(loss_f0)),
                        "val_loss": float(info_f0["val_loss"]),
                        "gain_vs_f0": 0.0,
                        "ci_low": 0.0,
                        "ci_high": 0.0,
                        "detected": False,
                        "penalty": None,
                        "extra_param": None,
                        "recovery": float("nan"),
                        "recovery_alt": float("nan"),
                    },
                    {
                        "phase": 2,
                        "scenario": spec.name,
                        "truth": spec.truth,
                        "kind": "L",
                        "size": spec.size,
                        "rep": rep_idx,
                        "family": "F2",
                        "test_loss": float(np.mean(loss_f2)),
                        "val_loss": val_f2,
                        "gain_vs_f0": b_f2["gain"],
                        "ci_low": b_f2["ci_low"],
                        "ci_high": b_f2["ci_high"],
                        "detected": b_f2["detected"],
                        "penalty": float(info_f2["best_penalty"]),
                        "extra_param": None,
                        "recovery": float("nan"),
                        "recovery_alt": float("nan"),
                    },
                ]
            )

        m_f1, info_f1 = tune_and_fit_location("F1", d_in, g_in, d_val, g_val, d_tr, g_tr)
        mu1, s1 = m_f1.predict(d_te)
        loss_f1 = per_game_crps_normal(g_te, mu1, s1)
        val_f1 = float(info_f1["val_loss"])
        b_f1 = _boot_gain(series_te, loss_f0, loss_f1, boot_seed)

        rec_f1 = float("nan")
        if spec.truth == "T1" and sim.raw_sd is not None and sim.true_param is not None:
            # z_L = -(avg_scaling_B - avg_scaling_R - mean) / raw_sd
            est_size = -float(m_f1.label_coefs_[0]) * float(sim.raw_sd)
            rec_f1 = est_size / float(sim.true_param)

        m_f4, info_f4 = tune_and_fit_location(
            "F4", d_in, g_in, d_val, g_val, d_tr, g_tr, penalty_grid=penalty_grid
        )
        mu4, s4 = m_f4.predict(d_te)
        loss_f4 = per_game_crps_normal(g_te, mu4, s4)
        b_f4 = _boot_gain(series_te, loss_f0, loss_f4, boot_seed)

        rec_f4 = float("nan")
        if spec.truth == "T2" and sim.true_champ_effects is not None:
            rec_f4 = spearman_champion_recovery(
                m_f4.total_champ_effects_, sim.true_champ_effects, elig20
            )
        elif spec.truth == "T1" and sim.raw_sd is not None and sim.true_param is not None:
            rec_f4 = (-float(m_f4.label_coefs_[0]) * float(sim.raw_sd)) / float(sim.true_param)

        b_f1_vs_f2 = _boot_gain(series_te, loss_f2, loss_f1, boot_seed)
        best_12_name = "F1" if val_f1 <= val_f2 else "F2"
        loss_best_12 = loss_f1 if best_12_name == "F1" else loss_f2
        b_f4_vs_best12 = _boot_gain(series_te, loss_best_12, loss_f4, boot_seed)

        rep_rows.extend(
            [
                {
                    "phase": 2,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "L",
                    "size": spec.size,
                    "rep": rep_idx,
                    "family": "F1",
                    "test_loss": float(np.mean(loss_f1)),
                    "val_loss": val_f1,
                    "gain_vs_f0": b_f1["gain"],
                    "ci_low": b_f1["ci_low"],
                    "ci_high": b_f1["ci_high"],
                    "detected": b_f1["detected"],
                    "penalty": None,
                    "extra_param": None,
                    "recovery": rec_f1,
                    "recovery_alt": float("nan"),
                },
                {
                    "phase": 2,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "L",
                    "size": spec.size,
                    "rep": rep_idx,
                    "family": "F4",
                    "test_loss": float(np.mean(loss_f4)),
                    "val_loss": float(info_f4["val_loss"]),
                    "gain_vs_f0": b_f4["gain"],
                    "ci_low": b_f4["ci_low"],
                    "ci_high": b_f4["ci_high"],
                    "detected": b_f4["detected"],
                    "penalty": float(info_f4["best_penalty"]),
                    "extra_param": None,
                    "recovery": rec_f4,
                    "recovery_alt": float("nan"),
                },
            ]
        )
        comp_rows.extend(
            [
                {
                    "phase": 2,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "L",
                    "size": spec.size,
                    "rep": rep_idx,
                    "comparison": "F1_vs_F2",
                    "gain": b_f1_vs_f2["gain"],
                    "ci_low": b_f1_vs_f2["ci_low"],
                    "ci_high": b_f1_vs_f2["ci_high"],
                    "favors_a": b_f1_vs_f2["detected"],
                    "favors_b": b_f1_vs_f2["wrong_side"],
                    "meta": None,
                },
                {
                    "phase": 2,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "L",
                    "size": spec.size,
                    "rep": rep_idx,
                    "comparison": "F4_vs_best12",
                    "gain": b_f4_vs_best12["gain"],
                    "ci_low": b_f4_vs_best12["ci_low"],
                    "ci_high": b_f4_vs_best12["ci_high"],
                    "favors_a": b_f4_vs_best12["detected"],
                    "favors_b": b_f4_vs_best12["wrong_side"],
                    "meta": best_12_name,
                },
            ]
        )

    # ---- Kind S ----
    if "S" in kinds_to_run:
        if cached is not None and "S_loss_F0" in cached:
            loss_f0s = cached["S_loss_F0"]
            loss_f2s = cached["S_loss_F2"]
        else:
            m_f0s, info_f0s = tune_and_fit_spread("F0", d_in, g_in, d_val, g_val, d_tr, g_tr)
            mu0, s0 = m_f0s.predict(d_te)
            loss_f0s = per_game_crps_normal(g_te, mu0, s0)

            m_f2s, info_f2s = tune_and_fit_spread(
                "F2", d_in, g_in, d_val, g_val, d_tr, g_tr, penalty_grid=penalty_grid
            )
            mu2, s2 = m_f2s.predict(d_te)
            loss_f2s = per_game_crps_normal(g_te, mu2, s2)
            b_f2s = _boot_gain(series_te, loss_f0s, loss_f2s, boot_seed)
            rep_rows.extend(
                [
                    {
                        "phase": 2,
                        "scenario": spec.name,
                        "truth": spec.truth,
                        "kind": "S",
                        "size": spec.size,
                        "rep": rep_idx,
                        "family": "F0",
                        "test_loss": float(np.mean(loss_f0s)),
                        "val_loss": float(info_f0s["val_loss"]),
                        "gain_vs_f0": 0.0,
                        "ci_low": 0.0,
                        "ci_high": 0.0,
                        "detected": False,
                        "penalty": None,
                        "extra_param": None,
                        "recovery": float("nan"),
                        "recovery_alt": float("nan"),
                    },
                    {
                        "phase": 2,
                        "scenario": spec.name,
                        "truth": spec.truth,
                        "kind": "S",
                        "size": spec.size,
                        "rep": rep_idx,
                        "family": "F2",
                        "test_loss": float(np.mean(loss_f2s)),
                        "val_loss": float(info_f2s["val_loss"]),
                        "gain_vs_f0": b_f2s["gain"],
                        "ci_low": b_f2s["ci_low"],
                        "ci_high": b_f2s["ci_high"],
                        "detected": b_f2s["detected"],
                        "penalty": float(info_f2s["best_penalty"]),
                        "extra_param": None,
                        "recovery": float("nan"),
                        "recovery_alt": float("nan"),
                    },
                ]
            )

        m_f1s, info_f1s = tune_and_fit_spread("F1", d_in, g_in, d_val, g_val, d_tr, g_tr)
        mu1, s1 = m_f1s.predict(d_te)
        loss_f1s = per_game_crps_normal(g_te, mu1, s1)
        b_f1s = _boot_gain(series_te, loss_f0s, loss_f1s, boot_seed)
        b_f1s_vs_f2s = _boot_gain(series_te, loss_f2s, loss_f1s, boot_seed)

        rec_f1s = float("nan")
        if spec.truth == "T1" and sim.raw_sd is not None and sim.true_param is not None:
            est_kappa = -float(m_f1s.scale_coefs_[0]) * float(sim.raw_sd)
            rec_f1s = est_kappa / float(sim.true_param)

        rep_rows.append(
            {
                "phase": 2,
                "scenario": spec.name,
                "truth": spec.truth,
                "kind": "S",
                "size": spec.size,
                "rep": rep_idx,
                "family": "F1",
                "test_loss": float(np.mean(loss_f1s)),
                "val_loss": float(info_f1s["val_loss"]),
                "gain_vs_f0": b_f1s["gain"],
                "ci_low": b_f1s["ci_low"],
                "ci_high": b_f1s["ci_high"],
                "detected": b_f1s["detected"],
                "penalty": None,
                "extra_param": None,
                "recovery": rec_f1s,
                "recovery_alt": float("nan"),
            }
        )
        comp_rows.append(
            {
                "phase": 2,
                "scenario": spec.name,
                "truth": spec.truth,
                "kind": "S",
                "size": spec.size,
                "rep": rep_idx,
                "comparison": "F1_vs_F2",
                "gain": b_f1s_vs_f2s["gain"],
                "ci_low": b_f1s_vs_f2s["ci_low"],
                "ci_high": b_f1s_vs_f2s["ci_high"],
                "favors_a": b_f1s_vs_f2s["detected"],
                "favors_b": b_f1s_vs_f2s["wrong_side"],
                "meta": None,
            }
        )

    # ---- Kind R ----
    if "R" in kinds_to_run:
        if cached is not None and "R_loss_F0" in cached:
            loss_f0w = cached["R_loss_F0"]
            loss_f2r = cached["R_loss_F2"]
            val_f2r = float(cached["R_val_F2"][0])
        else:
            m_f0w, info_f0w = tune_and_fit_win(
                "F0", d_in, g_in, y_in, d_val, g_val, y_val, d_tr, g_tr, y_tr
            )
            loss_f0w = per_game_log_loss(y_te, m_f0w.predict(d_te, g_te))
            m_f2w, info_f2w = tune_and_fit_win(
                "F2",
                d_in,
                g_in,
                y_in,
                d_val,
                g_val,
                y_val,
                d_tr,
                g_tr,
                y_tr,
                include_slope=False,
                penalty_grid=penalty_grid,
            )
            loss_f2w = per_game_log_loss(y_te, m_f2w.predict(d_te, g_te))
            best_int_lam = float(info_f2w["best_penalty"])
            m_f2r, info_f2r = tune_and_fit_win(
                "F2",
                d_in,
                g_in,
                y_in,
                d_val,
                g_val,
                y_val,
                d_tr,
                g_tr,
                y_tr,
                include_slope=True,
                penalty_grid=penalty_grid,
                slope_penalty_grid=slope_penalty_grid,
                int_penalty_override=best_int_lam,
            )
            loss_f2r = per_game_log_loss(y_te, m_f2r.predict(d_te, g_te))
            val_f2r = float(info_f2r["val_loss"])
            b_f2w = _boot_gain(series_te, loss_f0w, loss_f2w, boot_seed)
            b_f2r = _boot_gain(series_te, loss_f0w, loss_f2r, boot_seed)
            b_f2_slope = _boot_gain(series_te, loss_f2w, loss_f2r, boot_seed)
            rep_rows.extend(
                [
                    {
                        "phase": 2,
                        "scenario": spec.name,
                        "truth": spec.truth,
                        "kind": "R",
                        "size": spec.size,
                        "rep": rep_idx,
                        "family": "F0",
                        "test_loss": float(np.mean(loss_f0w)),
                        "val_loss": float(info_f0w["val_loss"]),
                        "gain_vs_f0": 0.0,
                        "ci_low": 0.0,
                        "ci_high": 0.0,
                        "detected": False,
                        "penalty": None,
                        "extra_param": None,
                        "recovery": float("nan"),
                        "recovery_alt": float("nan"),
                    },
                    {
                        "phase": 2,
                        "scenario": spec.name,
                        "truth": spec.truth,
                        "kind": "R",
                        "size": spec.size,
                        "rep": rep_idx,
                        "family": "F2_noslope",
                        "test_loss": float(np.mean(loss_f2w)),
                        "val_loss": float(info_f2w["val_loss"]),
                        "gain_vs_f0": b_f2w["gain"],
                        "ci_low": b_f2w["ci_low"],
                        "ci_high": b_f2w["ci_high"],
                        "detected": b_f2w["detected"],
                        "penalty": best_int_lam,
                        "extra_param": None,
                        "recovery": float("nan"),
                        "recovery_alt": float("nan"),
                    },
                    {
                        "phase": 2,
                        "scenario": spec.name,
                        "truth": spec.truth,
                        "kind": "R",
                        "size": spec.size,
                        "rep": rep_idx,
                        "family": "F2",
                        "test_loss": float(np.mean(loss_f2r)),
                        "val_loss": val_f2r,
                        "gain_vs_f0": b_f2r["gain"],
                        "ci_low": b_f2r["ci_low"],
                        "ci_high": b_f2r["ci_high"],
                        "detected": b_f2r["detected"],
                        "penalty": best_int_lam,
                        "extra_param": float(info_f2r["best_slope_penalty"]),
                        "recovery": float("nan"),
                        "recovery_alt": float("nan"),
                    },
                ]
            )
            comp_rows.append(
                {
                    "phase": 2,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "R",
                    "size": spec.size,
                    "rep": rep_idx,
                    "comparison": "F2_slope_vs_F2_noslope",
                    "gain": b_f2_slope["gain"],
                    "ci_low": b_f2_slope["ci_low"],
                    "ci_high": b_f2_slope["ci_high"],
                    "favors_a": b_f2_slope["detected"],
                    "favors_b": b_f2_slope["wrong_side"],
                    "meta": None,
                }
            )

        # F1 without tilts and with tilts
        m_f1_nt, info_f1_nt = tune_and_fit_win(
            "F1", d_in, g_in, y_in, d_val, g_val, y_val, d_tr, g_tr, y_tr, include_slope=False
        )
        loss_f1_nt = per_game_log_loss(y_te, m_f1_nt.predict(d_te, g_te))
        b_f1_nt = _boot_gain(series_te, loss_f0w, loss_f1_nt, boot_seed)

        m_f1_r, info_f1_r = tune_and_fit_win(
            "F1", d_in, g_in, y_in, d_val, g_val, y_val, d_tr, g_tr, y_tr, include_slope=True
        )
        loss_f1_r = per_game_log_loss(y_te, m_f1_r.predict(d_te, g_te))
        val_f1_r = float(info_f1_r["val_loss"])
        b_f1_r = _boot_gain(series_te, loss_f0w, loss_f1_r, boot_seed)
        b_f1_tilt = _boot_gain(series_te, loss_f1_nt, loss_f1_r, boot_seed)

        # F1 engage-tilt series-clustered 95% CI on blocks 1–5
        tilt_ci = m_f1_r.tilt_cluster_ci(d_tr, g_tr, y_tr, series_tr, term_index=1)
        tilt_ci_pos_excl0 = bool(tilt_ci["ci_low"] > 0.0)
        tilt_ci_excl0 = bool(tilt_ci["ci_low"] > 0.0 or tilt_ci["ci_high"] < 0.0)

        rec_f1_r = float("nan")
        if spec.truth == "T1" and sim.raw_sd is not None and sim.true_param is not None:
            est_theta = float(m_f1_r.label_tilt_coefs_[1]) * float(sim.raw_sd)
            rec_f1_r = est_theta / float(sim.true_param)

        # F4 without slope and with slope
        m_f4_nt, info_f4_nt = tune_and_fit_win(
            "F4",
            d_in,
            g_in,
            y_in,
            d_val,
            g_val,
            y_val,
            d_tr,
            g_tr,
            y_tr,
            include_slope=False,
            penalty_grid=penalty_grid,
        )
        loss_f4_nt = per_game_log_loss(y_te, m_f4_nt.predict(d_te, g_te))
        b_f4_nt = _boot_gain(series_te, loss_f0w, loss_f4_nt, boot_seed)
        f4_int_lam = float(info_f4_nt["best_penalty"])

        m_f4_r, info_f4_r = tune_and_fit_win(
            "F4",
            d_in,
            g_in,
            y_in,
            d_val,
            g_val,
            y_val,
            d_tr,
            g_tr,
            y_tr,
            include_slope=True,
            penalty_grid=penalty_grid,
            slope_penalty_grid=slope_penalty_grid,
            int_penalty_override=f4_int_lam,
        )
        loss_f4_r = per_game_log_loss(y_te, m_f4_r.predict(d_te, g_te))
        b_f4_r = _boot_gain(series_te, loss_f0w, loss_f4_r, boot_seed)
        b_f4_slope = _boot_gain(series_te, loss_f4_nt, loss_f4_r, boot_seed)

        rec_f4_r = float("nan")
        if spec.truth == "T2" and sim.true_champ_effects is not None:
            rec_f4_r = spearman_champion_recovery(
                m_f4_r.total_champ_slope_effects_, sim.true_champ_effects, elig20
            )
        elif spec.truth == "T1" and sim.raw_sd is not None and sim.true_param is not None:
            rec_f4_r = (float(m_f4_r.label_tilt_coefs_[1]) * float(sim.raw_sd)) / float(
                sim.true_param
            )

        b_f1_vs_f2_r = _boot_gain(series_te, loss_f2r, loss_f1_r, boot_seed)
        best_12_r = "F1" if val_f1_r <= val_f2r else "F2"
        loss_best_12_r = loss_f1_r if best_12_r == "F1" else loss_f2r
        b_f4_vs_best12_r = _boot_gain(series_te, loss_best_12_r, loss_f4_r, boot_seed)

        rep_rows.extend(
            [
                {
                    "phase": 2,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "R",
                    "size": spec.size,
                    "rep": rep_idx,
                    "family": "F1_noslope",
                    "test_loss": float(np.mean(loss_f1_nt)),
                    "val_loss": float(info_f1_nt["val_loss"]),
                    "gain_vs_f0": b_f1_nt["gain"],
                    "ci_low": b_f1_nt["ci_low"],
                    "ci_high": b_f1_nt["ci_high"],
                    "detected": b_f1_nt["detected"],
                    "penalty": None,
                    "extra_param": None,
                    "recovery": float("nan"),
                    "recovery_alt": float("nan"),
                },
                {
                    "phase": 2,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "R",
                    "size": spec.size,
                    "rep": rep_idx,
                    "family": "F1",
                    "test_loss": float(np.mean(loss_f1_r)),
                    "val_loss": val_f1_r,
                    "gain_vs_f0": b_f1_r["gain"],
                    "ci_low": b_f1_r["ci_low"],
                    "ci_high": b_f1_r["ci_high"],
                    "detected": b_f1_r["detected"],
                    "penalty": None,
                    "extra_param": float(tilt_ci["estimate"]),
                    "recovery": rec_f1_r,
                    "recovery_alt": 1.0 if tilt_ci_pos_excl0 else 0.0,
                },
                {
                    "phase": 2,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "R",
                    "size": spec.size,
                    "rep": rep_idx,
                    "family": "F4_noslope",
                    "test_loss": float(np.mean(loss_f4_nt)),
                    "val_loss": float(info_f4_nt["val_loss"]),
                    "gain_vs_f0": b_f4_nt["gain"],
                    "ci_low": b_f4_nt["ci_low"],
                    "ci_high": b_f4_nt["ci_high"],
                    "detected": b_f4_nt["detected"],
                    "penalty": f4_int_lam,
                    "extra_param": None,
                    "recovery": float("nan"),
                    "recovery_alt": float("nan"),
                },
                {
                    "phase": 2,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "R",
                    "size": spec.size,
                    "rep": rep_idx,
                    "family": "F4",
                    "test_loss": float(np.mean(loss_f4_r)),
                    "val_loss": float(info_f4_r["val_loss"]),
                    "gain_vs_f0": b_f4_r["gain"],
                    "ci_low": b_f4_r["ci_low"],
                    "ci_high": b_f4_r["ci_high"],
                    "detected": b_f4_r["detected"],
                    "penalty": f4_int_lam,
                    "extra_param": float(info_f4_r["best_slope_penalty"]),
                    "recovery": rec_f4_r,
                    "recovery_alt": float("nan"),
                },
            ]
        )
        comp_rows.extend(
            [
                {
                    "phase": 2,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "R",
                    "size": spec.size,
                    "rep": rep_idx,
                    "comparison": "F1_vs_F2",
                    "gain": b_f1_vs_f2_r["gain"],
                    "ci_low": b_f1_vs_f2_r["ci_low"],
                    "ci_high": b_f1_vs_f2_r["ci_high"],
                    "favors_a": b_f1_vs_f2_r["detected"],
                    "favors_b": b_f1_vs_f2_r["wrong_side"],
                    "meta": None,
                },
                {
                    "phase": 2,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "R",
                    "size": spec.size,
                    "rep": rep_idx,
                    "comparison": "F4_vs_best12",
                    "gain": b_f4_vs_best12_r["gain"],
                    "ci_low": b_f4_vs_best12_r["ci_low"],
                    "ci_high": b_f4_vs_best12_r["ci_high"],
                    "favors_a": b_f4_vs_best12_r["detected"],
                    "favors_b": b_f4_vs_best12_r["wrong_side"],
                    "meta": best_12_r,
                },
                {
                    "phase": 2,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "R",
                    "size": spec.size,
                    "rep": rep_idx,
                    "comparison": "F1_tilt_vs_F1_noslope",
                    "gain": b_f1_tilt["gain"],
                    "ci_low": b_f1_tilt["ci_low"],
                    "ci_high": b_f1_tilt["ci_high"],
                    "favors_a": b_f1_tilt["detected"],
                    "favors_b": b_f1_tilt["wrong_side"],
                    "meta": None,
                },
                {
                    "phase": 2,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "R",
                    "size": spec.size,
                    "rep": rep_idx,
                    "comparison": "F1_engage_tilt_ci",
                    "gain": float(tilt_ci["estimate"]),
                    "ci_low": float(tilt_ci["ci_low"]),
                    "ci_high": float(tilt_ci["ci_high"]),
                    "favors_a": tilt_ci_pos_excl0,
                    "favors_b": tilt_ci_excl0,
                    "meta": None,
                },
                {
                    "phase": 2,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "R",
                    "size": spec.size,
                    "rep": rep_idx,
                    "comparison": "F4_slope_vs_F4_noslope",
                    "gain": b_f4_slope["gain"],
                    "ci_low": b_f4_slope["ci_low"],
                    "ci_high": b_f4_slope["ci_high"],
                    "favors_a": b_f4_slope["detected"],
                    "favors_b": b_f4_slope["wrong_side"],
                    "meta": None,
                },
            ]
        )

    # ---- Kind W ----
    if "W" in kinds_to_run:
        if cached is not None and "W_loss_F0" in cached:
            loss_f0w = cached["W_loss_F0"]
            loss_f2w = cached["W_loss_F2"]
            val_f2w = float(cached["W_val_F2"][0])
        else:
            m_f0w, info_f0w = tune_and_fit_win(
                "F0", d_in, g_in, y_in, d_val, g_val, y_val, d_tr, g_tr, y_tr
            )
            loss_f0w = per_game_log_loss(y_te, m_f0w.predict(d_te, g_te))
            m_f2w, info_f2w = tune_and_fit_win(
                "F2",
                d_in,
                g_in,
                y_in,
                d_val,
                g_val,
                y_val,
                d_tr,
                g_tr,
                y_tr,
                include_slope=False,
                penalty_grid=penalty_grid,
            )
            loss_f2w = per_game_log_loss(y_te, m_f2w.predict(d_te, g_te))
            val_f2w = float(info_f2w["val_loss"])

        m_f1w, info_f1w = tune_and_fit_win(
            "F1", d_in, g_in, y_in, d_val, g_val, y_val, d_tr, g_tr, y_tr, include_slope=False
        )
        loss_f1w = per_game_log_loss(y_te, m_f1w.predict(d_te, g_te))
        val_f1w = float(info_f1w["val_loss"])
        b_f1w = _boot_gain(series_te, loss_f0w, loss_f1w, boot_seed)

        m_f4w, info_f4w = tune_and_fit_win(
            "F4",
            d_in,
            g_in,
            y_in,
            d_val,
            g_val,
            y_val,
            d_tr,
            g_tr,
            y_tr,
            include_slope=False,
            penalty_grid=penalty_grid,
        )
        loss_f4w = per_game_log_loss(y_te, m_f4w.predict(d_te, g_te))
        b_f4w = _boot_gain(series_te, loss_f0w, loss_f4w, boot_seed)

        b_f1w_vs_f2w = _boot_gain(series_te, loss_f2w, loss_f1w, boot_seed)
        best_12_w = "F1" if val_f1w <= val_f2w else "F2"
        loss_best_12_w = loss_f1w if best_12_w == "F1" else loss_f2w
        b_f4w_vs_best12 = _boot_gain(series_te, loss_best_12_w, loss_f4w, boot_seed)

        rep_rows.extend(
            [
                {
                    "phase": 2,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "W",
                    "size": spec.size,
                    "rep": rep_idx,
                    "family": "F1",
                    "test_loss": float(np.mean(loss_f1w)),
                    "val_loss": val_f1w,
                    "gain_vs_f0": b_f1w["gain"],
                    "ci_low": b_f1w["ci_low"],
                    "ci_high": b_f1w["ci_high"],
                    "detected": b_f1w["detected"],
                    "penalty": None,
                    "extra_param": None,
                    "recovery": float("nan"),
                    "recovery_alt": float("nan"),
                },
                {
                    "phase": 2,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "W",
                    "size": spec.size,
                    "rep": rep_idx,
                    "family": "F4",
                    "test_loss": float(np.mean(loss_f4w)),
                    "val_loss": float(info_f4w["val_loss"]),
                    "gain_vs_f0": b_f4w["gain"],
                    "ci_low": b_f4w["ci_low"],
                    "ci_high": b_f4w["ci_high"],
                    "detected": b_f4w["detected"],
                    "penalty": float(info_f4w["best_penalty"]),
                    "extra_param": None,
                    "recovery": float("nan"),
                    "recovery_alt": float("nan"),
                },
            ]
        )
        comp_rows.extend(
            [
                {
                    "phase": 2,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "W",
                    "size": spec.size,
                    "rep": rep_idx,
                    "comparison": "F1_vs_F2",
                    "gain": b_f1w_vs_f2w["gain"],
                    "ci_low": b_f1w_vs_f2w["ci_low"],
                    "ci_high": b_f1w_vs_f2w["ci_high"],
                    "favors_a": b_f1w_vs_f2w["detected"],
                    "favors_b": b_f1w_vs_f2w["wrong_side"],
                    "meta": None,
                },
                {
                    "phase": 2,
                    "scenario": spec.name,
                    "truth": spec.truth,
                    "kind": "W",
                    "size": spec.size,
                    "rep": rep_idx,
                    "comparison": "F4_vs_best12",
                    "gain": b_f4w_vs_best12["gain"],
                    "ci_low": b_f4w_vs_best12["ci_low"],
                    "ci_high": b_f4w_vs_best12["ci_high"],
                    "favors_a": b_f4w_vs_best12["detected"],
                    "favors_b": b_f4w_vs_best12["wrong_side"],
                    "meta": best_12_w,
                },
            ]
        )

    return rep_rows, comp_rows, t2_corr


# ---------------------------------------------------------------------------
# Summary & Verdict Builder
# ---------------------------------------------------------------------------


def _read_jsonl_df(paths: list[Path]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return pd.DataFrame(rows)


def build_and_save_summary(
    *,
    phase_completed: int,
    games_meta: pd.DataFrame,
    design: DraftDesign,
    base_params: BaseParameters,
    t3_candidates: tuple[list[tuple[int, int]], list[tuple[int, int]]],
    labels_sha: str | None,
    runtime_info: dict[str, Any],
) -> dict[str, Any]:
    """Consolidate per-replication JSONLs into Parquet + summary.json with §4 verdicts."""
    rep_df = _read_jsonl_df([REP_JSONL_P1, REP_JSONL_P2])
    comp_df = _read_jsonl_df([COMP_JSONL_P1, COMP_JSONL_P2])
    corr_df = _read_jsonl_df([T2_CORR_JSONL])

    if not rep_df.empty:
        rep_df = rep_df.drop_duplicates(
            subset=["scenario", "kind", "rep", "family"], keep="last"
        ).reset_index(drop=True)
        rep_df.to_parquet(OUTPUT_DIR / "rep_results.parquet", index=False)
    if not comp_df.empty:
        comp_df = comp_df.drop_duplicates(
            subset=["scenario", "kind", "rep", "comparison"], keep="last"
        ).reset_index(drop=True)
        comp_df.to_parquet(OUTPUT_DIR / "comparisons.parquet", index=False)

    # Aggregate detection / FPR / mean gain / recovery per (scenario, kind, family)
    family_summary: list[dict[str, Any]] = []
    if not rep_df.empty:
        for (sc, kd, fam), grp in rep_df.groupby(["scenario", "kind", "family"], sort=True):
            n_r = int(len(grp))
            k_det = int(grp["detected"].astype(bool).sum())
            ci = wilson_binomial_ci(k_det, n_r)
            rec_vals = grp["recovery"].dropna().to_numpy(dtype=float)
            rec_alt = grp["recovery_alt"].dropna().to_numpy(dtype=float)
            family_summary.append(
                {
                    "scenario": str(sc),
                    "truth": str(grp["truth"].iloc[0]),
                    "kind": str(kd),
                    "size": float(grp["size"].iloc[0]),
                    "family": str(fam),
                    "n_reps": n_r,
                    "n_detected": k_det,
                    "detection_rate": ci["rate"],
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                    "mean_test_loss": float(grp["test_loss"].mean()),
                    "mean_gain_vs_f0": float(grp["gain_vs_f0"].mean()),
                    "sd_gain_vs_f0": float(grp["gain_vs_f0"].std(ddof=1)) if n_r > 1 else 0.0,
                    "mean_recovery": float(np.mean(rec_vals)) if rec_vals.size > 0 else None,
                    "median_recovery": float(np.median(rec_vals)) if rec_vals.size > 0 else None,
                    "sd_recovery": float(np.std(rec_vals, ddof=1)) if rec_vals.size > 1 else None,
                    "mean_recovery_alt": float(np.mean(rec_alt)) if rec_alt.size > 0 else None,
                }
            )

    # Aggregate between-family & slope comparisons
    comp_summary: list[dict[str, Any]] = []
    if not comp_df.empty:
        for (sc, kd, cmp_name), grp in comp_df.groupby(
            ["scenario", "kind", "comparison"], sort=True
        ):
            n_r = int(len(grp))
            k_a = int(grp["favors_a"].astype(bool).sum())
            k_b = int(grp["favors_b"].astype(bool).sum())
            ci_a = wilson_binomial_ci(k_a, n_r)
            ci_b = wilson_binomial_ci(k_b, n_r)
            meta_counts = (
                grp["meta"].dropna().astype(str).value_counts().to_dict()
                if "meta" in grp.columns
                else {}
            )
            comp_summary.append(
                {
                    "scenario": str(sc),
                    "truth": str(grp["truth"].iloc[0]),
                    "kind": str(kd),
                    "size": float(grp["size"].iloc[0]),
                    "comparison": str(cmp_name),
                    "n_reps": n_r,
                    "n_favors_a": k_a,
                    "rate_favors_a": ci_a["rate"],
                    "ci_a_low": ci_a["ci_low"],
                    "ci_a_high": ci_a["ci_high"],
                    "n_favors_b": k_b,
                    "rate_favors_b": ci_b["rate"],
                    "ci_b_low": ci_b["ci_low"],
                    "ci_b_high": ci_b["ci_high"],
                    "mean_gain": float(grp["gain"].mean()),
                    "meta_counts": meta_counts,
                }
            )

    # Lookup helpers
    fam_idx = {(r["scenario"], r["kind"], r["family"]): r for r in family_summary}
    cmp_idx = {(r["scenario"], r["kind"], r["comparison"]): r for r in comp_summary}

    def _get_rate(idx_map: dict, key: tuple, field: str) -> float:
        row = idx_map.get(key)
        return float(row[field]) if row is not None else float("nan")

    # §4 Family Decision Table
    decision_table: list[dict[str, Any]] = []
    # F1: judged on T1 (L=500, S=15%, R=7.5pp)
    for kd, dec_sc in (("L", "T1_L_500"), ("S", "T1_S_15"), ("R", "T1_R_7.5")):
        det = _get_rate(fam_idx, (dec_sc, kd, "F1"), "detection_rate")
        fpr = _get_rate(fam_idx, ("zero", kd, "F1"), "detection_rate")
        decision_table.append(
            {
                "family": "F1",
                "kind": kd,
                "judged_on": dec_sc,
                "detection_rate": det,
                "zero_fpr": fpr,
                "extra_fpr": None,
                "verdict": evaluate_family_verdict(det, fpr),
            }
        )
    # F1 slope-only (R): F1_tilt vs F1_noslope and F1 engage-tilt CI
    det_f1_tilt = _get_rate(cmp_idx, ("T1_R_7.5", "R", "F1_tilt_vs_F1_noslope"), "rate_favors_a")
    fpr_f1_tilt = _get_rate(cmp_idx, ("zero", "R", "F1_tilt_vs_F1_noslope"), "rate_favors_a")
    decision_table.append(
        {
            "family": "F1_slope",
            "kind": "R",
            "judged_on": "T1_R_7.5 (F1 vs F1_noslope)",
            "detection_rate": det_f1_tilt,
            "zero_fpr": fpr_f1_tilt,
            "extra_fpr": None,
            "verdict": evaluate_family_verdict(det_f1_tilt, fpr_f1_tilt),
        }
    )

    # F2: judged on T2 (L=500, S=15%, R=7.5pp)
    for kd, dec_sc in (("L", "T2_L_500"), ("S", "T2_S_15"), ("R", "T2_R_7.5")):
        det = _get_rate(fam_idx, (dec_sc, kd, "F2"), "detection_rate")
        fpr = _get_rate(fam_idx, ("zero", kd, "F2"), "detection_rate")
        decision_table.append(
            {
                "family": "F2",
                "kind": kd,
                "judged_on": dec_sc,
                "detection_rate": det,
                "zero_fpr": fpr,
                "extra_fpr": None,
                "verdict": evaluate_family_verdict(det, fpr),
            }
        )
    # F2 slope-only (R): F2_slope vs F2_noslope
    det_f2_sl = _get_rate(cmp_idx, ("T2_R_7.5", "R", "F2_slope_vs_F2_noslope"), "rate_favors_a")
    fpr_f2_sl = _get_rate(cmp_idx, ("zero", "R", "F2_slope_vs_F2_noslope"), "rate_favors_a")
    decision_table.append(
        {
            "family": "F2_slope",
            "kind": "R",
            "judged_on": "T2_R_7.5 (F2 vs F2_noslope)",
            "detection_rate": det_f2_sl,
            "zero_fpr": fpr_f2_sl,
            "extra_fpr": None,
            "verdict": evaluate_family_verdict(det_f2_sl, fpr_f2_sl),
        }
    )

    # F3: judged on T3 as F3 vs F2 (must also not beat F2 >10% on zero and T2!)
    # Kind L: T3_L_500, zero L, max across T2_L_{250,500,1000}
    det_f3_l = _get_rate(cmp_idx, ("T3_L_500", "L", "F3_vs_F2"), "rate_favors_a")
    fpr_f3_l_zero = _get_rate(cmp_idx, ("zero", "L", "F3_vs_F2"), "rate_favors_a")
    t2_l_fprs = [
        _get_rate(cmp_idx, (sc, "L", "F3_vs_F2"), "rate_favors_a")
        for sc in ("T2_L_250", "T2_L_500", "T2_L_1000")
    ]
    fpr_f3_l_t2 = max(t2_l_fprs) if all(not math.isnan(x) for x in t2_l_fprs) else float("nan")
    decision_table.append(
        {
            "family": "F3",
            "kind": "L",
            "judged_on": "T3_L_500 (F3 vs F2)",
            "detection_rate": det_f3_l,
            "zero_fpr": fpr_f3_l_zero,
            "extra_fpr": fpr_f3_l_t2,
            "verdict": evaluate_family_verdict(det_f3_l, fpr_f3_l_zero, extra_fpr=fpr_f3_l_t2),
        }
    )
    # Kind W: T3_W_10, zero W, max across T2_R_{5,7.5,10} (F3 vs F2_noslope)
    det_f3_w = _get_rate(cmp_idx, ("T3_W_10", "W", "F3_vs_F2"), "rate_favors_a")
    fpr_f3_w_zero = _get_rate(cmp_idx, ("zero", "W", "F3_vs_F2"), "rate_favors_a")
    t2_w_fprs = [
        _get_rate(cmp_idx, (sc, "R", "F3_vs_F2_noslope"), "rate_favors_a")
        for sc in ("T2_R_5", "T2_R_7.5", "T2_R_10")
    ]
    fpr_f3_w_t2 = max(t2_w_fprs) if all(not math.isnan(x) for x in t2_w_fprs) else float("nan")
    decision_table.append(
        {
            "family": "F3",
            "kind": "W",
            "judged_on": "T3_W_10 (F3 vs F2)",
            "detection_rate": det_f3_w,
            "zero_fpr": fpr_f3_w_zero,
            "extra_fpr": fpr_f3_w_t2,
            "verdict": evaluate_family_verdict(det_f3_w, fpr_f3_w_zero, extra_fpr=fpr_f3_w_t2),
        }
    )

    # F4: judged on T1 and T2, each reported; passes if it passes on either
    for kd, t1_sc, t2_sc in (("L", "T1_L_500", "T2_L_500"), ("R", "T1_R_7.5", "T2_R_7.5")):
        det_t1 = _get_rate(fam_idx, (t1_sc, kd, "F4"), "detection_rate")
        det_t2 = _get_rate(fam_idx, (t2_sc, kd, "F4"), "detection_rate")
        fpr = _get_rate(fam_idx, ("zero", kd, "F4"), "detection_rate")
        v_t1 = evaluate_family_verdict(det_t1, fpr)
        v_t2 = evaluate_family_verdict(det_t2, fpr)
        if v_t1 == "pending" or v_t2 == "pending":
            v_comb = "pending"
        elif v_t1 == "verdict-carrying" or v_t2 == "verdict-carrying":
            v_comb = "verdict-carrying"
        else:
            v_comb = "not estimable here"
        decision_table.append(
            {
                "family": "F4",
                "kind": kd,
                "judged_on": f"{t1_sc} / {t2_sc}",
                "detection_rate": det_t1,
                "detection_rate_t2": det_t2,
                "zero_fpr": fpr,
                "extra_fpr": None,
                "verdict_t1": v_t1,
                "verdict_t2": v_t2,
                "verdict": v_comb,
            }
        )
    # F4 slope-only (R)
    det_f4_sl_t1 = _get_rate(cmp_idx, ("T1_R_7.5", "R", "F4_slope_vs_F4_noslope"), "rate_favors_a")
    det_f4_sl_t2 = _get_rate(cmp_idx, ("T2_R_7.5", "R", "F4_slope_vs_F4_noslope"), "rate_favors_a")
    fpr_f4_sl = _get_rate(cmp_idx, ("zero", "R", "F4_slope_vs_F4_noslope"), "rate_favors_a")
    v4s_1 = evaluate_family_verdict(det_f4_sl_t1, fpr_f4_sl)
    v4s_2 = evaluate_family_verdict(det_f4_sl_t2, fpr_f4_sl)
    decision_table.append(
        {
            "family": "F4_slope",
            "kind": "R",
            "judged_on": "T1_R_7.5 / T2_R_7.5 (F4 vs F4_noslope)",
            "detection_rate": det_f4_sl_t1,
            "detection_rate_t2": det_f4_sl_t2,
            "zero_fpr": fpr_f4_sl,
            "extra_fpr": None,
            "verdict_t1": v4s_1,
            "verdict_t2": v4s_2,
            "verdict": (
                "pending"
                if (v4s_1 == "pending" or v4s_2 == "pending")
                else ("verdict-carrying" if "verdict-carrying" in (v4s_1, v4s_2) else "not estimable here")
            ),
        }
    )

    # §4 Between-family discrimination table
    discrimination_table: list[dict[str, Any]] = []
    # F1 vs F2 under T1 (correct = F1 = favors_a) and T2 (correct = F2 = favors_b)
    for kd, t1_sc, t2_sc in (
        ("L", "T1_L_500", "T2_L_500"),
        ("S", "T1_S_15", "T2_S_15"),
        ("R", "T1_R_7.5", "T2_R_7.5"),
    ):
        c1 = _get_rate(cmp_idx, (t1_sc, kd, "F1_vs_F2"), "rate_favors_a")
        w1 = _get_rate(cmp_idx, (t1_sc, kd, "F1_vs_F2"), "rate_favors_b")
        discrimination_table.append(
            {
                "comparison": "F1 vs. F2",
                "kind": kd,
                "scenario": t1_sc,
                "expected_winner": "F1",
                "correct_rate": c1,
                "wrong_rate": w1,
                "verdict": evaluate_comparison_verdict(c1, w1),
            }
        )
        c2 = _get_rate(cmp_idx, (t2_sc, kd, "F1_vs_F2"), "rate_favors_b")
        w2 = _get_rate(cmp_idx, (t2_sc, kd, "F1_vs_F2"), "rate_favors_a")
        discrimination_table.append(
            {
                "comparison": "F1 vs. F2",
                "kind": kd,
                "scenario": t2_sc,
                "expected_winner": "F2",
                "correct_rate": c2,
                "wrong_rate": w2,
                "verdict": evaluate_comparison_verdict(c2, w2),
            }
        )
    # F3 vs F2 under T3 (correct = F3 = favors_a)
    for kd, t3_sc in (("L", "T3_L_500"), ("W", "T3_W_10")):
        c3 = _get_rate(cmp_idx, (t3_sc, kd, "F3_vs_F2"), "rate_favors_a")
        w3 = _get_rate(cmp_idx, (t3_sc, kd, "F3_vs_F2"), "rate_favors_b")
        discrimination_table.append(
            {
                "comparison": "F3 vs. F2",
                "kind": kd,
                "scenario": t3_sc,
                "expected_winner": "F3",
                "correct_rate": c3,
                "wrong_rate": w3,
                "verdict": evaluate_comparison_verdict(c3, w3),
            }
        )
    # F4 vs better(F1, F2) under T1, T2, and zero (descriptive / verdict summary)
    for kd, sc in (
        ("L", "T1_L_500"),
        ("L", "T2_L_500"),
        ("L", "zero"),
        ("R", "T1_R_7.5"),
        ("R", "T2_R_7.5"),
        ("R", "zero"),
    ):
        fa = _get_rate(cmp_idx, (sc, kd, "F4_vs_best12"), "rate_favors_a")
        fb = _get_rate(cmp_idx, (sc, kd, "F4_vs_best12"), "rate_favors_b")
        discrimination_table.append(
            {
                "comparison": "F4 vs. best(F1, F2)",
                "kind": kd,
                "scenario": sc,
                "expected_winner": "F4 (non-inferior / better)",
                "correct_rate": fa,
                "wrong_rate": fb,
                "verdict": "descriptive" if sc == "zero" else evaluate_comparison_verdict(fa, fb),
            }
        )

    # Realized T2-label correlations averaged over replications
    t2_label_corr_summary: dict[str, dict[str, Any]] = {}
    if not corr_df.empty:
        for kd, grp in corr_df.groupby("kind", sort=True):
            # Deduplicate per (scenario, rep)
            grp = grp.drop_duplicates(subset=["scenario", "rep"], keep="last")
            corr_dicts = grp["correlations"].tolist()
            keys = sorted({k for d in corr_dicts for k in d})
            stats_k: dict[str, Any] = {"n_reps": int(len(grp))}
            for k in keys:
                vals = np.array([d[k] for d in corr_dicts if k in d], dtype=float)
                stats_k[k] = {
                    "mean": float(np.mean(vals)),
                    "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "mean_abs": float(np.mean(np.abs(vals))),
                }
            t2_label_corr_summary[str(kd)] = stats_k

    summary: dict[str, Any] = {
        "experiment": "C0_power_check",
        "phase_completed": phase_completed,
        "run_timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "vault_read": False,
        "blocks_6_to_9_real_outcomes_read": False,
        "base_seed": BASE_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "labels": {
            "freeze_date": LABELS_FREEZE_DATE if labels_sha else None,
            "sha256": labels_sha,
        },
        "scope": {
            "universe": "Draft (draft_eligible == True)",
            "level": "game (blue perspective)",
            "n_dev_games": int(len(games_meta)),
            "n_dev_series": int(games_meta["series_id"].nunique()),
            "n_train_b15_games": int((games_meta["block"] <= 5).sum()),
            "n_inner_train_b13_games": int((games_meta["block"] <= 3).sum()),
            "n_val_b45_games": int(games_meta["block"].isin([4, 5]).sum()),
            "n_test_b69_games": int((games_meta["block"] >= 6).sum()),
            "n_test_b69_series": int(
                games_meta.loc[games_meta["block"] >= 6, "series_id"].nunique()
            ),
            "n_champions": int(design.n_champs),
            "n_champions_ge20_b15": int(
                (design.subset(games_meta["block"].to_numpy() <= 5).pick_counts() >= 20).sum()
            ),
            "n_t3_synergy_candidates": int(len(t3_candidates[0])),
            "n_t3_counter_candidates": int(len(t3_candidates[1])),
        },
        "base_parameters": base_params.to_dict(),
        "runtime": runtime_info,
        "family_summary": family_summary,
        "comparison_summary": comp_summary,
        "decision_table": decision_table,
        "discrimination_table": discrimination_table,
        "t2_label_correlations": t2_label_corr_summary,
    }
    out_path = OUTPUT_DIR / "summary.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


# ---------------------------------------------------------------------------
# CLI commands: --pilot, --phase 1, --phase 2
# ---------------------------------------------------------------------------


def run_pilot() -> None:
    """Step 1 (base parameters on blocks 1–5) + Step 0 (2-rep timing pilot)."""
    print("=== C0 Step 1 (Base Parameters) + Step 0 (2-rep Timing Pilot) ===")
    games_meta, design, labels_sha = load_dev_draft_structure(with_labels=True)
    print(f"Labels SHA-256 verified: {labels_sha}")
    base_params = estimate_or_load_base_parameters(games_meta, force_recompute=True)
    print("\nFrozen base parameters (blocks 1–5 Draft dev games ONLY):")
    print(json.dumps(base_params.to_dict(), indent=2))

    splits = _make_splits(games_meta, design)
    t3_cands = compute_t3_candidate_pairs(design)
    print(
        f"\nT3 candidate pairs (>=15 dev games): "
        f"{len(t3_cands[0])} synergy, {len(t3_cands[1])} counter"
    )

    # Time 2 replications of every family on zero (which exercises L, S, R, W all at once!)
    spec_zero = SCENARIOS_BY_NAME["zero"]
    t_p1: list[float] = []
    t_p2: list[float] = []
    for rep in range(2):
        t0 = time.perf_counter()
        run_phase1_replication(
            spec_zero,
            rep,
            games_meta,
            design,
            splits,
            base_params,
            t3_cands,
            save_cache=True,
        )
        t_p1.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        run_phase2_replication(
            spec_zero, rep, games_meta, design, splits, base_params, t3_cands
        )
        t_p2.append(time.perf_counter() - t1)

    # Also time 2 replications of single-kind scenarios (T2_L_500, T2_S_15, T2_R_7.5, T3_L_500, T3_W_10)
    per_kind_times: dict[str, dict[str, float]] = {
        "zero_all4": {"p1_s": float(np.mean(t_p1)), "p2_s": float(np.mean(t_p2))}
    }
    for name in ("T2_L_500", "T2_S_15", "T2_R_7.5", "T3_L_500", "T3_W_10", "T1_L_500", "T1_S_15", "T1_R_7.5"):
        sp = SCENARIOS_BY_NAME[name]
        tp1_list, tp2_list = [], []
        for rep in range(2):
            if sp.phase == 1:
                t0 = time.perf_counter()
                run_phase1_replication(
                    sp, rep, games_meta, design, splits, base_params, t3_cands, save_cache=True
                )
                tp1_list.append(time.perf_counter() - t0)
            t1 = time.perf_counter()
            run_phase2_replication(sp, rep, games_meta, design, splits, base_params, t3_cands)
            tp2_list.append(time.perf_counter() - t1)
        per_kind_times[name] = {
            "p1_s": float(np.mean(tp1_list)) if tp1_list else 0.0,
            "p2_s": float(np.mean(tp2_list)),
        }

    # Project full run time cleanly
    proj_p1_s = (
        100 * per_kind_times["zero_all4"]["p1_s"]
        + 150 * per_kind_times["T2_L_500"]["p1_s"]
        + 150 * per_kind_times["T2_S_15"]["p1_s"]
        + 150 * per_kind_times["T2_R_7.5"]["p1_s"]
        + 100 * per_kind_times["T3_L_500"]["p1_s"]
        + 100 * per_kind_times["T3_W_10"]["p1_s"]
    )
    proj_p2_s = (
        100 * per_kind_times["zero_all4"]["p2_s"]
        + 150 * per_kind_times["T2_L_500"]["p2_s"]
        + 150 * per_kind_times["T2_S_15"]["p2_s"]
        + 150 * per_kind_times["T2_R_7.5"]["p2_s"]
        + 100 * per_kind_times["T3_L_500"]["p2_s"]
        + 100 * per_kind_times["T3_W_10"]["p2_s"]
        + 150 * per_kind_times["T1_L_500"]["p2_s"]
        + 150 * per_kind_times["T1_S_15"]["p2_s"]
        + 150 * per_kind_times["T1_R_7.5"]["p2_s"]
    )
    pilot_report = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "per_rep_seconds": per_kind_times,
        "projected_phase1_seconds": proj_p1_s,
        "projected_phase1_minutes": proj_p1_s / 60.0,
        "projected_phase2_seconds": proj_p2_s,
        "projected_phase2_minutes": proj_p2_s / 60.0,
        "projected_total_minutes": (proj_p1_s + proj_p2_s) / 60.0,
        "projected_total_hours": (proj_p1_s + proj_p2_s) / 3600.0,
        "cuts_needed": (proj_p1_s + proj_p2_s) > 4.0 * 3600.0,
    }
    with PILOT_PATH.open("w", encoding="utf-8") as fh:
        json.dump(pilot_report, fh, indent=2)

    print("\n--- Pilot Timing Projection (2 reps each) ---")
    for k, v in per_kind_times.items():
        print(f"  {k:12s}: Phase1={v['p1_s']:.2f}s/rep, Phase2={v['p2_s']:.2f}s/rep")
    print(
        f"Projected Phase 1: {proj_p1_s / 60.0:.1f} min | "
        f"Phase 2: {proj_p2_s / 60.0:.1f} min | "
        f"Total: {(proj_p1_s + proj_p2_s) / 60.0:.1f} min "
        f"({(proj_p1_s + proj_p2_s) / 3600.0:.2f} hr) | "
        f"Cuts needed (>4h): {pilot_report['cuts_needed']}"
    )


def run_phase(phase: int) -> None:
    """Execute Phase 1 or Phase 2 with incremental resume and final summary."""
    t_start = time.perf_counter()
    with_labels = phase == 2
    print(f"=== C0 Power Check — Phase {phase} (with_labels={with_labels}) ===")
    games_meta, design, labels_sha = load_dev_draft_structure(with_labels=with_labels)
    if with_labels:
        print(f"Verified champion labels SHA-256: {labels_sha} (frozen {LABELS_FREEZE_DATE})")
    base_params = estimate_or_load_base_parameters(games_meta, force_recompute=False)
    splits = _make_splits(games_meta, design)
    t3_cands = compute_t3_candidate_pairs(design)

    if phase == 1:
        scenarios = [s for s in ALL_SCENARIOS if s.phase == 1]
        done_keys = _load_completed_keys(REP_JSONL_P1)
        total_reps = sum(s.n_reps for s in scenarios)
        completed = 0
        for spec in scenarios:
            sc_t0 = time.perf_counter()
            sc_done = 0
            for rep in range(spec.n_reps):
                if (spec.name, rep) in done_keys and _cache_path(spec.name, rep).exists():
                    completed += 1
                    sc_done += 1
                    continue
                rep_rows, comp_rows = run_phase1_replication(
                    spec, rep, games_meta, design, splits, base_params, t3_cands, save_cache=True
                )
                _append_jsonl(REP_JSONL_P1, rep_rows)
                _append_jsonl(COMP_JSONL_P1, comp_rows)
                done_keys.add((spec.name, rep))
                completed += 1
                sc_done += 1
            print(
                f"  [P1] {spec.name:12s} ({sc_done}/{spec.n_reps} reps) "
                f"in {time.perf_counter() - sc_t0:.1f}s | overall {completed}/{total_reps}",
                flush=True,
            )
    elif phase == 2:
        scenarios = list(ALL_SCENARIOS)
        done_keys = _load_completed_keys(REP_JSONL_P2)
        total_reps = sum(s.n_reps for s in scenarios)
        completed = 0
        for spec in scenarios:
            sc_t0 = time.perf_counter()
            sc_done = 0
            for rep in range(spec.n_reps):
                if (spec.name, rep) in done_keys:
                    completed += 1
                    sc_done += 1
                    continue
                rep_rows, comp_rows, t2_corr = run_phase2_replication(
                    spec, rep, games_meta, design, splits, base_params, t3_cands
                )
                _append_jsonl(REP_JSONL_P2, rep_rows)
                _append_jsonl(COMP_JSONL_P2, comp_rows)
                if t2_corr is not None:
                    _append_jsonl(T2_CORR_JSONL, [t2_corr])
                done_keys.add((spec.name, rep))
                completed += 1
                sc_done += 1
            print(
                f"  [P2] {spec.name:12s} ({sc_done}/{spec.n_reps} reps) "
                f"in {time.perf_counter() - sc_t0:.1f}s | overall {completed}/{total_reps}",
                flush=True,
            )
    else:
        raise ValueError(f"Unsupported phase {phase}; expected 1 or 2")

    elapsed = time.perf_counter() - t_start
    runtime_path = OUTPUT_DIR / "runtime.json"
    runtime_info: dict[str, Any] = {}
    if runtime_path.exists():
        with runtime_path.open("r", encoding="utf-8") as fh:
            runtime_info = json.load(fh)
    runtime_info[f"phase{phase}_seconds"] = elapsed
    runtime_info[f"phase{phase}_minutes"] = elapsed / 60.0
    runtime_info["cuts_applied"] = []
    with runtime_path.open("w", encoding="utf-8") as fh:
        json.dump(runtime_info, fh, indent=2)

    summary = build_and_save_summary(
        phase_completed=phase,
        games_meta=games_meta,
        design=design,
        base_params=base_params,
        t3_candidates=t3_cands,
        labels_sha=labels_sha,
        runtime_info=runtime_info,
    )
    print(f"\nPhase {phase} completed in {elapsed / 60.0:.2f} min. Decision table:")
    for row in summary["decision_table"]:
        det = row["detection_rate"]
        fpr = row["zero_fpr"]
        det_s = f"{det*100:.1f}%" if not math.isnan(det) else "pending"
        fpr_s = f"{fpr*100:.1f}%" if not math.isnan(fpr) else "pending"
        print(
            f"  {row['family']:9s} | {row['kind']} | {row['judged_on']:35s} | "
            f"det={det_s:7s} | fpr={fpr_s:7s} -> {row['verdict']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="C0 power check simulation runner.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot", action="store_true", help="Estimate base params & run 2-rep pilot.")
    group.add_argument("--phase", type=int, choices=(1, 2), help="Run Phase 1 or Phase 2.")
    args = parser.parse_args()

    if args.pilot:
        run_pilot()
    else:
        run_phase(int(args.phase))


if __name__ == "__main__":
    main()
