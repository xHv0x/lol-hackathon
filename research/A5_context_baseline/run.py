"""A5 runner: context baseline (team & lineup Elo, shrunk side, game number).

Strictly follows research/A5_context_baseline/PLAN.md and docs/research/PROTOCOL.md:
1. Vault outcomes are NEVER read and vault games are NEVER scored.
2. All tuning constants (M2 shrinkage, M3/M4 K and r) and the best context model
   are chosen strictly on tuning blocks 3-5 (Draft universe, n=447 games).
3. Constants and model selection are frozen, then confirmation blocks 6-9
   (Draft universe, n=580 games) are scored ONCE.
4. State universe (1,697 games; 588 confirmation) is run as a secondary check
   using the exact same frozen constants.
5. Writes git-ignored outputs to derived/research/A5/:
   - ratings_asof.parquet (all 1,697 State games; vault computed without vault outcomes)
   - predictions_<model>.parquet (tuning & confirmation blocks only)
   - summary.json (full tuning surfaces, confirmation scores, bootstraps, verdict)
"""

from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.research.benchmarks import (
    BlueSideRateModel,
    ConstantHalfModel,
    evaluate_model_on_folds,
)
from src.research.metrics import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    brier_score,
    calibration_intercept_slope,
    log_loss,
    paired_series_bootstrap,
    per_game_brier_score,
    per_game_log_loss,
)
from src.research.ratings import (
    DEFAULT_K_GRID,
    DEFAULT_M2_SHRINKAGE_GRID,
    DEFAULT_R_GRID,
    CombinedContextModel,
    EloRecalibratedModel,
    ShrunkSideModel,
    build_ratings_asof_table,
    compute_per_game_lineup_elo,
    compute_per_game_team_elo,
)
from src.research.splits import (
    DEFAULT_ASSIGNMENT_PATH,
    GAME_KEY_COLS,
    LEAGUE_GROUPS,
    load_splits,
)

OUTPUT_DIR = ROOT / "derived" / "research" / "A5"
BOOTSTRAP_SEED = DEFAULT_BOOTSTRAP_SEED
BOOTSTRAP_RESAMPLES = DEFAULT_BOOTSTRAP_RESAMPLES


def _clean_float(val: float | None) -> float | None:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    return float(val)


def _score_subset(df: pd.DataFrame) -> dict[str, Any]:
    y = df["outcome"].to_numpy(dtype=float)
    p = df["prediction"].to_numpy(dtype=float)
    cal = calibration_intercept_slope(y, p)
    outside_40_60 = float(np.mean((p < 0.40) | (p > 0.60)))
    return {
        "n_games": int(len(df)),
        "n_series": int(df["series_id"].nunique()),
        "blue_win_rate": float(y.mean()),
        "mean_pred": float(p.mean()),
        "log_loss": log_loss(y, p),
        "brier": brier_score(y, p),
        "cal_intercept": _clean_float(cal["intercept"]),
        "cal_slope": _clean_float(cal["slope"]),
        "share_outside_40_60": outside_40_60,
        "n_outside_40_60": int(np.sum((p < 0.40) | (p > 0.60))),
        "pred_std": float(np.std(p)),
        "pred_min": float(np.min(p)),
        "pred_q10": float(np.quantile(p, 0.10)),
        "pred_q90": float(np.quantile(p, 0.90)),
        "pred_max": float(np.max(p)),
    }


def _bootstrap_pair(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
) -> dict[str, Any]:
    """Paired series bootstrap of (A - B) on log loss and Brier score."""
    assert df_a[list(GAME_KEY_COLS)].reset_index(drop=True).equals(
        df_b[list(GAME_KEY_COLS)].reset_index(drop=True)
    ), "Misaligned game keys in paired bootstrap"
    ll_a = per_game_log_loss(df_a["outcome"], df_a["prediction"])
    ll_b = per_game_log_loss(df_b["outcome"], df_b["prediction"])
    br_a = per_game_brier_score(df_a["outcome"], df_a["prediction"])
    br_b = per_game_brier_score(df_b["outcome"], df_b["prediction"])
    return {
        "log_loss": paired_series_bootstrap(
            df_a["series_id"],
            ll_a,
            ll_b,
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        ),
        "brier": paired_series_bootstrap(
            df_a["series_id"],
            br_a,
            br_b,
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        ),
    }


def _bootstrap_with_subgroups(
    preds_a: pd.DataFrame,
    preds_b: pd.DataFrame,
    split: str,
) -> dict[str, Any]:
    sub_a = preds_a[preds_a["split"] == split].reset_index(drop=True)
    sub_b = preds_b[preds_b["split"] == split].reset_index(drop=True)
    out: dict[str, Any] = {
        "pooled": _bootstrap_pair(sub_a, sub_b),
        "by_league_group": {},
        "by_season": {},
        "by_league_group_season": {},
    }
    for lg in LEAGUE_GROUPS:
        mask = sub_a["league_group"] == lg
        if mask.any():
            out["by_league_group"][lg] = _bootstrap_pair(
                sub_a.loc[mask], sub_b.loc[mask]
            )
    for season in sorted(sub_a["season"].astype(str).unique().tolist()):
        mask = sub_a["season"].astype(str) == season
        if mask.any():
            out["by_season"][season] = _bootstrap_pair(
                sub_a.loc[mask], sub_b.loc[mask]
            )
    for (lg, season), _ in sub_a.groupby(["league_group", "season"], sort=True):
        mask = (sub_a["league_group"] == lg) & (sub_a["season"] == season)
        out["by_league_group_season"][f"{lg}_{season}"] = _bootstrap_pair(
            sub_a.loc[mask], sub_b.loc[mask]
        )
    return out


def _evaluate_suite(
    model_factories: dict[str, Any],
    games_df: pd.DataFrame,
    assignment: pd.DataFrame,
    *,
    splits: tuple[str, ...],
) -> dict[str, pd.DataFrame]:
    preds: dict[str, pd.DataFrame] = {}
    for name, factory in model_factories.items():
        df = evaluate_model_on_folds(factory, games_df, assignment, splits=splits)
        assert (df["split"] != "vault").all(), f"Vault leaked into {name}!"
        preds[name] = df
    ref_keys = preds["M0"][[*GAME_KEY_COLS, "block", "split"]]
    for name, df in preds.items():
        assert df[[*GAME_KEY_COLS, "block", "split"]].equals(ref_keys), (
            f"Prediction keys misaligned for {name}"
        )
    return preds


def _summarize_predictions(
    predictions: dict[str, pd.DataFrame],
    *,
    best_model_id: str,
    m5_base_id: str,
    splits: tuple[str, ...],
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "pooled": {},
        "by_league_group": {},
        "by_season": {},
        "by_league_group_season": {},
        "bootstraps": {},
    }
    model_ids = list(predictions.keys())
    for split in splits:
        out["pooled"][split] = {}
        out["by_league_group"][split] = {}
        out["by_season"][split] = {}
        out["by_league_group_season"][split] = {}

        ref = predictions["M0"]
        split_mask = ref["split"] == split
        for mid in model_ids:
            out["pooled"][split][mid] = _score_subset(predictions[mid].loc[split_mask])

        for lg in LEAGUE_GROUPS:
            mask = split_mask & (ref["league_group"] == lg)
            if not mask.any():
                continue
            out["by_league_group"][split][lg] = {
                mid: _score_subset(predictions[mid].loc[mask]) for mid in model_ids
            }

        for season in sorted(ref.loc[split_mask, "season"].astype(str).unique().tolist()):
            mask = split_mask & (ref["season"].astype(str) == season)
            out["by_season"][split][season] = {
                mid: _score_subset(predictions[mid].loc[mask]) for mid in model_ids
            }

        for (lg, season), _ in ref.loc[split_mask].groupby(
            ["league_group", "season"], sort=True
        ):
            mask = (
                split_mask
                & (ref["league_group"] == lg)
                & (ref["season"] == season)
            )
            out["by_league_group_season"][split][f"{lg}_{season}"] = {
                mid: _score_subset(predictions[mid].loc[mask]) for mid in model_ids
            }

        out["bootstraps"][split] = {
            "best_vs_M0": _bootstrap_with_subgroups(
                predictions[best_model_id], predictions["M0"], split
            ),
            "best_vs_M1": _bootstrap_with_subgroups(
                predictions[best_model_id], predictions["M1"], split
            ),
            "M4_vs_M3": _bootstrap_with_subgroups(
                predictions["M4"], predictions["M3"], split
            ),
            "M5_vs_base": _bootstrap_with_subgroups(
                predictions["M5"], predictions[m5_base_id], split
            ),
        }
    return out


def _inspect_fitted_block_params(
    draft_dev: pd.DataFrame,
    assignment: pd.DataFrame,
    *,
    m5_base_diff_col: str,
    m2_shrinkage: float,
) -> dict[str, list[dict[str, Any]]]:
    """Record per-block fitted logistic parameters on training games for transparency."""
    from src.research.splits import get_training_games_for_block

    scored_blocks = sorted(
        int(b)
        for b in assignment.loc[
            assignment["split"].isin(("tuning", "confirmation")), "block"
        ]
        .dropna()
        .unique()
    )
    records: dict[str, list[dict[str, Any]]] = {"M3": [], "M4": [], "M5": []}
    for b in scored_blocks:
        split_label = str(assignment.loc[assignment["block"] == b, "split"].iloc[0])
        train_keys = get_training_games_for_block(assignment, b)[list(GAME_KEY_COLS)]
        train_df = draft_dev.merge(train_keys, on=list(GAME_KEY_COLS), how="inner")

        m3 = EloRecalibratedModel("team_elo_diff").fit(train_df)
        records["M3"].append(
            {
                "block": b,
                "split": split_label,
                "n_train": int(len(train_df)),
                "intercept": float(m3.intercept_),
                "slope_per_400": float(m3.slope_) * 400.0,
            }
        )
        m4 = EloRecalibratedModel("lineup_elo_diff").fit(train_df)
        records["M4"].append(
            {
                "block": b,
                "split": split_label,
                "n_train": int(len(train_df)),
                "intercept": float(m4.intercept_),
                "slope_per_400": float(m4.slope_) * 400.0,
            }
        )
        m5 = CombinedContextModel(
            m5_base_diff_col, side_shrinkage=m2_shrinkage
        ).fit(train_df)
        records["M5"].append(
            {
                "block": b,
                "split": split_label,
                "n_train": int(len(train_df)),
                "slope_per_400": float(m5.slope_) * 400.0,
                "theta_game2": float(m5.theta_game2_),
                "theta_game3plus": float(m5.theta_game3plus_),
            }
        )
    return records


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    assignment = load_splits(ROOT / DEFAULT_ASSIGNMENT_PATH)
    games_raw = pd.read_parquet(ROOT / "derived" / "games.parquet")
    quality_flags = pd.read_parquet(ROOT / "derived" / "quality_flags.parquet")
    participants = pd.read_parquet(ROOT / "derived" / "participants.parquet")

    # Assemble State-universe metadata, strictly isolating vault rows before reading outcomes.
    assign_renamed = assignment.rename(columns={"split": "eval_split"})
    games_renamed = games_raw.rename(columns={"split": "tournament_split"})
    state_meta = assign_renamed.merge(
        games_renamed, on=list(GAME_KEY_COLS), how="inner"
    ).merge(
        quality_flags[[*GAME_KEY_COLS, "draft_eligible"]],
        on=list(GAME_KEY_COLS),
        how="inner",
    )

    # Non-vault development games ONLY (vault outcomes are never touched).
    state_dev = state_meta.loc[state_meta["eval_split"] != "vault"].copy()
    state_dev["blue_won"] = (
        state_dev["winner_team_id"].astype(str) == state_dev["blue_team_id"].astype(str)
    ).astype(float)
    draft_dev = state_dev.loc[state_dev["draft_eligible"]].copy().reset_index(drop=True)

    print(
        f"=== A5 Context Baseline (run {run_timestamp}) ===\n"
        f"Dev games (non-vault): State={len(state_dev)}, Draft={len(draft_dev)} "
        f"(vault outcomes NEVER read)"
    )

    # ------------------------------------------------------------------
    # PHASE 1: TUNING BLOCKS 3-5 ONLY (Draft universe)
    # ------------------------------------------------------------------
    print("\n[Phase 1] Tuning on Draft universe Blocks 3-5 only...")

    # M2 shrinkage grid
    m2_grid_rows: list[dict[str, Any]] = []
    for m_val in DEFAULT_M2_SHRINKAGE_GRID:
        p_df = evaluate_model_on_folds(
            lambda m=m_val: ShrunkSideModel(shrinkage=m),
            draft_dev,
            assignment,
            splits=("tuning",),
        )
        sc = _score_subset(p_df)
        m2_grid_rows.append(
            {
                "shrinkage": "inf" if math.isinf(m_val) else float(m_val),
                "shrinkage_numeric": None if math.isinf(m_val) else float(m_val),
                "is_inf": math.isinf(m_val),
                "log_loss": sc["log_loss"],
                "brier": sc["brier"],
                "cal_intercept": sc["cal_intercept"],
                "cal_slope": sc["cal_slope"],
                "n_games": sc["n_games"],
            }
        )
    best_m2_row = min(m2_grid_rows, key=lambda row: row["log_loss"])
    m2_star = math.inf if best_m2_row["is_inf"] else float(best_m2_row["shrinkage_numeric"])
    print(f"  M2 selected shrinkage m* = {best_m2_row['shrinkage']} (tuning LL = {best_m2_row['log_loss']:.4f})")

    # M3 Team Elo K x r grid
    m3_grid_rows: list[dict[str, Any]] = []
    for k_val in DEFAULT_K_GRID:
        for r_val in DEFAULT_R_GRID:
            elo_df = compute_per_game_team_elo(
                state_dev, draft_dev, k=k_val, r=r_val
            )
            df_with_elo = draft_dev.merge(elo_df, on=list(GAME_KEY_COLS), how="inner")
            p_df = evaluate_model_on_folds(
                lambda: EloRecalibratedModel("team_elo_diff", name="M3"),
                df_with_elo,
                assignment,
                splits=("tuning",),
            )
            sc = _score_subset(p_df)
            m3_grid_rows.append(
                {
                    "K": float(k_val),
                    "r": float(r_val),
                    "log_loss": sc["log_loss"],
                    "brier": sc["brier"],
                    "cal_intercept": sc["cal_intercept"],
                    "cal_slope": sc["cal_slope"],
                    "n_games": sc["n_games"],
                }
            )
    best_m3_row = min(m3_grid_rows, key=lambda row: row["log_loss"])
    k_team_star = float(best_m3_row["K"])
    r_team_star = float(best_m3_row["r"])
    print(
        f"  M3 (Team Elo) selected K*={k_team_star:g}, r*={r_team_star:g} "
        f"(tuning LL = {best_m3_row['log_loss']:.4f})"
    )

    # M4 Lineup Elo K x r grid
    m4_grid_rows: list[dict[str, Any]] = []
    for k_val in DEFAULT_K_GRID:
        for r_val in DEFAULT_R_GRID:
            elo_df = compute_per_game_lineup_elo(
                state_dev, participants, draft_dev, k=k_val, r=r_val
            )
            df_with_elo = draft_dev.merge(elo_df, on=list(GAME_KEY_COLS), how="inner")
            p_df = evaluate_model_on_folds(
                lambda: EloRecalibratedModel("lineup_elo_diff", name="M4"),
                df_with_elo,
                assignment,
                splits=("tuning",),
            )
            sc = _score_subset(p_df)
            m4_grid_rows.append(
                {
                    "K": float(k_val),
                    "r": float(r_val),
                    "log_loss": sc["log_loss"],
                    "brier": sc["brier"],
                    "cal_intercept": sc["cal_intercept"],
                    "cal_slope": sc["cal_slope"],
                    "n_games": sc["n_games"],
                }
            )
    best_m4_row = min(m4_grid_rows, key=lambda row: row["log_loss"])
    k_lineup_star = float(best_m4_row["K"])
    r_lineup_star = float(best_m4_row["r"])
    print(
        f"  M4 (Lineup Elo) selected K*={k_lineup_star:g}, r*={r_lineup_star:g} "
        f"(tuning LL = {best_m4_row['log_loss']:.4f})"
    )

    # Choose M5 base strictly on tuning blocks
    if best_m3_row["log_loss"] <= best_m4_row["log_loss"]:
        m5_base_id = "M3"
        m5_base_diff_col = "team_elo_diff"
    else:
        m5_base_id = "M4"
        m5_base_diff_col = "lineup_elo_diff"
    print(f"  M5 base selected on tuning: {m5_base_id} ({m5_base_diff_col})")

    # Build and save full ratings_asof.parquet (all 1,697 State games; vault without vault outcomes!)
    ratings_asof = build_ratings_asof_table(
        games_raw,
        participants,
        assignment,
        team_k=k_team_star,
        team_r=r_team_star,
        lineup_k=k_lineup_star,
        lineup_r=r_lineup_star,
        quality_flags=quality_flags,
    )
    assert len(ratings_asof) == len(state_meta), "ratings_asof row count mismatch"
    for col in (
        "team_elo_blue",
        "team_elo_red",
        "team_elo_diff",
        "lineup_elo_blue",
        "lineup_elo_red",
        "lineup_elo_diff",
    ):
        assert not ratings_asof[col].isna().any(), f"Null values found in {col}"
    ratings_path = OUTPUT_DIR / "ratings_asof.parquet"
    ratings_asof.to_parquet(ratings_path, index=False)
    print(f"  Saved {ratings_path} ({len(ratings_asof)} State games, vault outcomes untouched)")

    # Attach frozen ratings to dev tables (non-vault only!)
    rating_cols = [
        *GAME_KEY_COLS,
        "team_elo_blue",
        "team_elo_red",
        "team_elo_diff",
        "lineup_elo_blue",
        "lineup_elo_red",
        "lineup_elo_diff",
    ]
    draft_dev_full = draft_dev.merge(
        ratings_asof[rating_cols], on=list(GAME_KEY_COLS), how="inner"
    )
    state_dev_full = state_dev.merge(
        ratings_asof[rating_cols], on=list(GAME_KEY_COLS), how="inner"
    )

    model_factories: dict[str, Any] = {
        "M0": ConstantHalfModel,
        "M1": BlueSideRateModel,
        "M2": lambda: ShrunkSideModel(shrinkage=m2_star),
        "M3": lambda: EloRecalibratedModel("team_elo_diff", name="M3"),
        "M4": lambda: EloRecalibratedModel("lineup_elo_diff", name="M4"),
        "M5": lambda: CombinedContextModel(
            m5_base_diff_col, side_shrinkage=m2_star, name="M5"
        ),
    }

    # Score M0-M5 on tuning blocks to select overall best context model (among M1-M5)
    tuning_preds = _evaluate_suite(
        model_factories, draft_dev_full, assignment, splits=("tuning",)
    )
    tuning_ll = {
        mid: _score_subset(tuning_preds[mid])["log_loss"] for mid in model_factories
    }
    best_model_id = min(
        ("M1", "M2", "M3", "M4", "M5"), key=lambda mid: tuning_ll[mid]
    )
    print("\n  Tuning log loss (Draft universe, n=447):")
    for mid, ll in tuning_ll.items():
        marker = " <-- SELECTED BEST" if mid == best_model_id else ""
        print(f"    {mid}: {ll:.4f}{marker}")

    # ------------------------------------------------------------------
    # PHASE 2: CONFIRMATION BLOCKS 6-9 ONCE (CONSTANTS & MODEL FROZEN)
    # ------------------------------------------------------------------
    print("\n[Phase 2] Scoring Draft confirmation blocks 6-9 ONCE (all settings frozen)...")
    draft_preds = _evaluate_suite(
        model_factories, draft_dev_full, assignment, splits=("tuning", "confirmation")
    )
    for mid, df in draft_preds.items():
        df.to_parquet(OUTPUT_DIR / f"predictions_{mid}.parquet", index=False)

    draft_summary = _summarize_predictions(
        draft_preds,
        best_model_id=best_model_id,
        m5_base_id=m5_base_id,
        splits=("tuning", "confirmation"),
    )

    # Apply pre-registered verdict rule on Draft confirmation blocks
    conf_best = draft_summary["pooled"]["confirmation"][best_model_id]
    conf_boot_m0 = draft_summary["bootstraps"]["confirmation"]["best_vs_M0"]["pooled"][
        "log_loss"
    ]
    cal_slope = conf_best["cal_slope"]
    beats_m0 = conf_boot_m0["ci_high"] < 0.0
    slope_ok = (cal_slope is not None) and (0.8 <= cal_slope <= 1.2)
    if beats_m0 and slope_ok:
        verdict = "supported"
    elif beats_m0 and not slope_ok:
        verdict = "inconclusive"
    else:
        verdict = "not supported"

    # ------------------------------------------------------------------
    # PHASE 3: SECONDARY CHECK ON STATE UNIVERSE (1,697 games, frozen settings)
    # ------------------------------------------------------------------
    print("\n[Phase 3] Secondary check on State universe (frozen settings)...")
    state_preds = _evaluate_suite(
        model_factories, state_dev_full, assignment, splits=("tuning", "confirmation")
    )
    state_summary = _summarize_predictions(
        state_preds,
        best_model_id=best_model_id,
        m5_base_id=m5_base_id,
        splits=("tuning", "confirmation"),
    )

    # Load F4 v0_retrained reference numbers if available
    f4_ref = None
    f4_path = ROOT / "derived" / "research" / "F4" / "summary.json"
    if f4_path.exists():
        f4_data = json.loads(f4_path.read_text(encoding="utf-8"))
        f4_ref = {
            "tuning_v0_retrained": f4_data["pooled"]["tuning"]["v0_retrained"],
            "confirmation_v0_retrained": f4_data["pooled"]["confirmation"][
                "v0_retrained"
            ],
        }

    block_params = _inspect_fitted_block_params(
        draft_dev_full,
        assignment,
        m5_base_diff_col=m5_base_diff_col,
        m2_shrinkage=m2_star,
    )

    summary: dict[str, Any] = {
        "experiment": "A5_context_baseline",
        "run_timestamp_utc": run_timestamp,
        "universe_primary": "Draft (draft_eligible == True)",
        "universe_secondary": "State (analysis_eligible == True)",
        "vault_scored": False,
        "vault_outcomes_read": False,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "selected": {
            "M2_shrinkage": best_m2_row["shrinkage"],
            "M3_K": k_team_star,
            "M3_r": r_team_star,
            "M4_K": k_lineup_star,
            "M4_r": r_lineup_star,
            "M5_base": m5_base_id,
            "M5_base_diff_col": m5_base_diff_col,
            "best_model": best_model_id,
        },
        "tuning_grids": {
            "M2": m2_grid_rows,
            "M3": m3_grid_rows,
            "M4": m4_grid_rows,
        },
        "draft_universe": draft_summary,
        "state_universe_check": state_summary,
        "fitted_block_params": block_params,
        "f4_reference": f4_ref,
        "verdict": {
            "status": verdict,
            "best_model": best_model_id,
            "confirmation_log_loss": conf_best["log_loss"],
            "confirmation_brier": conf_best["brier"],
            "confirmation_cal_intercept": conf_best["cal_intercept"],
            "confirmation_cal_slope": cal_slope,
            "confirmation_share_outside_40_60": conf_best["share_outside_40_60"],
            "best_vs_M0_log_loss_diff": conf_boot_m0["point_estimate"],
            "best_vs_M0_ci_low": conf_boot_m0["ci_low"],
            "best_vs_M0_ci_high": conf_boot_m0["ci_high"],
            "excludes_zero_in_hypothesized_direction": beats_m0,
            "cal_slope_in_08_12": slope_ok,
        },
    }

    summary_path = OUTPUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print concise confirmation report
    print("\n=== CONFIRMATION RESULTS (Draft universe, Blocks 6-9, n=580 games) ===")
    for mid in model_factories:
        m = draft_summary["pooled"]["confirmation"][mid]
        slope_s = "n/a" if m["cal_slope"] is None else f"{m['cal_slope']:.4f}"
        int_s = "n/a" if m["cal_intercept"] is None else f"{m['cal_intercept']:+.4f}"
        print(
            f"  {mid} | n={m['n_games']:3d} ({m['n_series']:3d} ser) "
            f"| LL={m['log_loss']:.4f} | Brier={m['brier']:.4f} "
            f"| cal_int={int_s} | cal_slope={slope_s} "
            f"| outside 40-60%={m['share_outside_40_60']*100:5.1f}%"
        )

    print("\n=== PAIRED SERIES BOOTSTRAPS (Confirmation, Draft, 2000 resamples, seed=42) ===")
    for comp_name, comp_dict in draft_summary["bootstraps"]["confirmation"].items():
        ll_b = comp_dict["pooled"]["log_loss"]
        print(
            f"  {comp_name:12s} | LL diff = {ll_b['point_estimate']:+.4f} "
            f"[{ll_b['ci_low']:+.4f}, {ll_b['ci_high']:+.4f}] "
            f"(n={ll_b['n_games']} games, {ll_b['n_series']} series)"
        )

    st_best = state_summary["pooled"]["confirmation"][best_model_id]
    st_b0 = state_summary["bootstraps"]["confirmation"]["best_vs_M0"]["pooled"]["log_loss"]
    print(
        f"\n=== SECONDARY CHECK (State universe confirmation, n={st_best['n_games']} games) ===\n"
        f"  {best_model_id}: LL={st_best['log_loss']:.4f}, Brier={st_best['brier']:.4f}, "
        f"cal_slope={st_best['cal_slope']:.4f}, "
        f"diff vs M0={st_b0['point_estimate']:+.4f} [{st_b0['ci_low']:+.4f}, {st_b0['ci_high']:+.4f}]"
    )
    print(f"\n>>> VERDICT (H-A5): {verdict.upper()} <<<")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
