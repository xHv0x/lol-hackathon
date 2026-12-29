"""A2b runner: early-state information scorecard (conditional win models).

Strictly follows ``research/A2b_state_scorecard/PLAN.md`` and
``docs/research/BRIEF_A2B_STATE_SCORECARD.md``:

1. Vault games are NEVER read and NEVER scored.
2. All model choices (gold representation g*, extra variables for S2*, and
   ridge penalties for S3 and H) are made strictly on tuning blocks 3–5
   at minute 15 (n = 451 games, all 2025).
3. Choices are frozen and applied unchanged to minutes 10, 15, and 20, then
   confirmation blocks 6–9 (n = 588 games, late 2025 & 2026) are scored ONCE.
4. Writes git-ignored outputs to ``derived/research/A2b/``:
   - ``summary.json``
   - ``predictions_m10.parquet``, ``predictions_m15.parquet``, ``predictions_m20.parquet``
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.research.benchmarks import evaluate_model_on_folds
from src.research.metrics import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    log_loss,
)
from src.research.splits import GAME_KEY_COLS, LEAGUE_GROUPS
from src.research.state_features import (
    ALL_STATE_VARIABLES,
    CHECKPOINTS,
    DEFAULT_RIDGE_GRID,
    EXTRA_VARIABLES,
    KILL_DISAGREEMENT_NOTE,
    PRIMARY_CHECKPOINT,
    ConditionalStateLogisticModel,
    PartiallyPooledSlopeModel,
    assert_identical_game_sets,
    build_checkpoint_features,
    choose_gold_representation,
    compute_information_share,
    estimate_league_season_slopes,
    evaluate_ladder_at_checkpoint,
    evaluate_verdict,
    load_development_tables,
    score_and_compare_by_subgroups,
    score_predictions,
    select_best_penalty,
    select_extra_variables,
)

OUTPUT_DIR = ROOT / "derived" / "research" / "A2b"
BOOTSTRAP_RESAMPLES = DEFAULT_BOOTSTRAP_RESAMPLES
BOOTSTRAP_SEED = DEFAULT_BOOTSTRAP_SEED


def _score_by_subgroups(df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {
        "overall": score_predictions(df),
        "by_season": {},
        "by_league_group": {},
        "by_block": {},
    }
    for season in sorted(df["season"].astype(str).unique()):
        sub = df[df["season"].astype(str) == season]
        if not sub.empty:
            out["by_season"][season] = score_predictions(sub)
    for lg in LEAGUE_GROUPS:
        sub = df[df["league_group"].astype(str) == lg]
        if not sub.empty:
            out["by_league_group"][lg] = score_predictions(sub)
    for b in sorted(int(x) for x in df["block"].unique()):
        sub = df[df["block"] == b]
        if not sub.empty:
            out["by_block"][str(b)] = score_predictions(sub)
    return out


def _save_wide_predictions(
    preds_by_model: dict[str, pd.DataFrame], path: Path
) -> None:
    assert_identical_game_sets(preds_by_model)
    ref = preds_by_model["S0"][
        [*GAME_KEY_COLS, "block", "split", "league_group", "season", "outcome"]
    ].copy()
    for name, df in preds_by_model.items():
        col = f"pred_{name.replace('*', 'star').replace('-', '_')}"
        ref[col] = df["prediction"].to_numpy(dtype=float)
    ref.to_parquet(path, index=False)


def _feature_diagnostics(df_cp: pd.DataFrame) -> dict[str, Any]:
    """Aggregate descriptive summary of the 10 state features (no raw rows)."""
    diag: dict[str, Any] = {}
    for col in ALL_STATE_VARIABLES:
        vals = df_cp[col].to_numpy(dtype=float)
        diag[col] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=0)),
            "nonzero_share": float(np.mean(vals != 0.0)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    return diag


def _run_tuning_selection(
    df15: pd.DataFrame, assignment: pd.DataFrame
) -> dict[str, Any]:
    """Make all three pre-registered choices strictly on tuning blocks 3–5 at minute 15."""
    # Step 1: S0, S1r, S1q on tuning only
    p_s0 = evaluate_model_on_folds(
        lambda: ConditionalStateLogisticModel((), ridge_lambda=0.0, name="S0"),
        df15,
        assignment,
        splits=("tuning",),
    )
    p_s1r = evaluate_model_on_folds(
        lambda: ConditionalStateLogisticModel(("gold_raw",), ridge_lambda=0.0, name="S1r"),
        df15,
        assignment,
        splits=("tuning",),
    )
    p_s1q = evaluate_model_on_folds(
        lambda: ConditionalStateLogisticModel(("gold_rel",), ridge_lambda=0.0, name="S1q"),
        df15,
        assignment,
        splits=("tuning",),
    )
    assert_identical_game_sets({"S0": p_s0, "S1r": p_s1r, "S1q": p_s1q})

    ll_s0 = log_loss(p_s0["outcome"], p_s0["prediction"])
    ll_s1r = log_loss(p_s1r["outcome"], p_s1r["prediction"])
    ll_s1q = log_loss(p_s1q["outcome"], p_s1q["prediction"])

    gold_choice = choose_gold_representation(ll_s1r, ll_s1q)
    g_star = gold_choice["chosen"]
    ll_s1 = ll_s1r if g_star == "gold_raw" else ll_s1q

    # Step 2: S2-x for each extra variable on tuning only
    s2_lls: dict[str, float] = {}
    for var in EXTRA_VARIABLES:
        p_x = evaluate_model_on_folds(
            lambda v=var: ConditionalStateLogisticModel(
                (g_star, v), ridge_lambda=0.0, name=f"S2-{v}"
            ),
            df15,
            assignment,
            splits=("tuning",),
        )
        s2_lls[var] = log_loss(p_x["outcome"], p_x["prediction"])

    def _eval_subset(extra_subset: list[str]) -> float:
        cols = (g_star, *extra_subset)
        p_sub = evaluate_model_on_folds(
            lambda c=cols: ConditionalStateLogisticModel(c, ridge_lambda=0.0),
            df15,
            assignment,
            splits=("tuning",),
        )
        return log_loss(p_sub["outcome"], p_sub["prediction"])

    extra_choice = select_extra_variables(ll_s1, s2_lls, _eval_subset)

    # Step 3a: S3 ridge penalty grid on tuning only
    s3_cols = (g_star, *EXTRA_VARIABLES)
    s3_grid_lls: dict[float, float] = {}
    for lam in DEFAULT_RIDGE_GRID:
        p_s3 = evaluate_model_on_folds(
            lambda l_val=lam: ConditionalStateLogisticModel(
                s3_cols, ridge_lambda=l_val, name="S3"
            ),
            df15,
            assignment,
            splits=("tuning",),
        )
        s3_grid_lls[lam] = log_loss(p_s3["outcome"], p_s3["prediction"])
    s3_penalty_choice = select_best_penalty(s3_grid_lls)

    # Step 3b: H ridge penalty grid on tuning only (for g*, plus alt gold for reference)
    h_grid_lls: dict[float, float] = {}
    for lam in DEFAULT_RIDGE_GRID:
        p_h = evaluate_model_on_folds(
            lambda l_val=lam: PartiallyPooledSlopeModel(
                gold_col=g_star, ridge_lambda=l_val, name="H"
            ),
            df15,
            assignment,
            splits=("tuning",),
        )
        h_grid_lls[lam] = log_loss(p_h["outcome"], p_h["prediction"])
    h_penalty_choice = select_best_penalty(h_grid_lls)

    alt_gold = "gold_rel" if g_star == "gold_raw" else "gold_raw"
    h_alt_grid_lls: dict[float, float] = {}
    for lam in DEFAULT_RIDGE_GRID:
        p_ha = evaluate_model_on_folds(
            lambda l_val=lam: PartiallyPooledSlopeModel(
                gold_col=alt_gold, ridge_lambda=l_val, name="H_alt"
            ),
            df15,
            assignment,
            splits=("tuning",),
        )
        h_alt_grid_lls[lam] = log_loss(p_ha["outcome"], p_ha["prediction"])
    h_alt_penalty_choice = select_best_penalty(h_alt_grid_lls)

    return {
        "n_tuning_games": int(len(p_s0)),
        "n_tuning_series": int(p_s0["series_id"].nunique()),
        "s0_tuning_ll": ll_s0,
        "s1_tuning_ll": ll_s1,
        "gold_choice": gold_choice,
        "extra_choice": extra_choice,
        "s3_penalty_choice": s3_penalty_choice,
        "h_penalty_choice": h_penalty_choice,
        "h_alt_gold": alt_gold,
        "h_alt_penalty_choice": h_alt_penalty_choice,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_timestamp = dt.datetime.now(dt.timezone.utc).isoformat()

    print("=== A2b: Early-state information scorecard (conditional models) ===")
    print("Loading State-universe development tables (vault strictly excluded)...")
    tables = load_development_tables(ROOT / "derived")
    games = tables["games"]
    assignment = tables["assignment"]
    state_grid = tables["state_grid"]
    objectives = tables["objectives"]

    n_dev_games = int(len(games))
    n_dev_series = int(games["series_id"].nunique())
    n_kill_disagree = int(games["kill_totals_disagree"].sum())
    print(
        f"Loaded {n_dev_games} dev games ({n_dev_series} series), 0 vault games; "
        f"{n_kill_disagree} games flagged for kill-total disagreement."
    )

    print("Extracting 10 blue-minus-red state variables at checkpoints 10, 15, 20...")
    feats = build_checkpoint_features(
        games, state_grid, objectives, checkpoints=CHECKPOINTS, require_complete=True
    )
    feats_by_cp = {
        cp: feats[feats["minute"] == cp].copy().reset_index(drop=True)
        for cp in CHECKPOINTS
    }
    for cp in CHECKPOINTS:
        assert len(feats_by_cp[cp]) == n_dev_games, f"Incomplete coverage at minute {cp}"

    # ------------------------------------------------------------------
    # 1. Tuning choices strictly on blocks 3–5 at minute 15
    # ------------------------------------------------------------------
    print("\n--- Tuning selection (blocks 3–5, minute 15 ONLY) ---")
    tuning = _run_tuning_selection(feats_by_cp[PRIMARY_CHECKPOINT], assignment)

    g_star = tuning["gold_choice"]["chosen"]
    extra_vars = tuple(tuning["extra_choice"]["selected"])
    lambda_s3 = float(tuning["s3_penalty_choice"]["best_lambda"])
    lambda_h = float(tuning["h_penalty_choice"]["best_lambda"])

    print(
        f"  Choice 1 (g*): {g_star} | {tuning['gold_choice']['reason']}"
    )
    print(
        f"  Choice 2 (S2* extras): {list(extra_vars)} "
        f"(total tuning gain over S1: {tuning['extra_choice']['total_gain_over_s1']:+.5f})"
    )
    for r in tuning["extra_choice"]["ranking"]:
        print(
            f"    S2-{r['variable']:12s}: tuning LL = {r['tuning_ll']:.5f}, "
            f"gain = {r['gain_over_s1']:+.5f} "
            f"{'[>=0.0010]' if r['meets_marginal_threshold'] else ''}"
        )
    print(
        f"  Choice 3a (S3 lambda*): {lambda_s3:g} "
        f"(tuning LL = {tuning['s3_penalty_choice']['best_tuning_ll']:.5f})"
    )
    print(
        f"  Choice 3b (H  lambda*): {lambda_h:g} "
        f"(tuning LL = {tuning['h_penalty_choice']['best_tuning_ll']:.5f}; "
        f"alt {tuning['h_alt_gold']} lambda* = {tuning['h_alt_penalty_choice']['best_lambda']:g})"
    )

    # ------------------------------------------------------------------
    # 2. Frozen evaluation across tuning & confirmation at minutes 10, 15, 20
    # ------------------------------------------------------------------
    print("\n--- Scoring frozen ladder on tuning (3–5) & confirmation (6–9) ---")
    summary: dict[str, Any] = {
        "experiment": "A2b_state_scorecard",
        "run_timestamp_utc": run_timestamp,
        "conditional_model_notice": (
            "All models in A2b are conditional models of P(blue wins) given an "
            "in-game state at minute t in {10, 15, 20}. No state variable is a pregame feature."
        ),
        "vault_read": False,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "scope": {
            "universe": "State (analysis_eligible == True)",
            "level": "game (blue perspective)",
            "n_dev_games": n_dev_games,
            "n_dev_series": n_dev_series,
            "n_train_only_games": int((games["eval_split"] == "train_only").sum()),
            "n_tuning_games": int((games["eval_split"] == "tuning").sum()),
            "n_confirmation_games": int((games["eval_split"] == "confirmation").sum()),
            "n_kill_disagree_dev": n_kill_disagree,
            "kill_disagree_by_split": {
                sp: int(games.loc[games["eval_split"] == sp, "kill_totals_disagree"].sum())
                for sp in ("train_only", "tuning", "confirmation")
            },
            "games_by_block_and_league_season": {
                str(b): {
                    str(ls): int(cnt)
                    for ls, cnt in grp.groupby("league_season").size().items()
                }
                for b, grp in games.groupby("block", sort=True)
            },
        },
        "tuning_selection_m15": tuning,
        "frozen_choices": {
            "gold_star": g_star,
            "extra_vars": list(extra_vars),
            "lambda_s3": lambda_s3,
            "lambda_h": lambda_h,
        },
        "feature_diagnostics": {},
        "checkpoints": {},
    }

    s0_preds_by_split_cp: dict[str, dict[int, pd.DataFrame]] = {
        "tuning": {},
        "confirmation": {},
    }
    s1_preds_by_split_cp: dict[str, dict[int, pd.DataFrame]] = {
        "tuning": {},
        "confirmation": {},
    }

    for cp in CHECKPOINTS:
        df_cp = feats_by_cp[cp]
        summary["feature_diagnostics"][str(cp)] = _feature_diagnostics(df_cp)

        preds_all = evaluate_ladder_at_checkpoint(
            df_cp,
            assignment,
            gold_star=g_star,
            extra_vars=extra_vars,
            lambda_s3=lambda_s3,
            lambda_h=lambda_h,
            splits=("tuning", "confirmation"),
        )
        _save_wide_predictions(preds_all, OUTPUT_DIR / f"predictions_m{cp}.parquet")

        cp_out: dict[str, Any] = {}
        for sp in ("tuning", "confirmation"):
            preds_sp = {
                name: df[df["split"] == sp].copy().reset_index(drop=True)
                for name, df in preds_all.items()
            }
            assert_identical_game_sets(preds_sp)
            s0_preds_by_split_cp[sp][cp] = preds_sp["S0"]
            s1_preds_by_split_cp[sp][cp] = preds_sp["S1"]

            metrics_sp = {
                name: _score_by_subgroups(df) for name, df in preds_sp.items()
            }
            comparisons_sp: dict[str, Any] = {
                "S1_vs_S0": score_and_compare_by_subgroups(
                    preds_sp["S1"],
                    preds_sp["S0"],
                    n_resamples=BOOTSTRAP_RESAMPLES,
                    seed=BOOTSTRAP_SEED,
                ),
                "S1q_vs_S1r": score_and_compare_by_subgroups(
                    preds_sp["S1q"],
                    preds_sp["S1r"],
                    n_resamples=BOOTSTRAP_RESAMPLES,
                    seed=BOOTSTRAP_SEED,
                ),
                "S2*_vs_S1": score_and_compare_by_subgroups(
                    preds_sp["S2*"],
                    preds_sp["S1"],
                    n_resamples=BOOTSTRAP_RESAMPLES,
                    seed=BOOTSTRAP_SEED,
                ),
                "S3_vs_S1": score_and_compare_by_subgroups(
                    preds_sp["S3"],
                    preds_sp["S1"],
                    n_resamples=BOOTSTRAP_RESAMPLES,
                    seed=BOOTSTRAP_SEED,
                ),
                "H_vs_S1": score_and_compare_by_subgroups(
                    preds_sp["H"],
                    preds_sp["S1"],
                    n_resamples=BOOTSTRAP_RESAMPLES,
                    seed=BOOTSTRAP_SEED,
                ),
            }
            for var in EXTRA_VARIABLES:
                comparisons_sp[f"S2-{var}_vs_S1"] = score_and_compare_by_subgroups(
                    preds_sp[f"S2-{var}"],
                    preds_sp["S1"],
                    n_resamples=BOOTSTRAP_RESAMPLES,
                    seed=BOOTSTRAP_SEED,
                )

            cp_out[sp] = {
                "metrics": metrics_sp,
                "comparisons": comparisons_sp,
            }
        summary["checkpoints"][str(cp)] = cp_out

    # ------------------------------------------------------------------
    # 3. Information shares across checkpoints
    # ------------------------------------------------------------------
    info_shares: dict[str, Any] = {}
    for sp in ("tuning", "confirmation"):
        overall_share = compute_information_share(
            s0_preds_by_split_cp[sp],
            s1_preds_by_split_cp[sp],
            reference_cp=20,
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
        by_season_share: dict[str, Any] = {}
        ref_df = s0_preds_by_split_cp[sp][20]
        for season in sorted(ref_df["season"].astype(str).unique()):
            s0_sub = {
                cp: df[df["season"].astype(str) == season].reset_index(drop=True)
                for cp, df in s0_preds_by_split_cp[sp].items()
            }
            s1_sub = {
                cp: df[df["season"].astype(str) == season].reset_index(drop=True)
                for cp, df in s1_preds_by_split_cp[sp].items()
            }
            by_season_share[season] = {
                str(cp): v
                for cp, v in compute_information_share(
                    s0_sub,
                    s1_sub,
                    reference_cp=20,
                    n_resamples=BOOTSTRAP_RESAMPLES,
                    seed=BOOTSTRAP_SEED,
                ).items()
            }
        by_lg_share: dict[str, Any] = {}
        for lg in LEAGUE_GROUPS:
            if not (ref_df["league_group"].astype(str) == lg).any():
                continue
            s0_sub = {
                cp: df[df["league_group"].astype(str) == lg].reset_index(drop=True)
                for cp, df in s0_preds_by_split_cp[sp].items()
            }
            s1_sub = {
                cp: df[df["league_group"].astype(str) == lg].reset_index(drop=True)
                for cp, df in s1_preds_by_split_cp[sp].items()
            }
            by_lg_share[lg] = {
                str(cp): v
                for cp, v in compute_information_share(
                    s0_sub,
                    s1_sub,
                    reference_cp=20,
                    n_resamples=BOOTSTRAP_RESAMPLES,
                    seed=BOOTSTRAP_SEED,
                ).items()
            }
        info_shares[sp] = {
            "overall": {str(cp): v for cp, v in overall_share.items()},
            "by_season": by_season_share,
            "by_league_group": by_lg_share,
        }
    summary["information_share"] = info_shares

    # ------------------------------------------------------------------
    # 4. Pre-registered verdicts on confirmation at minute 15 (C1–C4)
    # ------------------------------------------------------------------
    m15_conf = summary["checkpoints"]["15"]["confirmation"]
    claims = {
        "C1": {
            "comparison": "S1 vs. S0 (gold adds information beyond context)",
            "candidate": "S1",
            "baseline": "S0",
            "ll_cand": m15_conf["metrics"]["S1"]["overall"]["log_loss"],
            "ll_base": m15_conf["metrics"]["S0"]["overall"]["log_loss"],
            "ll_gain": m15_conf["comparisons"]["S1_vs_S0"]["overall"]["ll_gain"],
            "ll_diff": m15_conf["comparisons"]["S1_vs_S0"]["overall"]["ll_diff"],
            "brier_gain": m15_conf["comparisons"]["S1_vs_S0"]["overall"]["brier_gain"],
            "cal_intercept": m15_conf["metrics"]["S1"]["overall"]["cal_intercept"],
            "cal_slope": m15_conf["metrics"]["S1"]["overall"]["cal_slope"],
            "verdict": evaluate_verdict(
                m15_conf["comparisons"]["S1_vs_S0"]["overall"]["ll_diff"],
                m15_conf["metrics"]["S1"]["overall"]["cal_slope"],
            ),
        },
        "C2": {
            "comparison": "S2* vs. S1 (chosen extra variables add beyond gold)",
            "candidate": "S2*",
            "baseline": "S1",
            "selected_extra_vars": list(extra_vars),
            "ll_cand": m15_conf["metrics"]["S2*"]["overall"]["log_loss"],
            "ll_base": m15_conf["metrics"]["S1"]["overall"]["log_loss"],
            "ll_gain": m15_conf["comparisons"]["S2*_vs_S1"]["overall"]["ll_gain"],
            "ll_diff": m15_conf["comparisons"]["S2*_vs_S1"]["overall"]["ll_diff"],
            "brier_gain": m15_conf["comparisons"]["S2*_vs_S1"]["overall"]["brier_gain"],
            "cal_intercept": m15_conf["metrics"]["S2*"]["overall"]["cal_intercept"],
            "cal_slope": m15_conf["metrics"]["S2*"]["overall"]["cal_slope"],
            "verdict": evaluate_verdict(
                m15_conf["comparisons"]["S2*_vs_S1"]["overall"]["ll_diff"],
                m15_conf["metrics"]["S2*"]["overall"]["cal_slope"],
                qualified=(len(extra_vars) > 0),
                unqualified_reason="no variable qualified on tuning",
            ),
        },
        "C3": {
            "comparison": "S3 vs. S1 (all variables ridge-penalized add beyond gold)",
            "candidate": "S3",
            "baseline": "S1",
            "lambda_s3": lambda_s3,
            "ll_cand": m15_conf["metrics"]["S3"]["overall"]["log_loss"],
            "ll_base": m15_conf["metrics"]["S1"]["overall"]["log_loss"],
            "ll_gain": m15_conf["comparisons"]["S3_vs_S1"]["overall"]["ll_gain"],
            "ll_diff": m15_conf["comparisons"]["S3_vs_S1"]["overall"]["ll_diff"],
            "brier_gain": m15_conf["comparisons"]["S3_vs_S1"]["overall"]["brier_gain"],
            "cal_intercept": m15_conf["metrics"]["S3"]["overall"]["cal_intercept"],
            "cal_slope": m15_conf["metrics"]["S3"]["overall"]["cal_slope"],
            "verdict": evaluate_verdict(
                m15_conf["comparisons"]["S3_vs_S1"]["overall"]["ll_diff"],
                m15_conf["metrics"]["S3"]["overall"]["cal_slope"],
            ),
        },
        "C4": {
            "comparison": "H vs. S1 (partially pooled league-season gold slopes beat shared slope)",
            "candidate": "H",
            "baseline": "S1",
            "lambda_h": lambda_h,
            "ll_cand": m15_conf["metrics"]["H"]["overall"]["log_loss"],
            "ll_base": m15_conf["metrics"]["S1"]["overall"]["log_loss"],
            "ll_gain": m15_conf["comparisons"]["H_vs_S1"]["overall"]["ll_gain"],
            "ll_diff": m15_conf["comparisons"]["H_vs_S1"]["overall"]["ll_diff"],
            "brier_gain": m15_conf["comparisons"]["H_vs_S1"]["overall"]["brier_gain"],
            "cal_intercept": m15_conf["metrics"]["H"]["overall"]["cal_intercept"],
            "cal_slope": m15_conf["metrics"]["H"]["overall"]["cal_slope"],
            "verdict": evaluate_verdict(
                m15_conf["comparisons"]["H_vs_S1"]["overall"]["ll_diff"],
                m15_conf["metrics"]["H"]["overall"]["cal_slope"],
            ),
        },
    }
    summary["claims_m15_confirmation"] = claims

    print("\n--- Pre-registered Claims at Minute 15 Confirmation (n=588 games) ---")
    for cid, c in claims.items():
        g = c["ll_gain"]
        print(
            f"  {cid} ({c['candidate']} vs {c['baseline']}): "
            f"LL {c['ll_cand']:.4f} vs {c['ll_base']:.4f} | "
            f"gain {g['point_estimate']:+.4f} [{g['ci_low']:+.4f}, {g['ci_high']:+.4f}] | "
            f"cal_slope {c['cal_slope']:.3f} -> VERDICT: {c['verdict']}"
        )

    # ------------------------------------------------------------------
    # 5. Descriptive: H league-season slopes (raw vs. relative) & S3 weights
    # ------------------------------------------------------------------
    print("\n--- Descriptive: League-season gold slopes in H (raw vs. relative, blocks 1–9) ---")
    df15 = feats_by_cp[PRIMARY_CHECKPOINT]
    slopes_raw = estimate_league_season_slopes(
        df15,
        "gold_raw",
        ridge_lambda=lambda_h,
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    slopes_rel = estimate_league_season_slopes(
        df15,
        "gold_rel",
        ridge_lambda=lambda_h,
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    # Also compute descriptive full-dev S3 coefficients at minute 15
    s3_full = ConditionalStateLogisticModel(
        (g_star, *EXTRA_VARIABLES), ridge_lambda=lambda_s3, name="S3_dev"
    ).fit(df15)
    s1_full = ConditionalStateLogisticModel(
        (g_star,), ridge_lambda=0.0, name="S1_dev"
    ).fit(df15)

    summary["descriptive_h_slopes_m15_dev"] = {
        "note": (
            "Fitted on all 1,346 development games (blocks 1–9; vault excluded) "
            f"using the tuning-frozen penalty lambda_H = {lambda_h:g} so all 5 "
            "league-seasons (including LCS_2026 and LEC_2026) appear."
        ),
        "gold_raw": slopes_raw,
        "gold_rel": slopes_rel,
    }
    summary["descriptive_m15_dev_coefficients"] = {
        "n_games": int(len(df15)),
        "s1": {
            "intercept": s1_full.intercept_,
            "context_per_100_elo": s1_full.context_coef_per_100_,
            "coef_std": s1_full.coef_std_,
            "coef_natural": s1_full.coef_natural_,
        },
        "s3": {
            "ridge_lambda": lambda_s3,
            "intercept": s3_full.intercept_,
            "context_per_100_elo": s3_full.context_coef_per_100_,
            "coef_std": s3_full.coef_std_,
            "coef_natural": s3_full.coef_natural_,
        },
    }

    print(
        f"  H-raw (lambda={lambda_h:g}): SD(beta_std)={slopes_raw['spread_std']['sd']:.4f} "
        f"[{slopes_raw['spread_std']['sd_ci_low']:.4f}, {slopes_raw['spread_std']['sd_ci_high']:.4f}], "
        f"CV={slopes_raw['spread_std']['cv']:.4f}, max/min={slopes_raw['spread_std']['max_min_ratio']:.2f}x"
    )
    print(
        f"  H-rel (lambda={lambda_h:g}): SD(beta_std)={slopes_rel['spread_std']['sd']:.4f} "
        f"[{slopes_rel['spread_std']['sd_ci_low']:.4f}, {slopes_rel['spread_std']['sd_ci_high']:.4f}], "
        f"CV={slopes_rel['spread_std']['cv']:.4f}, max/min={slopes_rel['spread_std']['max_min_ratio']:.2f}x"
    )

    # ------------------------------------------------------------------
    # 6. Descriptive: Kill sensitivity check (drop 53 kill-disagreement dev games)
    # ------------------------------------------------------------------
    print("\n--- Descriptive: Kill sensitivity check (excluding 53 kill-disagreement dev games) ---")
    df15_clean = df15[~df15["kill_totals_disagree"]].copy().reset_index(drop=True)
    clean_keys = df15_clean[list(GAME_KEY_COLS)]
    assign_clean = assignment.merge(clean_keys, on=list(GAME_KEY_COLS), how="inner")

    # Rerun C2 and C3 with frozen primary choices
    preds_clean = evaluate_ladder_at_checkpoint(
        df15_clean,
        assign_clean,
        gold_star=g_star,
        extra_vars=extra_vars,
        lambda_s3=lambda_s3,
        lambda_h=lambda_h,
        splits=("tuning", "confirmation"),
    )
    preds_clean_conf = {
        k: v[v["split"] == "confirmation"].copy().reset_index(drop=True)
        for k, v in preds_clean.items()
    }
    c2_clean_comp = score_and_compare_by_subgroups(
        preds_clean_conf["S2*"],
        preds_clean_conf["S1"],
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    c3_clean_comp = score_and_compare_by_subgroups(
        preds_clean_conf["S3"],
        preds_clean_conf["S1"],
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    # Also check whether tuning selection on the clean subset would change (info only)
    tuning_clean = _run_tuning_selection(df15_clean, assign_clean)

    s1_clean_m = score_predictions(preds_clean_conf["S1"])
    s2_clean_m = score_predictions(preds_clean_conf["S2*"])
    s3_clean_m = score_predictions(preds_clean_conf["S3"])

    kill_sens = {
        "note": KILL_DISAGREEMENT_NOTE,
        "n_dev_excluded": int(len(df15) - len(df15_clean)),
        "n_dev_clean": int(len(df15_clean)),
        "n_tuning_clean": int((df15_clean["eval_split"] == "tuning").sum()),
        "n_confirmation_clean": int(len(preds_clean_conf["S1"])),
        "n_confirmation_series_clean": int(preds_clean_conf["S1"]["series_id"].nunique()),
        "metrics_confirmation_clean": {
            "S1": s1_clean_m,
            "S2*": s2_clean_m,
            "S3": s3_clean_m,
        },
        "C2_clean": {
            "comparison": c2_clean_comp,
            "verdict_frozen_choices": evaluate_verdict(
                c2_clean_comp["overall"]["ll_diff"],
                s2_clean_m["cal_slope"],
                qualified=(len(extra_vars) > 0),
                unqualified_reason="no variable qualified on tuning",
            ),
        },
        "C3_clean": {
            "comparison": c3_clean_comp,
            "verdict_frozen_choices": evaluate_verdict(
                c3_clean_comp["overall"]["ll_diff"],
                s3_clean_m["cal_slope"],
            ),
        },
        "tuning_recheck_clean": {
            "gold_star": tuning_clean["gold_choice"]["chosen"],
            "extra_vars": tuning_clean["extra_choice"]["selected"],
            "lambda_s3": tuning_clean["s3_penalty_choice"]["best_lambda"],
            "lambda_h": tuning_clean["h_penalty_choice"]["best_lambda"],
        },
    }
    summary["kill_sensitivity_m15"] = kill_sens
    print(
        f"  Clean confirmation (n={kill_sens['n_confirmation_clean']} games, "
        f"{kill_sens['n_confirmation_series_clean']} series):"
    )
    print(
        f"    C2_clean (S2* vs S1): gain {c2_clean_comp['overall']['ll_gain']['point_estimate']:+.4f} "
        f"[{c2_clean_comp['overall']['ll_gain']['ci_low']:+.4f}, "
        f"{c2_clean_comp['overall']['ll_gain']['ci_high']:+.4f}] -> {kill_sens['C2_clean']['verdict_frozen_choices']}"
    )
    print(
        f"    C3_clean (S3 vs S1):  gain {c3_clean_comp['overall']['ll_gain']['point_estimate']:+.4f} "
        f"[{c3_clean_comp['overall']['ll_gain']['ci_low']:+.4f}, "
        f"{c3_clean_comp['overall']['ll_gain']['ci_high']:+.4f}] -> {kill_sens['C3_clean']['verdict_frozen_choices']}"
    )
    print(
        f"    Clean tuning recheck: g*={kill_sens['tuning_recheck_clean']['gold_star']}, "
        f"extras={kill_sens['tuning_recheck_clean']['extra_vars']}, "
        f"lambda_S3={kill_sens['tuning_recheck_clean']['lambda_s3']:g}"
    )

    out_json = OUTPUT_DIR / "summary.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nSaved {out_json} and predictions_m{{10,15,20}}.parquet in {OUTPUT_DIR}.")


if __name__ == "__main__":
    main()
