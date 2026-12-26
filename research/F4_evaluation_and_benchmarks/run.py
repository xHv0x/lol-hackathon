"""F4 runner: evaluate the three benchmarks on tuning and confirmation folds.

Never scores vault games (PROTOCOL.md §3). Writes game-level predictions and
an aggregate summary JSON to ``derived/research/F4/`` (git-ignored) and prints
the aggregate tables for ``research/F4_evaluation_and_benchmarks/RESULT.md``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import pricing_v0
from src.research.benchmarks import (
    BlueSideRateModel,
    ConstantHalfModel,
    V0RetrainedModel,
    evaluate_model_on_folds,
    load_draft_universe_games,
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
from src.research.splits import (
    DEFAULT_ASSIGNMENT_PATH,
    LEAGUE_GROUPS,
    load_splits,
)

OUTPUT_DIR = ROOT / "derived" / "research" / "F4"
BOOTSTRAP_SEED = DEFAULT_BOOTSTRAP_SEED
BOOTSTRAP_RESAMPLES = DEFAULT_BOOTSTRAP_RESAMPLES


def _score_subset(df: pd.DataFrame) -> dict[str, Any]:
    y = df["outcome"].to_numpy(dtype=float)
    p = df["prediction"].to_numpy(dtype=float)
    cal = calibration_intercept_slope(y, p)
    return {
        "n_games": int(len(df)),
        "n_series": int(df["series_id"].nunique()),
        "blue_win_rate": float(y.mean()),
        "mean_pred": float(p.mean()),
        "log_loss": log_loss(y, p),
        "brier": brier_score(y, p),
        "cal_intercept": None if math.isnan(cal["intercept"]) else cal["intercept"],
        "cal_slope": None if math.isnan(cal["slope"]) else cal["slope"],
    }


def _fmt_opt(val: float | None, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "n/a"
    return f"{val:.{digits}f}"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    assignment = load_splits(ROOT / DEFAULT_ASSIGNMENT_PATH)
    draft_games = load_draft_universe_games(ROOT / "derived")
    pick_rows = pricing_v0.load_pick_rows(ROOT / "derived")

    models: dict[str, Any] = {
        "constant_50": ConstantHalfModel,
        "blue_side_rate": BlueSideRateModel,
        "v0_retrained": lambda: V0RetrainedModel(pick_rows=pick_rows),
    }

    predictions: dict[str, pd.DataFrame] = {}
    for name, factory in models.items():
        preds = evaluate_model_on_folds(
            factory,
            draft_games,
            assignment,
            splits=("tuning", "confirmation"),
        )
        assert (preds["split"] != "vault").all(), "Vault game leaked into predictions!"
        predictions[name] = preds
        preds.to_parquet(OUTPUT_DIR / f"predictions_{name}.parquet", index=False)

    # Verify identical game alignment across all three models
    base_keys = predictions["constant_50"][["series_id", "session", "game_id", "block", "split"]]
    for name, df in predictions.items():
        assert df[["series_id", "session", "game_id", "block", "split"]].equals(base_keys), (
            f"Prediction keys misaligned for {name}"
        )

    summary: dict[str, Any] = {
        "universe": "Draft (draft_eligible == True)",
        "vault_scored": False,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "pooled": {},
        "by_league_group": {},
        "by_league_group_season": {},
        "bootstrap_v0_vs_blue_side": {},
    }

    print("=== F4 Benchmark Evaluation (Draft universe; vault NOT scored) ===")
    for split in ("tuning", "confirmation"):
        summary["pooled"][split] = {}
        summary["by_league_group"][split] = {}
        summary["by_league_group_season"][split] = {}

        print(f"\n--- {split.upper()} FOLDS (pooled) ---")
        for name in models:
            sub = predictions[name][predictions[name]["split"] == split]
            m = _score_subset(sub)
            summary["pooled"][split][name] = m
            print(
                f"  {name:16s} | n={m['n_games']:3d} games ({m['n_series']:3d} series) "
                f"| log_loss={m['log_loss']:.4f} | brier={m['brier']:.4f} "
                f"| cal_int={_fmt_opt(m['cal_intercept'])} | cal_slope={_fmt_opt(m['cal_slope'])}"
            )

        print(f"\n--- {split.upper()} FOLDS (by league group) ---")
        for lg in LEAGUE_GROUPS:
            sub_ref = predictions["constant_50"]
            lg_mask = (sub_ref["split"] == split) & (sub_ref["league_group"] == lg)
            if not lg_mask.any():
                continue
            summary["by_league_group"][split][lg] = {}
            for name in models:
                sub = predictions[name].loc[lg_mask]
                m = _score_subset(sub)
                summary["by_league_group"][split][lg][name] = m
                print(
                    f"  {lg:3s} | {name:16s} | n={m['n_games']:3d} games ({m['n_series']:3d} series) "
                    f"| log_loss={m['log_loss']:.4f} | brier={m['brier']:.4f}"
                )

        print(f"\n--- {split.upper()} FOLDS (by league group & season) ---")
        sub_ref = predictions["constant_50"]
        split_ref = sub_ref[sub_ref["split"] == split]
        for (lg, season), _ in split_ref.groupby(["league_group", "season"], sort=True):
            key = f"{lg}_{season}"
            mask = (
                (sub_ref["split"] == split)
                & (sub_ref["league_group"] == lg)
                & (sub_ref["season"] == season)
            )
            summary["by_league_group_season"][split][key] = {}
            for name in models:
                sub = predictions[name].loc[mask]
                m = _score_subset(sub)
                summary["by_league_group_season"][split][key][name] = m
                print(
                    f"  {lg:3s} {season} | {name:16s} | n={m['n_games']:3d} games ({m['n_series']:3d} series) "
                    f"| log_loss={m['log_loss']:.4f} | brier={m['brier']:.4f}"
                )

        # Paired series bootstrap: v0_retrained minus blue_side_rate (negative = v0 better)
        v0_sub = predictions["v0_retrained"][predictions["v0_retrained"]["split"] == split]
        bs_sub = predictions["blue_side_rate"][predictions["blue_side_rate"]["split"] == split]
        ll_boot = paired_series_bootstrap(
            v0_sub["series_id"],
            per_game_log_loss(v0_sub["outcome"], v0_sub["prediction"]),
            per_game_log_loss(bs_sub["outcome"], bs_sub["prediction"]),
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
        br_boot = paired_series_bootstrap(
            v0_sub["series_id"],
            per_game_brier_score(v0_sub["outcome"], v0_sub["prediction"]),
            per_game_brier_score(bs_sub["outcome"], bs_sub["prediction"]),
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
        summary["bootstrap_v0_vs_blue_side"][split] = {
            "log_loss": ll_boot,
            "brier": br_boot,
        }
        print(
            f"\n--- {split.upper()} BOOTSTRAP: v0_retrained - blue_side_rate "
            f"(negative = v0 better; {BOOTSTRAP_RESAMPLES} series resamples, seed={BOOTSTRAP_SEED}) ---"
        )
        print(
            f"  log_loss diff: {ll_boot['point_estimate']:+.4f} "
            f"[{ll_boot['ci_low']:+.4f}, {ll_boot['ci_high']:+.4f}] "
            f"(n={ll_boot['n_games']} games, {ll_boot['n_series']} series)"
        )
        print(
            f"  brier    diff: {br_boot['point_estimate']:+.4f} "
            f"[{br_boot['ci_low']:+.4f}, {br_boot['ci_high']:+.4f}] "
            f"(n={br_boot['n_games']} games, {br_boot['n_series']} series)"
        )

    out_json = OUTPUT_DIR / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved predictions and summary to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
