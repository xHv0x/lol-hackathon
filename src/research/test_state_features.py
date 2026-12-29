"""Unit tests for src/research/state_features.py on synthetic data only."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.research.state_features import (
    ALL_STATE_VARIABLES,
    CHECKPOINTS,
    DEFAULT_RIDGE_GRID,
    EXTRA_VARIABLES,
    ConditionalStateLogisticModel,
    PartiallyPooledSlopeModel,
    assert_identical_game_sets,
    build_checkpoint_features,
    calibration_bin_table,
    choose_gold_representation,
    compare_predictions_paired,
    compute_information_share,
    estimate_league_season_slopes,
    evaluate_ladder_at_checkpoint,
    evaluate_verdict,
    load_development_tables,
    plot_league_season_slopes_raw_vs_rel,
    plot_s1_calibration,
    plot_scorecard_gains,
    score_and_compare_by_subgroups,
    score_predictions,
    select_best_penalty,
    select_extra_variables,
)


def _make_synthetic_dataset(
    n_series: int = 36,
    *,
    include_vault: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build deterministic synthetic games, splits, state_grid, and objectives."""
    rng = np.random.default_rng(20261228)
    game_rows = []
    split_rows = []
    sg_rows = []
    obj_rows = []

    ev_counter = 0

    for s_idx in range(n_series):
        sid = f"S{s_idx:03d}"
        is_vault = include_vault and (s_idx >= n_series - 4)
        if is_vault:
            block = np.nan
            eval_split = "vault"
            season = "2026"
            lg = "LEC"
        else:
            block = (s_idx % 9) + 1
            if block <= 2:
                eval_split = "train_only"
            elif block <= 5:
                eval_split = "tuning"
            else:
                eval_split = "confirmation"
            if block <= 6:
                season = "2025"
                lg = ("LCK", "LEC", "LTA")[s_idx % 3]
            elif block == 7:
                season = "2025" if s_idx % 2 == 0 else "2026"
                lg = "LCK" if season == "2025" else "LEC"
            else:
                season = "2026"
                lg = "LCS" if s_idx % 2 == 0 else "LEC"

        ls = f"{lg}_{season}"
        elo_series = float(rng.normal(0.0, 90.0))
        date_str = f"{season}-{(block if not is_vault else 9):02d}-{(s_idx % 20) + 1:02d}"

        for g_num in (1, 2):
            gid = f"G{s_idx:03d}_{g_num}"
            blue_tid = f"T_{lg}_{s_idx % 4}_A" if g_num == 1 else f"T_{lg}_{s_idx % 4}_B"
            red_tid = f"T_{lg}_{s_idx % 4}_B" if g_num == 1 else f"T_{lg}_{s_idx % 4}_A"
            elo_diff = elo_series if g_num == 1 else -elo_series

            # True latent lead grows from min 10 -> 15 -> 20
            g10 = 0.005 * elo_diff + float(rng.normal(0.0, 1.0))
            g15 = 1.4 * g10 + float(rng.normal(0.0, 1.2))
            g20 = 1.3 * g15 + float(rng.normal(0.0, 1.5))

            # League-season heterogeneous gold slope (LCK steeper than LEC)
            slope_mult = 1.2 if lg == "LCK" else (0.75 if lg == "LEC" else 1.0)
            dragon_diff_15 = int(np.clip(round(0.35 * g15 + rng.normal(0.0, 0.8)), -2, 2))
            logit = 0.005 * elo_diff + (0.65 * slope_mult) * g15 + 0.35 * dragon_diff_15
            p_win = 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))
            blue_won = 1.0 if rng.random() < p_win else 0.0
            winner_tid = blue_tid if blue_won == 1.0 else red_tid

            game_rows.append(
                {
                    "series_id": sid,
                    "session": "1",
                    "game_id": gid,
                    "blue_team_id": blue_tid,
                    "red_team_id": red_tid,
                    "winner_team_id": winner_tid,
                    "analysis_eligible": True,
                    "league_group": lg,
                    "season": season,
                    "league_season": ls,
                    "series_start_date": date_str,
                    "eval_split": eval_split,
                    "block": block,
                    "lineup_elo_blue": 1500.0 + 0.5 * elo_diff,
                    "lineup_elo_red": 1500.0 - 0.5 * elo_diff,
                    "lineup_elo_diff": elo_diff,
                    "blue_won": blue_won,
                    "kill_totals_disagree": (s_idx % 9 == 0 and g_num == 1),
                }
            )
            split_rows.append(
                {
                    "series_id": sid,
                    "session": "1",
                    "game_id": gid,
                    "league_group": lg,
                    "series_start_date": date_str,
                    "split": eval_split,
                    "block": block,
                }
            )

            tempo = 1.0 if season == "2025" else 1.07
            for minute, g_k in ((10, g10), (15, g15), (20, g20)):
                total_g = (10000.0 + 2600.0 * minute) * tempo
                diff_g = g_k * 1000.0
                gb = round(0.5 * total_g + 0.5 * diff_g)
                gr = round(0.5 * total_g - 0.5 * diff_g)
                xp_diff = round(0.75 * diff_g + rng.normal(0.0, 300.0))
                tw_diff = int(round(max(0, minute - 9) * g_k / 8.0))
                st_diff = tw_diff
                k_diff = int(round(1.5 * g_k + rng.normal(0.0, 1.0)))

                for side, tid, gv, xv, tv, sv, kv in (
                    ("blue", blue_tid, gb, 20000 + xp_diff // 2, max(0, 2 + tw_diff), max(0, 2 + st_diff), max(0, 6 + k_diff)),
                    ("red", red_tid, gr, 20000 - xp_diff // 2, max(0, 2 - tw_diff), max(0, 2 - st_diff), max(0, 6 - k_diff)),
                ):
                    sg_rows.append(
                        {
                            "series_id": sid,
                            "session": "1",
                            "game_id": gid,
                            "team_id": tid,
                            "minute": minute,
                            "side": side,
                            "gold": gv,
                            "xp": xv,
                            "towers": tv,
                            "structures_destroyed": sv,
                            "kills": kv,
                        }
                    )

            # Objective events: dragons (with duplicate generic Dragon row!), kills, grubs, herald (only after min 14)
            n_b_drake = max(0, dragon_diff_15)
            n_r_drake = max(0, -dragon_diff_15)
            for idx_d in range(n_b_drake):
                clk = 420 + idx_d * 300
                for sub in ("InfernalDrake", "Dragon"):
                    ev_counter += 1
                    obj_rows.append(
                        {
                            "series_id": sid,
                            "session": "1",
                            "game_id": gid,
                            "event_id": f"E{ev_counter}",
                            "effective_clock_seconds": clk,
                            "team_id": blue_tid,
                            "type": "dragon",
                            "subtype": sub,
                        }
                    )
            for idx_d in range(n_r_drake):
                clk = 450 + idx_d * 300
                for sub in ("OceanDrake", "Dragon"):
                    ev_counter += 1
                    obj_rows.append(
                        {
                            "series_id": sid,
                            "session": "1",
                            "game_id": gid,
                            "event_id": f"E{ev_counter}",
                            "effective_clock_seconds": clk,
                            "team_id": red_tid,
                            "type": "dragon",
                            "subtype": sub,
                        }
                    )
            # Recent kill around minute 14
            ev_counter += 1
            obj_rows.append(
                {
                    "series_id": sid,
                    "session": "1",
                    "game_id": gid,
                    "event_id": f"E{ev_counter}",
                    "effective_clock_seconds": 840,
                    "team_id": blue_tid if g15 >= 0 else red_tid,
                    "type": "kill",
                    "subtype": None,
                }
            )
            # Grubs at minute 8
            ev_counter += 1
            obj_rows.append(
                {
                    "series_id": sid,
                    "session": "1",
                    "game_id": gid,
                    "event_id": f"E{ev_counter}",
                    "effective_clock_seconds": 480,
                    "team_id": blue_tid if g10 >= 0 else red_tid,
                    "type": "void_grub",
                    "subtype": "VoidGrub",
                }
            )
            # Herald ONLY at minute 16 (so heralds is identically 0 at minute 10 and 15!)
            ev_counter += 1
            obj_rows.append(
                {
                    "series_id": sid,
                    "session": "1",
                    "game_id": gid,
                    "event_id": f"E{ev_counter}",
                    "effective_clock_seconds": 960,
                    "team_id": blue_tid if g20 >= 0 else red_tid,
                    "type": "herald",
                    "subtype": "RiftHerald",
                }
            )

    return (
        pd.DataFrame(game_rows),
        pd.DataFrame(split_rows),
        pd.DataFrame(sg_rows),
        pd.DataFrame(obj_rows),
    )


def test_checkpoint_features_dragon_exclusion_and_recent_kill_window():
    """Exact verification of all 10 variables, generic Dragon exclusion, and (t-3, t] window."""
    games = pd.DataFrame(
        [
            {
                "series_id": "S1",
                "session": "1",
                "game_id": "G1",
                "blue_team_id": "BLUE",
                "red_team_id": "RED",
                "eval_split": "tuning",
                "block": 3,
                "lineup_elo_diff": 40.0,
                "blue_won": 1.0,
            },
            {
                "series_id": "S1",
                "session": "1",
                "game_id": "G2_ZERO_OBJ",
                "blue_team_id": "RED",
                "red_team_id": "BLUE",
                "eval_split": "tuning",
                "block": 3,
                "lineup_elo_diff": -40.0,
                "blue_won": 0.0,
            },
        ]
    )

    state_grid = pd.DataFrame(
        [
            # G1 at minute 15
            {"series_id": "S1", "session": "1", "game_id": "G1", "team_id": "BLUE", "minute": 15, "side": "blue", "gold": 27500, "xp": 23000, "towers": 3, "structures_destroyed": 4, "kills": 9},
            {"series_id": "S1", "session": "1", "game_id": "G1", "team_id": "RED", "minute": 15, "side": "red", "gold": 22500, "xp": 20500, "towers": 1, "structures_destroyed": 1, "kills": 4},
            # G2 at minute 15 (no objectives at all -> all objective features must be 0.0)
            {"series_id": "S1", "session": "1", "game_id": "G2_ZERO_OBJ", "team_id": "RED", "minute": 15, "side": "blue", "gold": 24000, "xp": 21000, "towers": 0, "structures_destroyed": 0, "kills": 2},
            {"series_id": "S1", "session": "1", "game_id": "G2_ZERO_OBJ", "team_id": "BLUE", "minute": 15, "side": "red", "gold": 26000, "xp": 22000, "towers": 1, "structures_destroyed": 2, "kills": 5},
        ]
    )

    objectives = pd.DataFrame(
        [
            # Kills for G1 around (12*60=720, 15*60=900]:
            {"series_id": "S1", "session": "1", "game_id": "G1", "event_id": "k1", "effective_clock_seconds": 720, "team_id": "BLUE", "type": "kill", "subtype": None},  # EXCLUDED (left boundary open)
            {"series_id": "S1", "session": "1", "game_id": "G1", "event_id": "k2", "effective_clock_seconds": 721, "team_id": "BLUE", "type": "kill", "subtype": None},  # INCLUDED (+1)
            {"series_id": "S1", "session": "1", "game_id": "G1", "event_id": "k3", "effective_clock_seconds": 899, "team_id": "BLUE", "type": "kill", "subtype": None},  # INCLUDED (+1)
            {"series_id": "S1", "session": "1", "game_id": "G1", "event_id": "k4", "effective_clock_seconds": 900, "team_id": "RED", "type": "kill", "subtype": None},   # INCLUDED (right boundary closed, -1)
            {"series_id": "S1", "session": "1", "game_id": "G1", "event_id": "k5", "effective_clock_seconds": 901, "team_id": "RED", "type": "kill", "subtype": None},   # EXCLUDED (> 900)
            # Dragons for G1: generic "Dragon" rows MUST be excluded; > 900 excluded
            {"series_id": "S1", "session": "1", "game_id": "G1", "event_id": "d1", "effective_clock_seconds": 360, "team_id": "BLUE", "type": "dragon", "subtype": "InfernalDrake"},  # +1
            {"series_id": "S1", "session": "1", "game_id": "G1", "event_id": "d1_dup", "effective_clock_seconds": 360, "team_id": "BLUE", "type": "dragon", "subtype": "Dragon"},     # EXCLUDED
            {"series_id": "S1", "session": "1", "game_id": "G1", "event_id": "d2", "effective_clock_seconds": 700, "team_id": "BLUE", "type": "dragon", "subtype": "OceanDrake"},     # +1
            {"series_id": "S1", "session": "1", "game_id": "G1", "event_id": "d2_dup", "effective_clock_seconds": 700, "team_id": "BLUE", "type": "dragon", "subtype": "Dragon"},     # EXCLUDED
            {"series_id": "S1", "session": "1", "game_id": "G1", "event_id": "d3", "effective_clock_seconds": 900, "team_id": "RED", "type": "dragon", "subtype": "MountainDrake"},   # -1 (at boundary)
            {"series_id": "S1", "session": "1", "game_id": "G1", "event_id": "d4", "effective_clock_seconds": 1000, "team_id": "RED", "type": "dragon", "subtype": "CloudDrake"},     # EXCLUDED (> 900)
            # Grubs for G1: 3 blue, 1 red by 900s -> +2
            {"series_id": "S1", "session": "1", "game_id": "G1", "event_id": "g1", "effective_clock_seconds": 380, "team_id": "BLUE", "type": "void_grub", "subtype": "VoidGrub"},
            {"series_id": "S1", "session": "1", "game_id": "G1", "event_id": "g2", "effective_clock_seconds": 385, "team_id": "BLUE", "type": "void_grub", "subtype": "VoidGrub"},
            {"series_id": "S1", "session": "1", "game_id": "G1", "event_id": "g3", "effective_clock_seconds": 390, "team_id": "BLUE", "type": "void_grub", "subtype": "VoidGrub"},
            {"series_id": "S1", "session": "1", "game_id": "G1", "event_id": "g4", "effective_clock_seconds": 650, "team_id": "RED", "type": "void_grub", "subtype": "VoidGrub"},
            # Herald for G1: 1 red at 900s -> -1
            {"series_id": "S1", "session": "1", "game_id": "G1", "event_id": "h1", "effective_clock_seconds": 900, "team_id": "RED", "type": "herald", "subtype": "RiftHerald"},
        ]
    )

    feats = build_checkpoint_features(games, state_grid, objectives, checkpoints=[15]).set_index("game_id")

    # G1 checks
    assert feats.loc["G1", "gold_raw"] == pytest.approx(5.0)               # (27500 - 22500) / 1000
    assert feats.loc["G1", "gold_rel"] == pytest.approx(10.0)              # 100 * 5000 / 50000 = 10%
    assert feats.loc["G1", "xp"] == pytest.approx(2.5)                     # (23000 - 20500) / 1000
    assert feats.loc["G1", "towers"] == pytest.approx(2.0)                 # 3 - 1
    assert feats.loc["G1", "structures"] == pytest.approx(3.0)             # 4 - 1
    assert feats.loc["G1", "kills"] == pytest.approx(5.0)                  # 9 - 4
    assert feats.loc["G1", "kills_recent"] == pytest.approx(1.0)           # +1 +1 -1 = +1 (720 and 901 excluded)
    assert feats.loc["G1", "dragons"] == pytest.approx(1.0)                # +1 +1 -1 = +1 (generic Dragon excluded)
    assert feats.loc["G1", "grubs"] == pytest.approx(2.0)                  # 3 - 1
    assert feats.loc["G1", "heralds"] == pytest.approx(-1.0)               # 0 - 1

    # G2 (no objectives) checks
    assert feats.loc["G2_ZERO_OBJ", "gold_raw"] == pytest.approx(-2.0)
    assert feats.loc["G2_ZERO_OBJ", "gold_rel"] == pytest.approx(-4.0)
    for col in ("kills_recent", "dragons", "grubs", "heralds"):
        assert feats.loc["G2_ZERO_OBJ", col] == pytest.approx(0.0)


def test_blue_minus_red_sign_antisymmetry():
    """Swapping blue and red teams flips the sign of every state variable."""
    games, _, sg, obj = _make_synthetic_dataset(n_series=6, include_vault=False)
    feats_orig = build_checkpoint_features(games, sg, obj, checkpoints=CHECKPOINTS)

    # Swap blue and red everywhere
    games_swapped = games.copy()
    games_swapped["blue_team_id"] = games["red_team_id"]
    games_swapped["red_team_id"] = games["blue_team_id"]
    sg_swapped = sg.copy()
    sg_swapped["side"] = np.where(sg["side"] == "blue", "red", "blue")

    feats_swap = build_checkpoint_features(games_swapped, sg_swapped, obj, checkpoints=CHECKPOINTS)

    for col in ALL_STATE_VARIABLES:
        np.testing.assert_allclose(
            feats_swap[col].to_numpy(),
            -feats_orig[col].to_numpy(),
            atol=1e-12,
        )


def test_identical_game_sets_across_ladder_including_zero_variance_column():
    """All ladder models cover identical games, even when heralds == 0 at minute 10."""
    games, assignment, sg, obj = _make_synthetic_dataset(n_series=36, include_vault=False)
    feats = build_checkpoint_features(games, sg, obj, checkpoints=CHECKPOINTS)

    for cp in CHECKPOINTS:
        df_cp = feats[feats["minute"] == cp].copy().reset_index(drop=True)
        # Verify heralds is identically 0 at minute 10 and 15 in our synthetic fixture
        if cp in (10, 15):
            assert float(df_cp["heralds"].std()) == 0.0

        preds = evaluate_ladder_at_checkpoint(
            df_cp,
            assignment,
            gold_star="gold_raw",
            extra_vars=("dragons",),
            lambda_s3=10.0,
            lambda_h=10.0,
            splits=("tuning", "confirmation"),
        )
        assert_identical_game_sets(preds)
        expected_models = {
            "S0",
            "S1r",
            "S1q",
            "S1",
            "S2*",
            "S3",
            "H",
            *(f"S2-{v}" for v in EXTRA_VARIABLES),
        }
        assert set(preds.keys()) == expected_models
        # At minute 10 (where heralds is identically 0), S2-heralds must match S1!
        if cp == 10:
            np.testing.assert_allclose(
                preds["S2-heralds"]["prediction"].to_numpy(),
                preds["S1"]["prediction"].to_numpy(),
                atol=1e-7,
            )


def test_choice_rules_gold_extra_penalty_and_verdict():
    """Verify exact pre-registered choice rules for g*, S2*, ridge penalties, and verdicts."""
    # 1. Gold representation tie-breaking (< 0.0005 -> gold_raw)
    c_tie = choose_gold_representation(0.5500, 0.5496, tie_tolerance=0.0005)
    assert c_tie["chosen"] == "gold_raw"
    assert c_tie["within_tie_tolerance"] is True

    c_rel = choose_gold_representation(0.5500, 0.5494, tie_tolerance=0.0005)
    assert c_rel["chosen"] == "gold_rel"
    assert c_rel["within_tie_tolerance"] is False

    c_raw = choose_gold_representation(0.5490, 0.5502, tie_tolerance=0.0005)
    assert c_raw["chosen"] == "gold_raw"

    # 2. Extra variable selection
    # Case A: none qualifies (< 0.0010)
    res_none = select_extra_variables(
        0.5500,
        {"xp": 0.5495, "dragons": 0.5492, "towers": 0.5510},
        lambda cols: 0.5500,
    )
    assert res_none["selected"] == []
    assert res_none["s2_star_ll"] == pytest.approx(0.5500)

    # Case B: 3 qualify marginally, 2nd ranked is redundant incrementally, 3rd adds >= 0.0010
    s2_lls = {
        "towers": 0.5460,      # gain 0.0040 (rank 1)
        "structures": 0.5465,  # gain 0.0035 (rank 2, collinear with towers!)
        "dragons": 0.5475,     # gain 0.0025 (rank 3, independent)
        "xp": 0.5495,          # gain 0.0005 (< 0.0010)
    }

    def fake_subset_ll(cols: list[str]) -> float:
        key = tuple(cols)
        if key == ("towers", "structures"):
            return 0.5456  # incremental gain 0.0004 < 0.0010 -> REJECTED
        if key == ("towers", "dragons"):
            return 0.5442  # incremental gain 0.0018 >= 0.0010 -> ACCEPTED
        raise AssertionError(f"Unexpected subset queried: {cols}")

    res_two = select_extra_variables(0.5500, s2_lls, fake_subset_ll)
    assert res_two["selected"] == ["towers", "dragons"]
    assert res_two["s2_star_ll"] == pytest.approx(0.5442)
    assert len(res_two["steps"]) == 3
    assert [s["accepted"] for s in res_two["steps"]] == [True, False, True]

    # Case C: cap at max_vars=2 even if 3rd would qualify
    res_cap = select_extra_variables(
        0.5500,
        {"a": 0.5450, "b": 0.5460, "c": 0.5470},
        lambda cols: 0.5450 - 0.0020 * (len(cols) - 1),
        max_vars=2,
    )
    assert res_cap["selected"] == ["a", "b"]

    # 3. Penalty selection (lowest LL; tie breaks toward larger lambda)
    pen = select_best_penalty({1.0: 0.5400, 10.0: 0.5380, 100.0: 0.5380})
    assert pen["best_lambda"] == 100.0

    # 4. Verdict evaluation (PROTOCOL §5/§7)
    assert evaluate_verdict({"ci_high": -0.01}, 0.95) == "supported"
    assert evaluate_verdict({"ci_high": -0.01}, 0.72) == "inconclusive"
    assert evaluate_verdict({"ci_high": -0.01}, 1.25) == "inconclusive"
    assert evaluate_verdict({"ci_high": 0.002}, 1.00) == "not supported"
    assert (
        evaluate_verdict({"ci_high": 0.0}, 1.0, qualified=False)
        == "not supported (no variable qualified on tuning)"
    )


def test_vault_rows_strictly_rejected_and_never_loaded(tmp_path: Path):
    """Vault rows raise ValueError in feature/ladder/slope functions and are excluded by loader."""
    games_with_vault, splits_with_vault, sg, obj = _make_synthetic_dataset(
        n_series=16, include_vault=True
    )
    assert (games_with_vault["eval_split"] == "vault").any()

    # 1. Direct functions must refuse vault rows
    with pytest.raises(ValueError, match="Vault games"):
        build_checkpoint_features(games_with_vault, sg, obj, checkpoints=[15])

    with pytest.raises(ValueError, match="Vault games"):
        evaluate_ladder_at_checkpoint(
            games_with_vault,
            splits_with_vault,
            gold_star="gold_raw",
            extra_vars=(),
            lambda_s3=10.0,
            lambda_h=10.0,
        )

    with pytest.raises(ValueError, match="Vault games"):
        estimate_league_season_slopes(games_with_vault, "gold_raw", 10.0, n_resamples=20)

    # 2. load_development_tables drops vault games before touching winner_team_id
    derived = tmp_path / "derived"
    (derived / "research" / "splits").mkdir(parents=True)
    (derived / "research" / "A5").mkdir(parents=True)

    # Corrupt vault winner_team_id to None to prove vault outcomes are never touched/validated
    g_write = games_with_vault[
        [
            "series_id",
            "session",
            "game_id",
            "blue_team_id",
            "red_team_id",
            "winner_team_id",
            "analysis_eligible",
            "season",
        ]
    ].copy()
    g_write["split"] = "Spring"
    g_write.loc[games_with_vault["eval_split"] == "vault", "winner_team_id"] = None
    g_write.to_parquet(derived / "games.parquet", index=False)
    splits_with_vault.to_parquet(
        derived / "research" / "splits" / "assignment.parquet", index=False
    )
    games_with_vault[
        ["series_id", "session", "game_id", "lineup_elo_blue", "lineup_elo_red", "lineup_elo_diff"]
    ].to_parquet(derived / "research" / "A5" / "ratings_asof.parquet", index=False)
    qf = games_with_vault[["series_id", "session", "game_id"]].copy()
    qf["draft_eligible"] = True
    qf["player_kill_sum_matches_team"] = ~games_with_vault["kill_totals_disagree"]
    qf["kill_events_match_final_team_kills"] = True
    qf.to_parquet(derived / "quality_flags.parquet", index=False)
    sg.to_parquet(derived / "state_grid.parquet", index=False)
    obj.to_parquet(derived / "objectives.parquet", index=False)

    loaded = load_development_tables(derived_dir=derived)
    assert (loaded["games"]["eval_split"] != "vault").all()
    assert (loaded["assignment"]["split"] != "vault").all()
    n_expected_dev = int((splits_with_vault["split"] != "vault").sum())
    assert len(loaded["games"]) == n_expected_dev
    assert loaded["games"]["blue_won"].isna().sum() == 0


def test_partially_pooled_model_h_properties_and_plots():
    """Verify H zero-sum deltas, shrinkage to S1, unseen group fallback, info share, and plots."""
    games, assignment, sg, obj = _make_synthetic_dataset(n_series=36, include_vault=False)
    feats = build_checkpoint_features(games, sg, obj, checkpoints=CHECKPOINTS)
    df15 = feats[feats["minute"] == 15].copy().reset_index(drop=True)

    # KKT zero-sum property of deltas
    h_mod = PartiallyPooledSlopeModel("gold_raw", ridge_lambda=10.0).fit(df15)
    assert sum(h_mod.deltas_std_.values()) == pytest.approx(0.0, abs=1e-6)

    # Very large ridge_lambda shrinks H to S1
    h_heavy = PartiallyPooledSlopeModel("gold_raw", ridge_lambda=1e7).fit(df15)
    s1_mod = ConditionalStateLogisticModel(("gold_raw",), ridge_lambda=0.0).fit(df15)
    np.testing.assert_allclose(
        h_heavy.predict(df15), s1_mod.predict(df15), atol=1e-4
    )

    # Unseen league_season receives exact shared slope (delta = 0)
    train_2025 = df15[df15["season"] == "2025"].copy()
    test_unseen = df15[df15["league_season"] == "LCS_2026"].copy()
    assert not test_unseen.empty
    h_2025 = PartiallyPooledSlopeModel("gold_raw", ridge_lambda=10.0).fit(train_2025)
    assert "LCS_2026" not in h_2025.groups_
    preds_unseen = h_2025.predict(test_unseen)
    eta_expected = (
        h_2025.intercept_
        + h_2025.context_coef_per_100_ * (test_unseen["lineup_elo_diff"].to_numpy() / 100.0)
        + h_2025.shared_slope_std_ * (test_unseen["gold_raw"].to_numpy() / h_2025.gold_sd_)
    )
    np.testing.assert_allclose(
        preds_unseen, 1.0 / (1.0 + np.exp(-eta_expected)), atol=1e-12
    )

    # Information share across checkpoints + plotting helpers smoke test
    s0_by_cp = {}
    s1_by_cp = {}
    summary_stub: dict = {"checkpoints": {}}
    for cp in CHECKPOINTS:
        dcp = feats[feats["minute"] == cp].copy().reset_index(drop=True)
        preds = evaluate_ladder_at_checkpoint(
            dcp,
            assignment,
            gold_star="gold_raw",
            extra_vars=("dragons",),
            lambda_s3=10.0,
            lambda_h=10.0,
            splits=("confirmation",),
        )
        s0_by_cp[cp] = preds["S0"]
        s1_by_cp[cp] = preds["S1"]
        comps = {
            "S1_vs_S0": score_and_compare_by_subgroups(preds["S1"], preds["S0"], n_resamples=50),
            "S1q_vs_S1r": score_and_compare_by_subgroups(preds["S1q"], preds["S1r"], n_resamples=50),
            "S2*_vs_S1": score_and_compare_by_subgroups(preds["S2*"], preds["S1"], n_resamples=50),
            "S3_vs_S1": score_and_compare_by_subgroups(preds["S3"], preds["S1"], n_resamples=50),
            "H_vs_S1": score_and_compare_by_subgroups(preds["H"], preds["S1"], n_resamples=50),
            **{
                f"S2-{v}_vs_S1": score_and_compare_by_subgroups(
                    preds[f"S2-{v}"], preds["S1"], n_resamples=50
                )
                for v in EXTRA_VARIABLES
            },
        }
        summary_stub["checkpoints"][str(cp)] = {
            "confirmation": {
                "metrics": {"S1": {"overall": score_predictions(preds["S1"])}},
                "comparisons": comps,
            }
        }

    info = compute_information_share(s0_by_cp, s1_by_cp, reference_cp=20, n_resamples=100)
    assert info[20]["info_share"] == pytest.approx(1.0)
    assert info[10]["info_share"] is not None
    assert info[15]["info_share"] is not None

    cal_tbl = calibration_bin_table(s1_by_cp[15], n_bins=5, n_resamples=50)
    assert cal_tbl["n_games"].sum() == len(s1_by_cp[15])

    slope_raw = estimate_league_season_slopes(df15, "gold_raw", 10.0, n_resamples=40)
    slope_rel = estimate_league_season_slopes(df15, "gold_rel", 10.0, n_resamples=40)
    assert len(slope_raw["groups"]) == df15["league_season"].nunique()
    assert slope_raw["spread_std"]["sd"] >= 0.0

    # Smoke-test all 3 plots
    fig1, _ = plot_scorecard_gains(summary_stub)
    fig2, _ = plot_s1_calibration(s1_by_cp[15], n_bins=5)
    fig3, _ = plot_league_season_slopes_raw_vs_rel(slope_raw, slope_rel)
    for fig in (fig1, fig2, fig3):
        plt.close(fig)
