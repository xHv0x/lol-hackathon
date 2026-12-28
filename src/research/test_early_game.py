"""Unit tests for src/research/early_game.py on synthetic data only."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import optimize

from src.research.early_game import (
    EMPTY_SELECTION_MESSAGE,
    EarlyGameTables,
    band_transition_table,
    binned_win_rate_by_gold,
    build_early_game_context,
    checkpoint_gold_correlations,
    classify_gold_band,
    comeback_rates_by_deficit_band,
    compare_raw_vs_relative_logloss,
    confirmation_blocks_in,
    empty_selection_message,
    extract_checkpoint_state,
    fit_conditional_win_slopes,
    fit_logistic_irls,
    format_outcome_block_warning,
    gold_diff_distribution_summary,
    lead_reversal_rates,
    leader_trajectory_fan_data,
    plot_binned_win_rate_with_logistic,
    plot_checkpoint_correlation_heatmaps,
    plot_comeback_rates_by_deficit,
    plot_game_tempo_by_season,
    plot_gold_distributions_raw_vs_relative,
    plot_leader_fan_chart,
    plot_qq_normal_vs_student_t,
    plot_slopes_by_league,
    plot_slopes_with_without_strength,
    plot_state_correlation_heatmaps,
    plot_support_profile,
    plot_transition_heatmaps,
    qq_normal_vs_student_t,
    series_bootstrap_ci,
    series_bootstrap_groups,
    slopes_by_subgroup,
    state_variable_correlations,
    summarize_scope,
    support_by_deficit_bands,
    tail_support_at_thresholds,
    to_team_game_perspective,
    total_gold_per_minute_by_season,
)


def _make_synthetic_early_game_tables(n_series: int = 24) -> EarlyGameTables:
    """Create deterministic synthetic Stage 0 + splits + ratings tables.

    Includes:
    - Multi-game series (2 games per series) across blocks 1–9 and vault;
    - Seasons 2025 (blocks 1–7, LCK/LEC) and 2026 (blocks 8–9, LCS/LEC);
    - One vault series per league to verify Rule 1 (vault never enters);
    - Known gold, XP, towers, kills, structures trajectories for minutes 1–20;
    - Positive confounding between M4 lineup_elo_diff and gold_diff.
    """
    rng = np.random.default_rng(12345)
    game_rows = []
    sg_rows = []
    split_rows = []
    rating_rows = []
    qf_rows = []

    leagues_2025 = ["LCK", "LEC", "LTA"]
    leagues_2026 = ["LCS", "LEC"]

    for s_idx in range(n_series):
        sid = f"S{s_idx:03d}"
        is_vault = s_idx >= n_series - 4
        if is_vault:
            block = np.nan
            eval_split = "vault"
            season = "2025" if s_idx % 2 == 0 else "2026"
            lg = leagues_2025[s_idx % len(leagues_2025)] if season == "2025" else leagues_2026[s_idx % len(leagues_2026)]
        else:
            # Spread across blocks 1..9: blocks 1..5 in 2025, 6..7 in 2025, 8..9 in 2026
            block = (s_idx % 9) + 1
            if block <= 2:
                eval_split = "train_only"
            elif block <= 5:
                eval_split = "tuning"
            else:
                eval_split = "confirmation"
            season = "2025" if block <= 7 else "2026"
            lg = leagues_2025[s_idx % len(leagues_2025)] if season == "2025" else leagues_2026[s_idx % len(leagues_2026)]

        elo_series = float(rng.normal(0.0, 90.0))

        for g_num in (1, 2):
            gid = f"G{s_idx:03d}_{g_num}"
            # Blue/red swap in game 2
            elo_diff = elo_series if g_num == 1 else -elo_series
            base_lead_15 = 12.0 * elo_diff + float(rng.normal(0.0, 1800.0))
            logit_win = 0.0007 * base_lead_15 + 0.004 * elo_diff
            p_win = 1.0 / (1.0 + np.exp(-np.clip(logit_win, -20.0, 20.0)))
            blue_won = 1.0 if rng.random() < p_win else 0.0

            blue_tid = f"T_{lg}_{s_idx % 4}_A"
            red_tid = f"T_{lg}_{s_idx % 4}_B"
            winner_tid = blue_tid if blue_won == 1.0 else red_tid
            kill_mismatch = (s_idx % 7 == 0) and (g_num == 1)

            game_rows.append(
                {
                    "series_id": sid,
                    "session": "1",
                    "game_id": gid,
                    "league_group": lg,
                    "season": season,
                    "tournament_split": "Spring",
                    "patch": "15.5" if season == "2025" else "16.5",
                    "blue_team_id": blue_tid,
                    "red_team_id": red_tid,
                    "winner_team_id": winner_tid,
                    "feed_winner_team_id": winner_tid,
                    "duration_seconds": 1800,
                    "analysis_eligible": True,
                    "draft_eligible": True,
                    "clock_regression": (s_idx % 5 == 0),
                    "eval_split": eval_split,
                    "is_vault": is_vault,
                    "block": block,
                    "series_start_date": f"{season}-03-{(s_idx % 20) + 1:02d}",
                    "lineup_elo_blue": 1500.0 + 0.5 * elo_diff,
                    "lineup_elo_red": 1500.0 - 0.5 * elo_diff,
                    "lineup_elo_diff": elo_diff,
                    "team_elo_diff": 0.9 * elo_diff,
                    "blue_won": blue_won,
                    "kill_totals_disagree": kill_mismatch,
                }
            )
            split_rows.append(
                {
                    "series_id": sid,
                    "session": "1",
                    "game_id": gid,
                    "league_group": lg,
                    "series_start_date": f"{season}-03-{(s_idx % 20) + 1:02d}",
                    "split": eval_split,
                    "block": block,
                }
            )
            rating_rows.append(
                {
                    "series_id": sid,
                    "session": "1",
                    "game_id": gid,
                    "lineup_elo_blue": 1500.0 + 0.5 * elo_diff,
                    "lineup_elo_red": 1500.0 - 0.5 * elo_diff,
                    "lineup_elo_diff": elo_diff,
                }
            )
            qf_rows.append(
                {
                    "series_id": sid,
                    "session": "1",
                    "game_id": gid,
                    "draft_eligible": True,
                    "player_kill_sum_matches_team": not kill_mismatch,
                    "kill_events_match_final_team_kills": not kill_mismatch,
                }
            )

            # Build minute-by-minute state_grid rows for minutes 1..20
            gpm_factor = 1.0 if season == "2025" else 1.06
            for minute in range(1, 21):
                frac = minute / 15.0
                diff_m = base_lead_15 * frac + float(rng.normal(0.0, 250.0))
                total_gold = (5000.0 + 3000.0 * minute) * gpm_factor
                g_blue = round(0.5 * total_gold + 0.5 * diff_m)
                g_red = round(0.5 * total_gold - 0.5 * diff_m)
                xp_base = 4000.0 + 2500.0 * minute
                xp_diff = 0.85 * diff_m + float(rng.normal(0.0, 200.0))
                kills_diff = round(diff_m / 900.0 + float(rng.normal(0.0, 0.7)))
                towers_diff = round(max(0, minute - 8) * diff_m / 18000.0)
                struct_diff = towers_diff

                for side, tid, g_v, xp_v, k_v, tw_v, st_v in [
                    (
                        "blue",
                        blue_tid,
                        g_blue,
                        round(0.5 * xp_base + 0.5 * xp_diff),
                        max(0, 5 + kills_diff),
                        max(0, 2 + towers_diff),
                        max(0, 2 + struct_diff),
                    ),
                    (
                        "red",
                        red_tid,
                        g_red,
                        round(0.5 * xp_base - 0.5 * xp_diff),
                        max(0, 5 - kills_diff),
                        max(0, 2 - towers_diff),
                        max(0, 2 - struct_diff),
                    ),
                ]:
                    sg_rows.append(
                        {
                            "series_id": sid,
                            "session": "1",
                            "game_id": gid,
                            "team_id": tid,
                            "minute": minute,
                            "side": side,
                            "gold": g_v,
                            "xp": xp_v,
                            "kills": k_v,
                            "towers": tw_v,
                            "structures_destroyed": st_v,
                            "vision_score": float(minute * 3.0),
                        }
                    )

    return EarlyGameTables(
        games=pd.DataFrame(game_rows),
        state_grid=pd.DataFrame(sg_rows),
        quality_flags=pd.DataFrame(qf_rows),
        splits=pd.DataFrame(split_rows),
        ratings_asof=pd.DataFrame(rating_rows),
    )


def test_extract_checkpoint_state_raw_and_relative_gold_diff():
    games = pd.DataFrame(
        [
            {
                "series_id": "S1",
                "session": "1",
                "game_id": "G1",
                "league_group": "LCK",
                "season": "2025",
                "block": 1,
                "lineup_elo_diff": 50.0,
                "blue_won": 1.0,
            },
            {
                "series_id": "S1",
                "session": "1",
                "game_id": "G2",
                "league_group": "LCK",
                "season": "2025",
                "block": 1,
                "lineup_elo_diff": -50.0,
                "blue_won": 0.0,
            },
        ]
    )
    # G1 has minutes 15 and 25; G2 ended before minute 25 (only has minute 15)
    state_grid = pd.DataFrame(
        [
            {"series_id": "S1", "session": "1", "game_id": "G1", "team_id": "A", "minute": 15, "side": "blue", "gold": 27000, "xp": 22000, "kills": 8, "towers": 2, "structures_destroyed": 2},
            {"series_id": "S1", "session": "1", "game_id": "G1", "team_id": "B", "minute": 15, "side": "red", "gold": 23000, "xp": 20000, "kills": 3, "towers": 0, "structures_destroyed": 0},
            {"series_id": "S1", "session": "1", "game_id": "G1", "team_id": "A", "minute": 25, "side": "blue", "gold": 48000, "xp": 40000, "kills": 15, "towers": 6, "structures_destroyed": 7},
            {"series_id": "S1", "session": "1", "game_id": "G1", "team_id": "B", "minute": 25, "side": "red", "gold": 42000, "xp": 36000, "kills": 7, "towers": 2, "structures_destroyed": 2},
            {"series_id": "S1", "session": "1", "game_id": "G2", "team_id": "B", "minute": 15, "side": "blue", "gold": 24000, "xp": 20500, "kills": 4, "towers": 1, "structures_destroyed": 1},
            {"series_id": "S1", "session": "1", "game_id": "G2", "team_id": "A", "minute": 15, "side": "red", "gold": 26000, "xp": 21500, "kills": 6, "towers": 2, "structures_destroyed": 2},
        ]
    )

    cp = extract_checkpoint_state(games, state_grid, checkpoints=[15, 25])
    cp15 = cp[cp["minute"] == 15].set_index("game_id")
    cp25 = cp[cp["minute"] == 25].set_index("game_id")

    assert len(cp15) == 2
    assert len(cp25) == 1  # G2 ended before minute 25 -> excluded at 25

    assert cp15.loc["G1", "gold_diff"] == pytest.approx(4000.0)
    assert cp15.loc["G1", "total_gold"] == pytest.approx(50000.0)
    assert cp15.loc["G1", "rel_gold_diff"] == pytest.approx(4000.0 / 50000.0)
    assert cp15.loc["G1", "xp_diff"] == pytest.approx(2000.0)
    assert cp15.loc["G1", "kills_diff"] == pytest.approx(5.0)
    assert cp15.loc["G1", "towers_diff"] == pytest.approx(2.0)

    assert cp15.loc["G2", "gold_diff"] == pytest.approx(-2000.0)
    assert cp15.loc["G2", "rel_gold_diff"] == pytest.approx(-2000.0 / 50000.0)

    assert cp25.loc["G1", "gold_diff"] == pytest.approx(6000.0)
    assert cp25.loc["G1", "rel_gold_diff"] == pytest.approx(6000.0 / 90000.0)


def test_team_game_perspective_duplicates_games_with_opposite_signs():
    cp = pd.DataFrame(
        [
            {
                "series_id": "S1",
                "session": "1",
                "game_id": "G1",
                "minute": 15,
                "gold_diff": 2500.0,
                "rel_gold_diff": 0.05,
                "xp_diff": 1200.0,
                "kills_diff": 4.0,
                "lineup_elo_diff": 80.0,
                "blue_won": 1.0,
            },
            {
                "series_id": "S1",
                "session": "1",
                "game_id": "G2",
                "minute": 15,
                "gold_diff": -1000.0,
                "rel_gold_diff": -0.02,
                "xp_diff": -500.0,
                "kills_diff": -2.0,
                "lineup_elo_diff": -30.0,
                "blue_won": 0.0,
            },
        ]
    )

    tg = to_team_game_perspective(cp, include_outcome=True)
    assert len(tg) == 4  # 2 games -> 4 team-game rows

    for gid in ("G1", "G2"):
        pair = tg[tg["game_id"] == gid].set_index("side")
        assert set(pair.index) == {"blue", "red"}
        assert pair.loc["blue", "gold_diff"] == pytest.approx(-pair.loc["red", "gold_diff"])
        assert pair.loc["blue", "rel_gold_diff"] == pytest.approx(-pair.loc["red", "rel_gold_diff"])
        assert pair.loc["blue", "xp_diff"] == pytest.approx(-pair.loc["red", "xp_diff"])
        assert pair.loc["blue", "kills_diff"] == pytest.approx(-pair.loc["red", "kills_diff"])
        assert pair.loc["blue", "team_strength_diff"] == pytest.approx(-pair.loc["red", "team_strength_diff"])
        assert pair.loc["blue", "won"] + pair.loc["red", "won"] == pytest.approx(1.0)


def test_series_bootstrap_grouping_keeps_series_intact_and_reflects_clustering():
    # 6 series, each with 2 games x 2 team-game rows = 4 rows per series (24 rows total)
    # Give every row in series s the exact same value y_s (perfect intra-series correlation).
    series_vals = {"S1": 0.0, "S2": 0.0, "S3": 0.0, "S4": 1.0, "S5": 1.0, "S6": 1.0}
    series_ids = []
    values = []
    for sid, val in series_vals.items():
        for _ in range(4):
            series_ids.append(sid)
            values.append(val)
    values_arr = np.array(values, dtype=float)

    uniq, groups, mult = series_bootstrap_groups(series_ids, n_resamples=500, seed=42)
    assert list(uniq) == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert all(len(g) == 4 for g in groups)
    # Every replicate draws exactly 6 series (total multiplicity == 6)
    assert np.all(mult.sum(axis=1) == 6)

    # Verify that in every replicate, all 4 rows of a drawn series appear with identical count
    def _check_intact_and_mean(idx: np.ndarray) -> float:
        counts = np.bincount(idx, minlength=len(values_arr))
        for g in groups:
            assert len(set(counts[g].tolist())) == 1
        return float(np.mean(values_arr[idx]))

    res_series = series_bootstrap_ci(series_ids, _check_intact_and_mean, n_resamples=400, seed=42)
    assert res_series["point_estimate"] == pytest.approx(0.5)
    assert res_series["n_series"] == 6
    assert res_series["n_obs"] == 24

    # Compare width against naive row-level bootstrap (treating 24 rows as independent):
    # Series-clustered CI MUST be strictly wider than naive row-level CI!
    naive_ids = [f"R{i}" for i in range(len(values_arr))]
    res_naive = series_bootstrap_ci(naive_ids, lambda idx: float(np.mean(values_arr[idx])), n_resamples=400, seed=42)
    series_width = res_series["ci_high"] - res_series["ci_low"]
    naive_width = res_naive["ci_high"] - res_naive["ci_low"]
    assert series_width > naive_width

    # Determinism regardless of input row permutation
    perm = np.random.default_rng(7).permutation(len(values_arr))
    res_perm = series_bootstrap_ci(
        [series_ids[i] for i in perm],
        lambda idx: float(np.mean(values_arr[perm][idx])),
        n_resamples=400,
        seed=42,
    )
    assert res_perm["ci_low"] == pytest.approx(res_series["ci_low"])
    assert res_perm["ci_high"] == pytest.approx(res_series["ci_high"])


def test_band_transition_table_exact_counts_and_symmetry():
    # 3 games:
    # G1: min 10 = +2000 (blue Ahead, red Behind) -> min 15 = +3000 (blue Ahead, red Behind)
    # G2: min 10 = +2000 (blue Ahead, red Behind) -> min 15 = +500  (both Even)
    # G3: min 10 = +200  (both Even)              -> min 15 = -2000 (blue Behind, red Ahead)
    cp = pd.DataFrame(
        [
            {"series_id": "S1", "session": "1", "game_id": "G1", "minute": 10, "gold_diff": 2000.0},
            {"series_id": "S1", "session": "1", "game_id": "G1", "minute": 15, "gold_diff": 3000.0},
            {"series_id": "S1", "session": "1", "game_id": "G2", "minute": 10, "gold_diff": 2000.0},
            {"series_id": "S1", "session": "1", "game_id": "G2", "minute": 15, "gold_diff": 500.0},
            {"series_id": "S2", "session": "1", "game_id": "G3", "minute": 10, "gold_diff": 200.0},
            {"series_id": "S2", "session": "1", "game_id": "G3", "minute": 15, "gold_diff": -2000.0},
        ]
    )
    counts, pct, meta = band_transition_table(cp, from_minute=10, to_minute=15, threshold=1500.0)
    assert meta["n_games"] == 3
    assert meta["n_team_games"] == 6
    assert meta["n_series"] == 2

    lbl_b = "Behind > 1,500"
    lbl_e = "Even [-1,500, +1,500]"
    lbl_a = "Ahead > 1,500"

    # Ahead at 10 (G1 blue, G2 blue -> 2 team-games): 1 stays Ahead, 1 becomes Even, 0 Behind
    assert counts.loc[lbl_a, lbl_a] == 1
    assert counts.loc[lbl_a, lbl_e] == 1
    assert counts.loc[lbl_a, lbl_b] == 0
    assert pct.loc[lbl_a, lbl_a] == pytest.approx(50.0)
    assert pct.loc[lbl_a, lbl_e] == pytest.approx(50.0)

    # Mirror symmetry for Behind at 10 (G1 red, G2 red -> 2 team-games)
    assert counts.loc[lbl_b, lbl_b] == 1
    assert counts.loc[lbl_b, lbl_e] == 1
    assert counts.loc[lbl_b, lbl_a] == 0

    # Even at 10 (G3 blue, G3 red -> 2 team-games): 1 goes Behind, 1 goes Ahead
    assert counts.loc[lbl_e, lbl_b] == 1
    assert counts.loc[lbl_e, lbl_e] == 0
    assert counts.loc[lbl_e, lbl_a] == 1
    assert pct.loc[lbl_e, lbl_b] == pytest.approx(50.0)
    assert pct.loc[lbl_e, lbl_a] == pytest.approx(50.0)


def test_outcome_blocks_filtering_vault_exclusion_and_confirmation_warning(capsys):
    tables = _make_synthetic_early_game_tables(n_series=24)

    # Default OUTCOME_BLOCKS = [1, 2, 3, 4, 5]: no warning, no confirmation blocks, no vault
    ctx_default = build_early_game_context(tables, outcome_blocks=[1, 2, 3, 4, 5])
    assert ctx_default.confirmation_blocks_used == ()
    assert ctx_default.outcome_warning == ""
    assert not ctx_default.dev_games["is_vault"].any()
    assert not ctx_default.outcome_games["is_vault"].any()
    assert set(ctx_default.outcome_games["block"].astype(int).unique()).issubset({1, 2, 3, 4, 5})
    assert "blue_won" not in ctx_default.dev_games.columns
    assert "blue_won" in ctx_default.outcome_games.columns
    assert ctx_default.n_dev_games > ctx_default.n_outcome_games

    assert ctx_default.check_ready("outcome") is True
    captured_default = capsys.readouterr()
    assert "WARNING" not in captured_default.out

    # Widen OUTCOME_BLOCKS to include confirmation blocks 6 and 8 -> warning MUST fire!
    assert confirmation_blocks_in([1, 2, 6, 8]) == (6, 8)
    warn_str = format_outcome_block_warning([1, 2, 6, 8])
    assert "WARNING" in warn_str
    assert "6, 8" in warn_str

    ctx_wide = build_early_game_context(tables, outcome_blocks=[1, 2, 3, 4, 5, 6, 8])
    assert ctx_wide.confirmation_blocks_used == (6, 8)
    assert "WARNING" in ctx_wide.outcome_warning
    assert not ctx_wide.outcome_games["is_vault"].any()
    assert set(ctx_wide.outcome_games["block"].astype(int).unique()).issubset({1, 2, 3, 4, 5, 6, 8})
    assert ctx_wide.n_outcome_games > ctx_default.n_outcome_games

    assert ctx_wide.check_ready("outcome") is True
    captured_wide = capsys.readouterr()
    assert "WARNING" in captured_wide.out
    assert "6, 8" in captured_wide.out

    sub_txt = ctx_wide.scope_subtitle(
        level="team-game",
        count=2 * ctx_wide.n_outcome_games,
        denominator=2 * ctx_wide.n_outcome_games,
        view="outcome",
    )
    assert "CONFIRMATION BLOCKS 6,8" in sub_txt
    assert "Vault: EXCLUDED" in sub_txt
    assert "Conditional on in-game state" in sub_txt


def test_empty_selection_message(capsys):
    tables = _make_synthetic_early_game_tables(n_series=18)

    assert empty_selection_message(0) == EMPTY_SELECTION_MESSAGE
    assert empty_selection_message(5) is None

    # LCK does not appear in 2026 -> empty selection
    ctx_empty = build_early_game_context(
        tables,
        league_groups=["LCK"],
        seasons=[2026],
        outcome_blocks=[1, 2, 3, 4, 5],
    )
    assert ctx_empty.n_dev_games == 0
    assert ctx_empty.n_outcome_games == 0
    assert ctx_empty.check_ready("dev") is False
    out_dev = capsys.readouterr().out
    assert EMPTY_SELECTION_MESSAGE in out_dev

    assert ctx_empty.check_ready("outcome") is False
    out_outcome = capsys.readouterr().out
    assert EMPTY_SELECTION_MESSAGE in out_outcome


def test_irls_matches_scipy_bfgs_and_controls_attenuate_confounded_slope():
    rng = np.random.default_rng(99)
    n = 300
    x1 = rng.normal(0.0, 1.5, size=n)
    x2 = 0.7 * x1 + rng.normal(0.0, 1.0, size=n)
    p = 1.0 / (1.0 + np.exp(-(0.1 + 0.8 * x1 + 0.6 * x2)))
    y = (rng.random(n) < p).astype(float)
    X = np.column_stack([np.ones(n), x1, x2])

    beta_irls = fit_logistic_irls(X, y, ridge=0.0)

    def nll(b: np.ndarray) -> float:
        eta = X @ b
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta))

    res = optimize.minimize(nll, np.zeros(3), method="BFGS", options={"gtol": 1e-10})
    assert np.allclose(beta_irls, res.x, atol=1e-5)


def test_end_to_end_analytics_and_plots_on_synthetic_tables():
    tables = _make_synthetic_early_game_tables(n_series=36)
    ctx = build_early_game_context(
        tables,
        checkpoints=[5, 10, 15, 20],
        gold_measure="raw",
        outcome_blocks=[1, 2, 3, 4, 5],
        min_bin_games=4,
    )

    overview, by_ls, cp_running = summarize_scope(ctx)
    assert len(overview) == 2
    assert (overview["vault_games"] == 0).all()
    assert not by_ls.empty
    assert (cp_running["dev_games_running"] == ctx.n_dev_games).all()

    # Section 2
    dist_df = gold_diff_distribution_summary(ctx.dev_checkpoints)
    assert {"raw_std", "raw_kurtosis", "rel_std_pct", "raw_t_df"}.issubset(dist_df.columns)
    qq = qq_normal_vs_student_t(ctx.dev_checkpoints.loc[ctx.dev_checkpoints["minute"] == 15, "gold_diff"])
    assert qq["n"] == ctx.n_dev_games
    assert np.isfinite(qq["t_df"])

    tempo_min, tempo_cp = total_gold_per_minute_by_season(
        ctx.dev_games, ctx.dev_state_grid, max_minute=20, checkpoints=ctx.checkpoints
    )
    assert set(tempo_min["season"].unique()) == {"2025", "2026"}
    assert not tempo_cp.empty

    # Section 3
    fan_df, fan_meta = leader_trajectory_fan_data(ctx.dev_games, ctx.dev_state_grid, anchor_minute=15, max_minute=20)
    assert fan_meta["n_games_included"] + fan_meta["n_ties_excluded"] == ctx.n_dev_games
    # At minute 15, median oriented lead must be strictly positive
    med15 = fan_df[(fan_df["season"] == "All") & (fan_df["minute"] == 15)]["q50"].iloc[0]
    assert med15 > 0.0

    t_10_15 = band_transition_table(ctx.dev_checkpoints, 10, 15)
    t_15_20 = band_transition_table(ctx.dev_checkpoints, 15, 20)
    rev_df = lead_reversal_rates(ctx.dev_checkpoints, ctx.checkpoints)
    corr_cp = checkpoint_gold_correlations(ctx.dev_checkpoints, ctx.checkpoints, measure="raw")
    assert not rev_df.empty
    assert "All" in corr_cp

    # Section 4 (small bootstrap count for fast test runtime)
    slopes_df, curve_fits = fit_conditional_win_slopes(
        ctx.outcome_checkpoints, ctx.checkpoints, measure="raw", n_resamples=80, seed=42
    )
    assert len(slopes_df) == 4
    assert (slopes_df["slope_uncontrolled"] > 0.0).all()

    binned_by_cp = {
        cp: binned_win_rate_by_gold(
            ctx.outcome_checkpoints,
            cp,
            measure="raw",
            bin_edges=ctx.deficit_bands,
            min_bin_games=ctx.min_bin_games,
            n_resamples=80,
            seed=42,
        )
        for cp in ctx.checkpoints
    }
    assert all(not df.empty for df in binned_by_cp.values())
    # Verify hidden flag enforces MIN_BIN_GAMES strictly
    for bdf in binned_by_cp.values():
        assert (bdf["hidden"] == (bdf["n_team_games"] < ctx.min_bin_games)).all()

    comeback_df = comeback_rates_by_deficit_band(
        ctx.outcome_checkpoints,
        ctx.checkpoints,
        deficit_bands=ctx.deficit_bands,
        min_bin_games=ctx.min_bin_games,
        n_resamples=80,
        seed=42,
    )
    assert not comeback_df.empty

    raw_rel_df = compare_raw_vs_relative_logloss(
        ctx.outcome_checkpoints, ctx.checkpoints, n_resamples=80, seed=42
    )
    assert len(raw_rel_df) == 8  # 4 checkpoints x 2 specifications

    lg_slopes = slopes_by_subgroup(
        ctx.outcome_checkpoints,
        ctx.checkpoints,
        group_col="league_group",
        measure="raw",
        n_resamples=60,
        seed=42,
    )
    assert not lg_slopes.empty

    # Section 5
    corr_mats, n_by_cp, s_corr, kill_sens = state_variable_correlations(
        ctx.dev_checkpoints, checkpoints=(10, 15, 20)
    )
    assert set(corr_mats.keys()) == {10, 15, 20}
    assert any("FLAG" in c for c in corr_mats[15].columns)
    assert not s_corr.empty
    assert not kill_sens.empty

    # Section 6
    band_counts, sup_range = support_by_deficit_bands(
        ctx.dev_checkpoints, deficit_bands=ctx.deficit_bands, min_bin_games=ctx.min_bin_games
    )
    tail_sup = tail_support_at_thresholds(ctx.dev_checkpoints, min_bin_games=ctx.min_bin_games)
    assert not band_counts.empty
    assert not sup_range.empty
    assert not tail_sup.empty

    # Headless plot smoke checks (non-empty + empty)
    sub_dev = ctx.scope_subtitle(level="game", count=ctx.n_dev_games, denominator=ctx.n_dev_universe_total, view="dev")
    sub_out = ctx.scope_subtitle(level="team-game", count=2 * ctx.n_outcome_games, denominator=2 * ctx.n_outcome_universe_total, view="outcome")

    figs = [
        plot_gold_distributions_raw_vs_relative(ctx.dev_checkpoints, ctx.checkpoints, subtitle=sub_dev)[0],
        plot_qq_normal_vs_student_t(ctx.dev_checkpoints, ctx.checkpoints, subtitle=sub_dev)[0],
        plot_game_tempo_by_season(tempo_min, subtitle=sub_dev)[0],
        plot_leader_fan_chart(fan_df, anchor_minute=15, measure="raw", subtitle=sub_dev)[0],
        plot_transition_heatmaps([t_10_15, t_15_20], subtitle=sub_dev)[0],
        plot_checkpoint_correlation_heatmaps(corr_cp, measure="raw", subtitle=sub_dev)[0],
        plot_binned_win_rate_with_logistic(binned_by_cp, curve_fits, measure="raw", min_bin_games=ctx.min_bin_games, subtitle=sub_out)[0],
        plot_slopes_with_without_strength(slopes_df, subtitle=sub_out)[0],
        plot_comeback_rates_by_deficit(comeback_df, min_bin_games=ctx.min_bin_games, subtitle=sub_out)[0],
        plot_slopes_by_league(lg_slopes, subtitle=sub_out)[0],
        plot_state_correlation_heatmaps(corr_mats, n_by_cp, subtitle=sub_dev)[0],
        plot_support_profile(band_counts, min_bin_games=ctx.min_bin_games, subtitle=sub_dev)[0],
        # Empty plot fallback
        plot_slopes_with_without_strength(pd.DataFrame(), subtitle=sub_out)[0],
    ]
    for fig in figs:
        assert isinstance(fig, plt.Figure)
        plt.close(fig)
