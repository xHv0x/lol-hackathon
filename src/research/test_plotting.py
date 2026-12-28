"""Unit tests for src/research/plotting.py on synthetic data only."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.research.plotting import (
    format_scope_subtitle,
    plot_calibration_curve_with_counts,
    plot_champion_roles_stacked,
    plot_distribution_with_threshold,
    plot_eligibility_waterfall,
    plot_elo_tuning_surfaces,
    plot_flag_cooccurrence_heatmap,
    plot_horizontal_bar_counts,
    plot_league_rating_trajectories,
    plot_minute_coverage_and_duration,
    plot_model_logloss_comparison,
    plot_prediction_distribution,
    plot_stacked_games_by_month,
)


def test_format_scope_subtitle_includes_required_metadata():
    sub = format_scope_subtitle(
        level="team-game",
        count=200,
        denominator=200,
        include_vault=False,
        universe="draft",
        extra="MIN_SUPPORT=20",
    )
    assert "Level: team-game" in sub
    assert "200 / 200" in sub
    assert "Universe: Draft" in sub
    assert "Vault: EXCLUDED" in sub
    assert "MIN_SUPPORT=20" in sub


def test_plotting_helpers_render_on_synthetic_data():
    wf = pd.DataFrame(
        [
            {"step": "All games", "games_remaining": 100, "games_lost": 0},
            {"step": "State", "games_remaining": 95, "games_lost": 5},
            {"step": "Draft", "games_remaining": 90, "games_lost": 5},
        ]
    )
    fig, ax = plot_eligibility_waterfall(wf)
    assert "Level: game" in ax.get_title(loc="left")
    plt.close(fig)

    monthly = pd.DataFrame(
        {"LCK": [10, 15], "LEC": [8, 12], "total": [18, 27]},
        index=["2025-02", "2025-08"],
    )
    fig, ax = plot_stacked_games_by_month(
        monthly,
        vault_window_starts={"LCK": "2025-08-20"},
        include_vault=False,
        universe="state",
    )
    assert "Vault: EXCLUDED" in ax.get_title(loc="left")
    plt.close(fig)

    bars_df = pd.DataFrame({"label": ["A", "B"], "val": [25, 10], "note": ["5 players", "6 players"]})
    sub = format_scope_subtitle(level="team-game", count=35, denominator=35, include_vault=True)
    fig, ax = plot_horizontal_bar_counts(
        bars_df,
        label_col="label",
        value_col="val",
        title="Games per team",
        subtitle=sub,
        annotation_col="note",
        threshold=20,
    )
    assert "Vault: INCLUDED" in ax.get_title(loc="left")
    plt.close(fig)

    flex_df = pd.DataFrame(
        [
            {
                "champion_name": "Poppy",
                "TOP": 5,
                "JUNGLE": 10,
                "MID": 0,
                "BOT": 0,
                "SUPPORT": 15,
                "total_picks": 30,
                "off_role_pct": 50.0,
            }
        ]
    )
    fig, ax = plot_champion_roles_stacked(flex_df, subtitle=sub, top_n=5)
    assert "Poppy" in [t.get_text() for t in ax.get_yticklabels()]
    plt.close(fig)

    fig, ax = plot_distribution_with_threshold(
        np.array([1, 2, 2, 3, 5, 10, 15]),
        title="Pair counts",
        subtitle=sub,
        xlabel="Games per pair",
        threshold=10,
    )
    assert ax.get_xlabel() == "Games per pair"
    plt.close(fig)

    cov = pd.DataFrame(
        {
            "minute": [0, 10, 15, 20, 30],
            "games_still_running": [50, 50, 50, 50, 20],
            "games_with_both_team_gold": [50, 50, 50, 50, 20],
        }
    )
    fig, (ax1, ax2) = plot_minute_coverage_and_duration(
        cov,
        durations_min=np.linspace(22, 42, 50),
        horizon_min=15,
        include_vault=False,
    )
    assert ax1.get_xlabel() == "In-game minute"
    assert ax2.get_xlabel() == "Game duration (minutes)"
    plt.close(fig)

    cooc = pd.DataFrame([[10, 3], [3, 5]], index=["f1", "f2"], columns=["f1", "f2"])
    fig, ax = plot_flag_cooccurrence_heatmap(cooc, denominator_games=50, include_vault=False)
    assert "50 / 50" in ax.get_title(loc="left")
    plt.close(fig)


def test_plotting_helpers_handle_empty_inputs_gracefully():
    sub = format_scope_subtitle(level="game", count=0, denominator=0, include_vault=False)
    for fig, _ in (
        plot_eligibility_waterfall(pd.DataFrame()),
        plot_stacked_games_by_month(pd.DataFrame(columns=["LCK", "total"])),
        plot_horizontal_bar_counts(pd.DataFrame(), label_col="a", value_col="b", title="Empty", subtitle=sub),
        plot_champion_roles_stacked(pd.DataFrame(), subtitle=sub),
        plot_distribution_with_threshold([], title="Empty", subtitle=sub, xlabel="x"),
        plot_flag_cooccurrence_heatmap(pd.DataFrame(), denominator_games=0),
    ):
        assert fig is not None
        plt.close(fig)

    fig, _ = plot_minute_coverage_and_duration(pd.DataFrame(), durations_min=[])
    assert fig is not None
    plt.close(fig)


def test_a5_plotting_helpers_render_on_synthetic_data():
    sub = format_scope_subtitle(level="game", count=100, denominator=100, include_vault=False, universe="draft")
    grid = pd.DataFrame(
        [
            {"K": 16.0, "r": 0.0, "log_loss": 0.61},
            {"K": 16.0, "r": 0.5, "log_loss": 0.63},
            {"K": 32.0, "r": 0.0, "log_loss": 0.60},
            {"K": 32.0, "r": 0.5, "log_loss": 0.62},
        ]
    )
    fig, (ax1, ax2) = plot_elo_tuning_surfaces(grid, grid, subtitle=sub)
    assert ax1.get_title() == "M3: Team Elo"
    assert ax2.get_title() == "M4: Lineup Elo"
    plt.close(fig)

    models_df = pd.DataFrame(
        [
            {"label": "M0", "log_loss": 0.6931, "ll_ci_low": 0.6931, "ll_ci_high": 0.6931, "diff_vs_m0": 0.0, "diff_ci_low": 0.0, "diff_ci_high": 0.0, "is_best": False},
            {"label": "M4", "log_loss": 0.6400, "ll_ci_low": 0.6000, "ll_ci_high": 0.6800, "diff_vs_m0": -0.0531, "diff_ci_low": -0.09, "diff_ci_high": -0.01, "is_best": True},
        ]
    )
    fig, (ax1, ax2) = plot_model_logloss_comparison(models_df, subtitle=sub)
    assert "Log loss" in ax1.get_xlabel()
    plt.close(fig)

    rng = np.random.default_rng(7)
    p = rng.uniform(0.15, 0.85, size=80)
    y = (rng.random(80) < p).astype(float)
    fig, ax = plot_calibration_curve_with_counts(y, p, cal_intercept=0.0, cal_slope=1.0, subtitle=sub)
    assert ax.get_xlabel() == "Mean predicted P(blue wins)"
    plt.close(fig)

    fig, ax = plot_prediction_distribution(p, subtitle=sub)
    assert ax.get_xlabel() == "Predicted P(blue wins)"
    plt.close(fig)

    traj = pd.DataFrame(
        [
            {"league_group": "LEC", "eval_split": "tuning", "series_start_date": "2025-01-18", "tournament_split": "Winter 2025", "blue_team_id": "T1", "red_team_id": "T2", "lineup_elo_blue": 1500.0, "lineup_elo_red": 1500.0},
            {"league_group": "LEC", "eval_split": "confirmation", "series_start_date": "2025-04-05", "tournament_split": "Spring 2025", "blue_team_id": "T1", "red_team_id": "T2", "lineup_elo_blue": 1540.0, "lineup_elo_red": 1460.0},
        ]
    )
    fig, ax = plot_league_rating_trajectories(traj, league_group="LEC", team_names={"T1": "Team One", "T2": "Team Two"}, include_vault=False)
    assert "LEC" in ax.get_title(loc="left")
    plt.close(fig)
