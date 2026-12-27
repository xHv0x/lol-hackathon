"""Unit tests for src/research/plotting.py on synthetic data only."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.research.plotting import (
    format_scope_subtitle,
    plot_champion_roles_stacked,
    plot_distribution_with_threshold,
    plot_eligibility_waterfall,
    plot_flag_cooccurrence_heatmap,
    plot_horizontal_bar_counts,
    plot_minute_coverage_and_duration,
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
