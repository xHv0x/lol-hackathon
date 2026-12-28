"""Unit tests for src/research/asof.py on synthetic data only (including future-shuffle)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.research.asof import (
    champion_history_asof,
    compute_all_asof_features,
    filter_before_cutoff,
    future_shuffle_df,
)


def _make_synthetic_picks() -> pd.DataFrame:
    """Synthetic pick-level table across four series start dates."""
    rows = [
        # Before cutoff 2025-03-01
        {"series_id": "1", "session": "1", "game_id": "1", "series_start_date": "2025-01-10", "champion_name": "Ahri", "side": "blue", "won": 1, "g15": 1500},
        {"series_id": "1", "session": "1", "game_id": "1", "series_start_date": "2025-01-10", "champion_name": "Orianna", "side": "red", "won": 0, "g15": -1500},
        {"series_id": "2", "session": "1", "game_id": "2", "series_start_date": "2025-02-15", "champion_name": "Ahri", "side": "red", "won": 0, "g15": -800},
        {"series_id": "2", "session": "1", "game_id": "2", "series_start_date": "2025-02-15", "champion_name": "Azir", "side": "blue", "won": 1, "g15": 800},
        # On cutoff 2025-03-01 (must be EXCLUDED at cutoff 2025-03-01)
        {"series_id": "3", "session": "1", "game_id": "3", "series_start_date": "2025-03-01", "champion_name": "Ahri", "side": "blue", "won": 1, "g15": 2200},
        {"series_id": "3", "session": "1", "game_id": "3", "series_start_date": "2025-03-01", "champion_name": "Sylas", "side": "red", "won": 0, "g15": -2200},
        # After cutoff 2025-03-01 (must be EXCLUDED at cutoff 2025-03-01)
        {"series_id": "4", "session": "1", "game_id": "4", "series_start_date": "2025-04-05", "champion_name": "Orianna", "side": "blue", "won": 1, "g15": 900},
        {"series_id": "4", "session": "1", "game_id": "4", "series_start_date": "2025-04-05", "champion_name": "Sylas", "side": "red", "won": 0, "g15": -900},
    ]
    return pd.DataFrame(rows)


def test_filter_before_cutoff_is_strict():
    picks = _make_synthetic_picks()
    before = filter_before_cutoff(picks, "2025-03-01")
    assert set(before["series_start_date"]) == {"2025-01-10", "2025-02-15"}
    assert len(before) == 4


def test_champion_history_asof_exact_counts_and_rates():
    picks = _make_synthetic_picks()
    hist = champion_history_asof(picks, "2025-03-01")

    assert list(hist["champion_name"]) == ["Ahri", "Azir", "Orianna"]
    ahri = hist.loc[hist["champion_name"] == "Ahri"].iloc[0]
    assert int(ahri["n_picks"]) == 2
    assert int(ahri["n_games"]) == 2
    assert float(ahri["n_wins"]) == pytest.approx(1.0)
    assert float(ahri["win_rate"]) == pytest.approx(0.5)

    azir = hist.loc[hist["champion_name"] == "Azir"].iloc[0]
    assert int(azir["n_picks"]) == 1
    assert float(azir["win_rate"]) == pytest.approx(1.0)

    orianna = hist.loc[hist["champion_name"] == "Orianna"].iloc[0]
    assert int(orianna["n_picks"]) == 1
    assert float(orianna["win_rate"]) == pytest.approx(0.0)

    # Sylas appears only on/after 2025-03-01 -> absent
    assert "Sylas" not in set(hist["champion_name"])


def test_champion_history_asof_empty_before_earliest_date():
    picks = _make_synthetic_picks()
    empty = champion_history_asof(picks, "2025-01-01")
    assert empty.empty
    assert list(empty.columns) == ["champion_name", "n_picks", "n_games", "n_wins", "win_rate"]


@pytest.mark.parametrize("cutoff", ["2025-01-10", "2025-02-15", "2025-03-01", "2025-04-05"])
@pytest.mark.parametrize("seed", [1, 42, 999])
def test_future_shuffle_does_not_change_any_asof_feature(cutoff, seed):
    """PROTOCOL.md §5 future-shuffle test: permuting all rows >= cutoff leaves features identical."""
    picks = _make_synthetic_picks()
    baseline = compute_all_asof_features(picks, cutoff)

    shuffled = future_shuffle_df(picks, cutoff, seed=seed)

    # Confirm future rows were actually mutated (so the test is non-vacuous)
    future_mask = picks["series_start_date"] >= cutoff
    assert not picks.loc[future_mask].equals(shuffled.loc[future_mask])

    after = compute_all_asof_features(shuffled, cutoff)
    assert set(baseline.keys()) == set(after.keys())
    for name in baseline:
        pd.testing.assert_frame_equal(baseline[name], after[name])


def _make_synthetic_games_and_participants() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic games and active participants across four series start dates."""
    games = pd.DataFrame(
        [
            {"series_id": "1", "session": "1", "game_id": "1", "series_start_date": "2025-01-10", "league_group": "LCK", "tournament_split": "Split 1", "blue_team_id": "T1", "red_team_id": "T2", "blue_won": 1.0},
            {"series_id": "2", "session": "1", "game_id": "2", "series_start_date": "2025-02-15", "league_group": "LCK", "tournament_split": "Split 1", "blue_team_id": "T2", "red_team_id": "T3", "blue_won": 0.0},
            {"series_id": "3", "session": "1", "game_id": "3", "series_start_date": "2025-03-01", "league_group": "LCK", "tournament_split": "Split 2", "blue_team_id": "T1", "red_team_id": "T3", "blue_won": 1.0},
            {"series_id": "4", "session": "1", "game_id": "4", "series_start_date": "2025-04-05", "league_group": "LCK", "tournament_split": "Split 2", "blue_team_id": "T3", "red_team_id": "T2", "blue_won": 1.0},
        ]
    )
    roles = ("TOP", "JUNGLE", "MID", "BOT", "SUPPORT")
    p_rows = []
    for _, g in games.iterrows():
        for col in ("blue_team_id", "red_team_id"):
            tid = str(g[col])
            for idx, role in enumerate(roles, start=1):
                p_rows.append(
                    {
                        "series_id": g["series_id"],
                        "session": g["session"],
                        "game_id": g["game_id"],
                        "series_start_date": g["series_start_date"],
                        "team_id": tid,
                        "player_id": f"{tid}_P{idx}",
                        "realized_role": role,
                    }
                )
    return games, pd.DataFrame(p_rows)


@pytest.mark.parametrize("cutoff", ["2025-01-10", "2025-02-15", "2025-03-01", "2025-04-05"])
@pytest.mark.parametrize("seed", [1, 42, 999])
def test_future_shuffle_covers_team_and_lineup_elo_ratings(cutoff, seed):
    """PROTOCOL.md §5 future-shuffle test covering champion_history, team_elo, and lineup_elo."""
    picks = _make_synthetic_picks()
    games, participants = _make_synthetic_games_and_participants()

    baseline = compute_all_asof_features(
        picks, cutoff, games=games, participants=participants
    )
    assert {"champion_history", "team_elo", "lineup_elo"} <= set(baseline.keys())

    shuf_picks = future_shuffle_df(picks, cutoff, seed=seed)
    shuf_games = future_shuffle_df(games, cutoff, seed=seed)
    shuf_parts = future_shuffle_df(participants, cutoff, seed=seed)

    assert not games.loc[games["series_start_date"] >= cutoff].equals(
        shuf_games.loc[shuf_games["series_start_date"] >= cutoff]
    )

    after = compute_all_asof_features(
        shuf_picks, cutoff, games=shuf_games, participants=shuf_parts
    )
    assert set(baseline.keys()) == set(after.keys())
    for name in baseline:
        pd.testing.assert_frame_equal(baseline[name], after[name])
