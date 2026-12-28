"""Unit tests for src/research/ratings.py on synthetic data only."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.research.asof import future_shuffle_df
from src.research.benchmarks import evaluate_model_on_folds
from src.research.ratings import (
    BASE_RATING,
    CombinedContextModel,
    EloRecalibratedModel,
    ShrunkSideModel,
    build_ratings_asof_table,
    categorize_game_number,
    compute_per_game_lineup_elo,
    compute_per_game_team_elo,
    elo_expected_score,
    extract_active_lineups,
    lineup_elo_asof,
    team_elo_asof,
)
from src.research.splits import assign_splits


def _make_participants_for_games(
    games: pd.DataFrame,
    team_rosters: dict[str, list[str]],
    *,
    extra_sub: dict[tuple[str, str, str, str], str] | None = None,
) -> pd.DataFrame:
    """Create synthetic participants rows (5 active starters + optional 6th unused sub)."""
    roles = ("TOP", "JUNGLE", "MID", "BOT", "SUPPORT")
    rows = []
    for _, g in games.iterrows():
        for side, col in (("blue", "blue_team_id"), ("red", "red_team_id")):
            tid = str(g[col])
            players = team_rosters[tid]
            for pid, role in zip(players, roles):
                rows.append(
                    {
                        "series_id": str(g["series_id"]),
                        "session": str(g["session"]),
                        "game_id": str(g["game_id"]),
                        "team_id": tid,
                        "side": side,
                        "player_id": pid,
                        "realized_role": role,
                        "participation_status": "active",
                    }
                )
            key = (str(g["series_id"]), str(g["session"]), str(g["game_id"]), tid)
            if extra_sub and key in extra_sub:
                rows.append(
                    {
                        "series_id": key[0],
                        "session": key[1],
                        "game_id": key[2],
                        "team_id": tid,
                        "side": side,
                        "player_id": extra_sub[key],
                        "realized_role": None,
                        "participation_status": "active",
                    }
                )
    return pd.DataFrame(rows)


def _make_basic_synthetic_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Four synthetic series across two splits with Bo3, side swaps, and a new team."""
    games = pd.DataFrame(
        [
            # Series 1 (2025-01-10, Split 1): T1 beats T2 2-0 (sides swap in game 2)
            {
                "series_id": "S1",
                "session": "1",
                "game_id": "G1",
                "game_number": "1",
                "league": "LCK",
                "league_group": "LCK",
                "series_start_date": "2025-01-10",
                "tournament_split": "Split 1",
                "season": "2025",
                "blue_team_id": "T1",
                "red_team_id": "T2",
                "blue_won": 1.0,
            },
            {
                "series_id": "S1",
                "session": "1",
                "game_id": "G2",
                "game_number": "2",
                "league": "LCK",
                "league_group": "LCK",
                "series_start_date": "2025-01-10",
                "tournament_split": "Split 1",
                "season": "2025",
                "blue_team_id": "T2",
                "red_team_id": "T1",
                "blue_won": 0.0,
            },
            # Series 2 (2025-01-20, Split 1): T1 vs new team T3 (Bo1, T3 wins)
            {
                "series_id": "S2",
                "session": "1",
                "game_id": "G3",
                "game_number": "1",
                "league": "LCK",
                "league_group": "LCK",
                "series_start_date": "2025-01-20",
                "tournament_split": "Split 1",
                "season": "2025",
                "blue_team_id": "T1",
                "red_team_id": "T3",
                "blue_won": 0.0,
            },
            # Series 3 (2025-04-05, Split 2): T1 vs T2 (new split -> regression by r)
            {
                "series_id": "S3",
                "session": "1",
                "game_id": "G4",
                "game_number": "1",
                "league": "LCK",
                "league_group": "LCK",
                "series_start_date": "2025-04-05",
                "tournament_split": "Split 2",
                "season": "2025",
                "blue_team_id": "T1",
                "red_team_id": "T2",
                "blue_won": 1.0,
            },
            # Series 4 (2025-04-12, Split 2): T1 vs T3 (same split -> no extra regression)
            {
                "series_id": "S4",
                "session": "1",
                "game_id": "G5",
                "game_number": "1",
                "league": "LCK",
                "league_group": "LCK",
                "series_start_date": "2025-04-12",
                "tournament_split": "Split 2",
                "season": "2025",
                "blue_team_id": "T1",
                "red_team_id": "T3",
                "blue_won": 1.0,
            },
        ]
    )
    rosters = {
        "T1": ["P1_1", "P1_2", "P1_3", "P1_4", "P1_5"],
        "T2": ["P2_1", "P2_2", "P2_3", "P2_4", "P2_5"],
        "T3": ["P3_1", "P3_2", "P3_3", "P3_4", "P3_5"],
    }
    participants = _make_participants_for_games(
        games,
        rosters,
        extra_sub={("S1", "1", "G1", "T1"): "P1_SUB"},
    )
    return games, participants


def test_game2_gets_same_pre_series_ratings_as_game1():
    games, participants = _make_basic_synthetic_dataset()

    team_df = compute_per_game_team_elo(games, k=32.0, r=0.5)
    g1 = team_df.loc[team_df["game_id"] == "G1"].iloc[0]
    g2 = team_df.loc[team_df["game_id"] == "G2"].iloc[0]
    # Both teams start at 1500 before S1; game 2 swaps sides and must still be 1500 vs 1500
    assert g1["team_elo_blue"] == pytest.approx(BASE_RATING)
    assert g1["team_elo_red"] == pytest.approx(BASE_RATING)
    assert g2["team_elo_blue"] == pytest.approx(BASE_RATING)
    assert g2["team_elo_red"] == pytest.approx(BASE_RATING)

    # Now check a multi-game series AFTER teams already have non-equal ratings:
    # Add a Game 2 to S3 (where T1 and T2 have different pre-series ratings).
    extra_g4b = games.loc[games["game_id"] == "G4"].copy()
    extra_g4b["game_id"] = "G4B"
    extra_g4b["game_number"] = "2"
    extra_g4b["blue_team_id"] = "T2"
    extra_g4b["red_team_id"] = "T1"
    extra_g4b["blue_won"] = 0.0
    games_ext = pd.concat([games, extra_g4b], ignore_index=True)
    extra_p = participants.loc[participants["game_id"] == "G4"].copy()
    extra_p["game_id"] = "G4B"
    extra_p["side"] = extra_p["side"].map({"blue": "red", "red": "blue"})
    parts_ext = pd.concat([participants, extra_p], ignore_index=True)

    team_ext = compute_per_game_team_elo(games_ext, k=32.0, r=0.5)
    g4 = team_ext.loc[team_ext["game_id"] == "G4"].iloc[0]
    g4b = team_ext.loc[team_ext["game_id"] == "G4B"].iloc[0]
    assert g4["team_elo_blue"] != g4["team_elo_red"]
    # Sides swapped in G4B, so G4B's blue == G4's red and G4B's red == G4's blue
    assert g4b["team_elo_blue"] == pytest.approx(g4["team_elo_red"])
    assert g4b["team_elo_red"] == pytest.approx(g4["team_elo_blue"])

    lineup_ext = compute_per_game_lineup_elo(games_ext, parts_ext, k=32.0, r=0.5)
    lg4 = lineup_ext.loc[lineup_ext["game_id"] == "G4"].iloc[0]
    lg4b = lineup_ext.loc[lineup_ext["game_id"] == "G4B"].iloc[0]
    assert lg4b["lineup_elo_blue"] == pytest.approx(lg4["lineup_elo_red"])
    assert lg4b["lineup_elo_red"] == pytest.approx(lg4["lineup_elo_blue"])


def test_series_k_scaling_and_new_team_starts_at_league_mean():
    games, _ = _make_basic_synthetic_dataset()
    k = 32.0
    team_df = compute_per_game_team_elo(games, k=k, r=0.0)

    # After S1 (T1 beats T2 2-0 from 1500 vs 1500):
    # delta = K * (2 - 2 * 0.5) = +32 -> T1 = 1532, T2 = 1468, league mean = 1500.
    g3 = team_df.loc[team_df["game_id"] == "G3"].iloc[0]
    assert g3["team_elo_blue"] == pytest.approx(1532.0)
    # T3 is a new team -> starts at league mean (1500.0)
    assert g3["team_elo_red"] == pytest.approx(1500.0)

    # Now verify non-1500 league mean when a team moves from LTA into a new league LCS:
    cross_games = pd.DataFrame(
        [
            # LTA game: T1 beats T2 -> T1 = 1516, T2 = 1484
            {
                "series_id": "C1",
                "session": "1",
                "game_id": "CG1",
                "league_group": "LTA",
                "series_start_date": "2025-05-01",
                "tournament_split": "Split 2",
                "blue_team_id": "T1",
                "red_team_id": "T2",
                "blue_won": 1.0,
            },
            # LCS game 1: T1 (from LTA, regressed r=0 -> 1516) beats T_NEW1 (starts 1500)
            {
                "series_id": "C2",
                "session": "1",
                "game_id": "CG2",
                "league_group": "LCS",
                "series_start_date": "2026-01-24",
                "tournament_split": "Split 1 2026",
                "blue_team_id": "T1",
                "red_team_id": "T_NEW1",
                "blue_won": 1.0,
            },
            # LCS game 2: T1 vs T_NEW2 -> LCS now has T1 and T_NEW1 whose mean is 1508!
            {
                "series_id": "C3",
                "session": "1",
                "game_id": "CG3",
                "league_group": "LCS",
                "series_start_date": "2026-01-31",
                "tournament_split": "Split 1 2026",
                "blue_team_id": "T1",
                "red_team_id": "T_NEW2",
                "blue_won": 0.0,
            },
        ]
    )
    cross_df = compute_per_game_team_elo(cross_games, k=32.0, r=0.0)
    cg3 = cross_df.loc[cross_df["game_id"] == "CG3"].iloc[0]
    # Because C2 is zero-sum between T1 (1516) and T_NEW1 (1500), their post-C2 mean is 1508.0!
    assert cg3["team_elo_red"] == pytest.approx(1508.0)


def test_split_regression_exact_factor_and_no_double_regression():
    games, _ = _make_basic_synthetic_dataset()
    k = 32.0
    r = 0.5
    team_df = compute_per_game_team_elo(games, k=k, r=r)

    # After S1: T1 = 1532, T2 = 1468.
    # S2 (T1=1532 vs T3=1500, T3 wins):
    e_t1 = elo_expected_score(1532.0, 1500.0)
    t1_after_s2 = 1532.0 + k * (0.0 - e_t1)
    t3_after_s2 = 1500.0 - k * (0.0 - e_t1)
    t2_after_s2 = 1468.0
    # Mean of (T1, T2, T3) is still exactly 1500.0
    mu = (t1_after_s2 + t2_after_s2 + t3_after_s2) / 3.0
    assert mu == pytest.approx(1500.0)

    # Entering S3 (Split 2): both T1 and T2 regress halfway toward mu=1500
    g4 = team_df.loc[team_df["game_id"] == "G4"].iloc[0]
    t1_pre_s3 = (1.0 - r) * t1_after_s2 + r * mu
    t2_pre_s3 = (1.0 - r) * t2_after_s2 + r * mu
    assert g4["team_elo_blue"] == pytest.approx(t1_pre_s3)
    assert g4["team_elo_red"] == pytest.approx(t2_pre_s3)

    # After S3 (T1 wins): T1 updates; entering S4 (still Split 2), T1 must NOT regress again,
    # while T3 (entering Split 2 for the first time) DOES regress toward mu!
    e_s3 = elo_expected_score(t1_pre_s3, t2_pre_s3)
    t1_after_s3 = t1_pre_s3 + k * (1.0 - e_s3)
    t2_after_s3 = t2_pre_s3 - k * (1.0 - e_s3)
    mu_before_s4 = (t1_after_s3 + t2_after_s3 + t3_after_s2) / 3.0
    t3_pre_s4 = (1.0 - r) * t3_after_s2 + r * mu_before_s4

    g5 = team_df.loc[team_df["game_id"] == "G5"].iloc[0]
    assert g5["team_elo_blue"] == pytest.approx(t1_after_s3)
    assert g5["team_elo_red"] == pytest.approx(t3_pre_s4)


def test_lineup_mean_ignores_unused_sub_and_new_player_starts_at_team_mean():
    games, participants = _make_basic_synthetic_dataset()

    # Check active lineup extraction ignores the 6th unassigned substitute row
    lineups = extract_active_lineups(participants, require_five=True)
    assert "P1_SUB" not in lineups[("S1", "1", "G1", "T1")]
    assert len(lineups[("S1", "1", "G1", "T1")]) == 5

    # Modify S2 so T1 replaces P1_5 with rookie P_ROOKIE, and T2 trades P2_1 to T3
    p_mod = participants.copy()
    mask_rookie = (p_mod["game_id"] == "G3") & (p_mod["player_id"] == "P1_5")
    p_mod.loc[mask_rookie, "player_id"] = "P_ROOKIE"
    # On T3 in G3, replace P3_1 with veteran P2_1 (who has rating 1468 from S1!)
    mask_vet = (p_mod["game_id"] == "G3") & (p_mod["player_id"] == "P3_1")
    p_mod.loc[mask_vet, "player_id"] = "P2_1"

    lineup_df = compute_per_game_lineup_elo(games, p_mod, k=32.0, r=0.0)
    g3 = lineup_df.loc[lineup_df["game_id"] == "G3"].iloc[0]

    # T1 has 4 returning veterans at 1532 + 1 rookie who starts at their mean (1532) -> lineup mean = 1532
    assert g3["lineup_elo_blue"] == pytest.approx(1532.0)
    # T3 has 1 veteran P2_1 at 1468 + 4 rookies who start at T3's current known mean (1468) -> lineup mean = 1468
    assert g3["lineup_elo_red"] == pytest.approx(1468.0)

    # Also verify exact lineup mean when 5 known players have different ratings:
    # Build a 2-series fixture where T1 gets 3 players from a winner (1516) and 2 from a loser (1484).
    g_mix = pd.DataFrame(
        [
            {
                "series_id": "M1",
                "session": "1",
                "game_id": "MG1",
                "league_group": "LEC",
                "series_start_date": "2025-01-10",
                "tournament_split": "Winter",
                "blue_team_id": "TA",
                "red_team_id": "TB",
                "blue_won": 1.0,
            },
            {
                "series_id": "M2",
                "session": "1",
                "game_id": "MG2",
                "league_group": "LEC",
                "series_start_date": "2025-01-15",
                "tournament_split": "Winter",
                "blue_team_id": "TA",
                "red_team_id": "TB",
                "blue_won": 0.0,
            },
        ]
    )
    roles = ("TOP", "JUNGLE", "MID", "BOT", "SUPPORT")
    p_rows = []
    # M1: TA has A1..A5 (end at 1516), TB has B1..B5 (end at 1484)
    for role, pa, pb in zip(roles, [f"A{i}" for i in range(1, 6)], [f"B{i}" for i in range(1, 6)]):
        p_rows.append({"series_id": "M1", "session": "1", "game_id": "MG1", "team_id": "TA", "player_id": pa, "realized_role": role})
        p_rows.append({"series_id": "M1", "session": "1", "game_id": "MG1", "team_id": "TB", "player_id": pb, "realized_role": role})
    # M2: TA has A1, A2, A3 (1516) + B1, B2 (1484) -> mean = (3*1516 + 2*1484)/5 = 1503.2
    # TB has B3, B4, B5 (1484) + A4, A5 (1516) -> mean = (3*1484 + 2*1516)/5 = 1496.8
    for role, pa, pb in zip(roles, ["A1", "A2", "A3", "B1", "B2"], ["B3", "B4", "B5", "A4", "A5"]):
        p_rows.append({"series_id": "M2", "session": "1", "game_id": "MG2", "team_id": "TA", "player_id": pa, "realized_role": role})
        p_rows.append({"series_id": "M2", "session": "1", "game_id": "MG2", "team_id": "TB", "player_id": pb, "realized_role": role})
    mix_res = compute_per_game_lineup_elo(g_mix, pd.DataFrame(p_rows), k=32.0, r=0.0)
    mg2 = mix_res.loc[mix_res["game_id"] == "MG2"].iloc[0]
    assert mg2["lineup_elo_blue"] == pytest.approx(1503.2)
    assert mg2["lineup_elo_red"] == pytest.approx(1496.8)
    assert mg2["lineup_elo_diff"] == pytest.approx(6.4)


@pytest.mark.parametrize("cutoff", ["2025-01-10", "2025-01-20", "2025-04-05", "2025-04-12"])
@pytest.mark.parametrize("seed", [1, 42])
def test_future_shuffle_leaves_team_and_lineup_ratings_unchanged(cutoff, seed):
    games, participants = _make_basic_synthetic_dataset()

    # Baseline snapshots at cutoff
    base_team_snap = team_elo_asof(games, cutoff, k=32.0, r=0.5)
    base_lineup_snap = lineup_elo_asof(games, participants, cutoff, k=32.0, r=0.5)

    # Baseline per-game ratings for all games <= cutoff
    base_team_games = compute_per_game_team_elo(games, k=32.0, r=0.5)
    base_lineup_games = compute_per_game_lineup_elo(games, participants, k=32.0, r=0.5)

    # Shuffle all outcomes and team pairings on/after cutoff
    shuffled_games = future_shuffle_df(
        games,
        cutoff,
        columns=["blue_won", "tournament_split"],
        seed=seed,
    )
    # Also mutate outcomes strictly on/after cutoff (flip blue_won) to guarantee mutation
    future_mask = shuffled_games["series_start_date"] >= cutoff
    shuffled_games.loc[future_mask, "blue_won"] = 1.0 - games.loc[future_mask, "blue_won"]

    after_team_snap = team_elo_asof(shuffled_games, cutoff, k=32.0, r=0.5)
    after_lineup_snap = lineup_elo_asof(shuffled_games, participants, cutoff, k=32.0, r=0.5)
    pd.testing.assert_frame_equal(base_team_snap, after_team_snap)
    pd.testing.assert_frame_equal(base_lineup_snap, after_lineup_snap)

    # Per-game pre-series ratings on/before cutoff must be identical too!
    after_team_games = compute_per_game_team_elo(shuffled_games, k=32.0, r=0.5)
    after_lineup_games = compute_per_game_lineup_elo(shuffled_games, participants, k=32.0, r=0.5)
    le_mask = games["series_start_date"] <= cutoff
    # Keep tournament_split intact for games ON cutoff when checking per-game query
    shuffled_outcomes_only = games.copy()
    shuffled_outcomes_only.loc[future_mask, "blue_won"] = 1.0 - games.loc[future_mask, "blue_won"]
    after_team_games_o = compute_per_game_team_elo(shuffled_outcomes_only, k=32.0, r=0.5)
    after_lineup_games_o = compute_per_game_lineup_elo(shuffled_outcomes_only, participants, k=32.0, r=0.5)
    pd.testing.assert_frame_equal(
        base_team_games.loc[le_mask].reset_index(drop=True),
        after_team_games_o.loc[le_mask].reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        base_lineup_games.loc[le_mask].reset_index(drop=True),
        after_lineup_games_o.loc[le_mask].reset_index(drop=True),
    )
    # Strictly before cutoff must also match even when split labels >= cutoff were shuffled
    lt_mask = games["series_start_date"] < cutoff
    pd.testing.assert_frame_equal(
        base_team_games.loc[lt_mask].reset_index(drop=True),
        after_team_games.loc[lt_mask].reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        base_lineup_games.loc[lt_mask].reset_index(drop=True),
        after_lineup_games.loc[lt_mask].reset_index(drop=True),
    )


def test_same_day_two_series_no_same_day_leakage():
    games = pd.DataFrame(
        [
            {
                "series_id": "D1",
                "session": "1",
                "game_id": "G1",
                "league_group": "LEC",
                "series_start_date": "2025-02-01",
                "tournament_split": "Winter",
                "blue_team_id": "T1",
                "red_team_id": "T2",
                "blue_won": 1.0,
            },
            {
                "series_id": "D2",
                "session": "1",
                "game_id": "G2",
                "league_group": "LEC",
                "series_start_date": "2025-02-01",
                "tournament_split": "Winter",
                "blue_team_id": "T1",
                "red_team_id": "T3",
                "blue_won": 0.0,
            },
        ]
    )
    res = compute_per_game_team_elo(games, k=32.0, r=0.0)
    # Both D1 and D2 on 2025-02-01 must see T1 at 1500.0 (zero same-day leakage)
    assert res.loc[res["game_id"] == "G1", "team_elo_blue"].iloc[0] == pytest.approx(1500.0)
    assert res.loc[res["game_id"] == "G2", "team_elo_blue"].iloc[0] == pytest.approx(1500.0)


def test_vault_outcomes_never_read_in_build_ratings_asof_table():
    games, participants = _make_basic_synthetic_dataset()
    games_with_date = games.copy()
    games_with_date["date"] = games_with_date["series_start_date"] + "T12:00:00Z"
    games_with_date["split"] = games_with_date["tournament_split"]
    games_with_date["winner_team_id"] = np.where(
        games_with_date["blue_won"] == 1.0,
        games_with_date["blue_team_id"],
        games_with_date["red_team_id"],
    )
    assignment = pd.DataFrame(
        [
            {"series_id": "S1", "session": "1", "game_id": "G1", "league_group": "LCK", "series_start_date": "2025-01-10", "split": "train_only", "block": 1},
            {"series_id": "S1", "session": "1", "game_id": "G2", "league_group": "LCK", "series_start_date": "2025-01-10", "split": "train_only", "block": 1},
            {"series_id": "S2", "session": "1", "game_id": "G3", "league_group": "LCK", "series_start_date": "2025-01-20", "split": "tuning", "block": 3},
            {"series_id": "S3", "session": "1", "game_id": "G4", "league_group": "LCK", "series_start_date": "2025-04-05", "split": "vault", "block": pd.NA},
            {"series_id": "S4", "session": "1", "game_id": "G5", "league_group": "LCK", "series_start_date": "2025-04-12", "split": "vault", "block": pd.NA},
        ]
    )

    t_orig = build_ratings_asof_table(
        games_with_date, participants, assignment,
        team_k=32.0, team_r=0.5, lineup_k=32.0, lineup_r=0.5,
    )

    # Corrupt vault outcomes completely -> output table must be bit-for-bit identical!
    games_corrupt = games_with_date.copy()
    vault_mask = games_corrupt["series_id"].isin(["S3", "S4"])
    games_corrupt.loc[vault_mask, "winner_team_id"] = "INVALID_CORRUPTED"
    games_corrupt.loc[vault_mask, "blue_won"] = np.nan

    t_corrupt = build_ratings_asof_table(
        games_corrupt, participants, assignment,
        team_k=32.0, team_r=0.5, lineup_k=32.0, lineup_r=0.5,
    )
    pd.testing.assert_frame_equal(t_orig, t_corrupt)

    # Also confirm S4 (second vault series) did NOT learn from S3 (first vault series):
    # T1's rating in S4 must equal T1's rating in S3 (both strictly pre-vault window start!).
    r_s3 = t_orig.loc[t_orig["game_id"] == "G4", "team_elo_blue"].iloc[0]
    r_s4 = t_orig.loc[t_orig["game_id"] == "G5", "team_elo_blue"].iloc[0]
    assert r_s4 == pytest.approx(r_s3)


def test_shrunk_side_model_m2_formula_and_edge_cases():
    train = pd.DataFrame(
        {
            "league_group": ["LCK"] * 10 + ["LEC"] * 10,
            "season": ["2025"] * 20,
            "blue_won": [1.0] * 8 + [0.0] * 2 + [1.0] * 4 + [0.0] * 6,
        }
    )
    # Global: 12/20 = 0.6. With m=20: p0 = (12 + 10) / (20 + 20) = 0.55.
    # LCK_2025: (8 + 20*0.55) / (10 + 20) = 19/30.
    # Unseen LCS_2026: falls back to p0 = 0.55.
    m2 = ShrunkSideModel(shrinkage=20.0).fit(train)
    test = pd.DataFrame(
        {
            "league_group": ["LCK", "LEC", "LCS"],
            "season": ["2025", "2025", "2026"],
        }
    )
    preds = m2.predict(test)
    assert preds[0] == pytest.approx(19.0 / 30.0)
    assert preds[1] == pytest.approx((4.0 + 20.0 * 0.55) / 30.0)
    assert preds[2] == pytest.approx(0.55)

    # Infinite shrinkage recovers exact 0.5
    m2_inf = ShrunkSideModel(shrinkage=math.inf).fit(train)
    np.testing.assert_allclose(m2_inf.predict(test), 0.5)


def test_elo_recalibrated_and_combined_models_fit_predict_and_fold_harness():
    rng = np.random.default_rng(123)
    n_series = 60
    rows = []
    start = pd.Timestamp("2025-01-10")
    teams = ["T1", "T2", "T3", "T4"]
    true_strength = {"T1": 1.2, "T2": 0.4, "T3": -0.4, "T4": -1.2}
    for s in range(n_series):
        dt = (start + pd.Timedelta(days=s * 3)).strftime("%Y-%m-%d")
        t_a, t_b = rng.choice(teams, size=2, replace=False)
        for gnum in (1, 2, 3):
            bt, rt = (t_a, t_b) if gnum % 2 == 1 else (t_b, t_a)
            p_blue = 1.0 / (1.0 + math.exp(-(0.15 + true_strength[bt] - true_strength[rt])))
            won = float(rng.random() < p_blue)
            rows.append(
                {
                    "series_id": f"SER{s:03d}",
                    "session": "1",
                    "game_id": f"G{s:03d}_{gnum}",
                    "game_number": str(gnum),
                    "league": "LCK",
                    "split": "Split 1" if s < 30 else "Split 2",
                    "date": dt + "T12:00:00Z",
                    "season": "2025",
                    "blue_team_id": bt,
                    "red_team_id": rt,
                    "winner_team_id": bt if won == 1.0 else rt,
                    "blue_won": won,
                    "analysis_eligible": True,
                }
            )
    df = pd.DataFrame(rows)
    assignment = assign_splits(
        df, vault_fraction=0.20, target_block_size=24, train_only_blocks=2
    )
    merged = df.merge(
        assignment[["series_id", "session", "game_id", "league_group", "series_start_date"]],
        on=["series_id", "session", "game_id"],
    )
    non_vault_keys = set(assignment.loc[assignment["split"] != "vault", "series_id"])
    elo_df = compute_per_game_team_elo(
        merged[merged["series_id"].isin(non_vault_keys)],
        merged,
        k=32.0,
        r=0.25,
        split_col="split",
    )
    model_df = merged.merge(elo_df, on=["series_id", "session", "game_id"])

    # Categorize game number check
    cats = categorize_game_number(pd.Series(["1", "2", "3", "4", "5"]))
    assert list(cats) == ["1", "2", "3+", "3+", "3+"]

    # Evaluate M3 and M5 through the official rolling-origin harness
    m3_preds = evaluate_model_on_folds(
        lambda: EloRecalibratedModel("team_elo_diff", name="m3"),
        model_df,
        assignment,
        splits=("tuning", "confirmation"),
    )
    m5_preds = evaluate_model_on_folds(
        lambda: CombinedContextModel("team_elo_diff", side_shrinkage=100.0, name="m5"),
        model_df,
        assignment,
        splits=("tuning", "confirmation"),
    )
    assert len(m3_preds) == len(m5_preds) > 0
    assert (m3_preds["split"] != "vault").all()
    assert np.all((m3_preds["prediction"] > 0.0) & (m3_preds["prediction"] < 1.0))
    assert np.all((m5_preds["prediction"] > 0.0) & (m5_preds["prediction"] < 1.0))

    # Fitted M3 on training data must learn a positive Elo slope
    m3 = EloRecalibratedModel("team_elo_diff").fit(model_df[model_df["series_id"].isin(non_vault_keys)])
    assert m3.slope_ is not None and m3.slope_ > 0.0
