"""Synthetic-data unit tests for F2 realized-role inference (src/research/roles.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.research.roles import (
    ROLES,
    assign_team_roles_hungarian,
    classify_position_zone,
    infer_all_roles,
    is_jungle_item,
    is_support_item,
    summarize_champion_flex,
    summarize_known_players,
    summarize_lane_swaps,
    summarize_player_main_role,
    summarize_signal_agreement,
    summarize_signal_availability,
    summarize_single_role_champion_check,
    summarize_unresolved_games,
)


def _make_team_rows(
    game_id: str,
    team_id: str,
    side: str,
    player_prefix: str,
    *,
    swap_top_bot_pos: bool = False,
    missing_jg_item: bool = False,
    add_inactive_sub: bool = False,
) -> list[dict]:
    """Create 5 realistic synthetic player rows for one team."""
    # Canonical: p0=TOP, p1=JUNGLE, p2=MID, p3=BOT, p4=SUPPORT
    specs = [
        ("TOP", False, False, 0.85, 0.05, 0.05, 0.05, 110.0, 4800.0, 0, "champ_top"),
        ("JUNGLE", not missing_jg_item, False, 0.10, 0.15, 0.10, 0.65, 25.0, 4300.0, 3, "champ_jg"),
        ("MID", False, False, 0.05, 0.85, 0.05, 0.05, 120.0, 5000.0, 0, "champ_mid"),
        ("BOT", False, False, 0.05, 0.05, 0.85, 0.05, 125.0, 5100.0, 0, "champ_bot"),
        ("SUPPORT", False, True, 0.05, 0.05, 0.80, 0.10, 12.0, 3100.0, 0, "champ_sup"),
    ]
    rows = []
    for idx, (true_role, has_jg, has_sup, pt, pm, pb, pj, cs, gold, epic, champ) in enumerate(specs):
        if swap_top_bot_pos and true_role == "TOP":
            pt, pb = pb, pt
        elif swap_top_bot_pos and true_role == "BOT":
            pt, pb = pb, pt
        rows.append(
            {
                "series_id": "S1",
                "session": "1",
                "game_id": game_id,
                "team_id": team_id,
                "side": side,
                "player_id": f"{player_prefix}_{idx}",
                "champion_id": champ,
                "participation_status": "active",
                "observed_in_feed": True,
                "has_jungle_item": has_jg,
                "has_support_item": has_sup,
                "jungle_item_count": 1 if has_jg else 0,
                "support_item_count": 1 if has_sup else 0,
                "n_early_pos": 40,
                "pos_top_share": pt,
                "pos_mid_share": pm,
                "pos_bot_share": pb,
                "pos_jg_share": pj,
                "mean_x": 7000.0,
                "mean_y": 7000.0,
                "early_minion_kills": cs,
                "early_gold": gold,
                "epic_monster_kills": epic,
            }
        )
    if add_inactive_sub:
        rows.append(
            {
                "series_id": "S1",
                "session": "1",
                "game_id": game_id,
                "team_id": team_id,
                "side": side,
                "player_id": f"{player_prefix}_sub",
                "champion_id": "champ_sub",
                "participation_status": "inactive",
                "observed_in_feed": False,
                "has_jungle_item": False,
                "has_support_item": False,
                "jungle_item_count": 0,
                "support_item_count": 0,
                "n_early_pos": 0,
                "pos_top_share": np.nan,
                "pos_mid_share": np.nan,
                "pos_bot_share": np.nan,
                "pos_jg_share": np.nan,
                "mean_x": np.nan,
                "mean_y": np.nan,
                "early_minion_kills": np.nan,
                "early_gold": np.nan,
                "epic_monster_kills": 0,
            }
        )
    return rows


def test_item_classifiers_match_names_and_uuids():
    # Jungle companions by name and by UUID (even when name is missing)
    assert is_jungle_item(None, "Gustwalker Hatchling")
    assert is_jungle_item(None, "Scorchclaw Pup")
    assert is_jungle_item(None, "Mosstomper Seedling")
    assert is_jungle_item("7dfff6bf-3991-31c7-8d03-ac1479e04fc0", None)
    assert not is_jungle_item(None, "Doran's Blade")

    # Support items by name and by UUID (even when name is missing)
    assert is_support_item(None, "World Atlas")
    assert is_support_item(None, "Celestial Opposition")
    assert is_support_item(None, "Zaz'Zak's Realmspike")
    assert is_support_item("8ab7ac32-702d-3c63-8dea-be07300d075e", None)
    assert not is_support_item(None, "Control Ward")


def test_position_zone_classifier_geometry():
    # Fountains / bases excluded
    assert classify_position_zone(500, 500) is None
    assert classify_position_zone(14200, 14200) is None
    assert classify_position_zone(None, 5000) is None

    # Lanes & Jungle
    assert classify_position_zone(1800, 12000) == "TOP"
    assert classify_position_zone(7400, 7400) == "MID"
    assert classify_position_zone(12500, 2200) == "BOT"
    assert classify_position_zone(3800, 7800) == "JUNGLE"
    assert classify_position_zone(10000, 5500) == "JUNGLE"


def test_hungarian_assigns_one_player_per_role_and_finds_jg_sup():
    team = pd.DataFrame(_make_team_rows("G1", "T1", "blue", "P"))
    res = assign_team_roles_hungarian(team)

    assert set(res["realized_role"]) == set(ROLES)
    assert list(res["realized_role"]) == ["TOP", "JUNGLE", "MID", "BOT", "SUPPORT"]
    # Clear jungler (jungle item) and support (support item) have high confidence
    assert res.loc[1, "realized_role"] == "JUNGLE"
    assert res.loc[1, "role_inference_confidence"] > 0.95
    assert res.loc[4, "realized_role"] == "SUPPORT"
    assert res.loc[4, "role_inference_confidence"] > 0.95


def test_hungarian_handles_missing_jungle_item_via_positions_and_epics():
    team = pd.DataFrame(_make_team_rows("G1", "T1", "blue", "P", missing_jg_item=True))
    res = assign_team_roles_hungarian(team)
    assert set(res["realized_role"]) == set(ROLES)
    assert list(res["realized_role"]) == ["TOP", "JUNGLE", "MID", "BOT", "SUPPORT"]


def test_hungarian_leaves_inactive_6th_substitute_unassigned():
    team = pd.DataFrame(_make_team_rows("G1", "T1", "blue", "P", add_inactive_sub=True))
    res = assign_team_roles_hungarian(team)

    assigned = res.loc[res["realized_role"].notna()]
    assert len(assigned) == 5
    assert set(assigned["realized_role"]) == set(ROLES)
    assert pd.isna(res.loc[5, "realized_role"])
    assert pd.isna(res.loc[5, "role_inference_confidence"])


def test_infer_all_roles_resolves_lane_swap_with_player_prior():
    # 5 normal games + 1 game where TOP and BOT swap lanes in early positions
    rows = []
    for g in range(1, 6):
        rows.extend(_make_team_rows(f"G{g}", "T1", "blue", "B"))
        rows.extend(_make_team_rows(f"G{g}", "T2", "red", "R"))
    # Game 6: blue team lane-swaps TOP and BOT early positions
    rows.extend(_make_team_rows("G6", "T1", "blue", "B", swap_top_bot_pos=True))
    rows.extend(_make_team_rows("G6", "T2", "red", "R"))

    signals = pd.DataFrame(rows)
    inferred = infer_all_roles(signals)

    # Every team in every game gets 5 distinct roles
    per_team = inferred.groupby(["series_id", "session", "game_id", "team_id"])["realized_role"].nunique()
    assert (per_team == 5).all()

    # In Game 6 (lane swap), player B_0 (historically TOP) and B_3 (historically BOT)
    # should still be recovered as TOP and BOT via leave-one-game-out player prior + CS
    g6_blue = inferred.loc[(inferred["game_id"] == "G6") & (inferred["team_id"] == "T1")].set_index("player_id")
    assert g6_blue.loc["B_0", "realized_role"] == "TOP"
    assert g6_blue.loc["B_3", "realized_role"] == "BOT"
    assert g6_blue.loc["B_0", "player_prior_role"] == "TOP"
    assert g6_blue.loc["B_3", "player_prior_role"] == "BOT"


def test_real_role_swap_with_item_overrides_player_prior():
    # Player B_1 plays JUNGLE for 8 games, then swaps to SUPPORT (buys support item) in G9
    rows = []
    for g in range(1, 9):
        rows.extend(_make_team_rows(f"G{g}", "T1", "blue", "B"))
        rows.extend(_make_team_rows(f"G{g}", "T2", "red", "R"))
    g9_blue = _make_team_rows("G9", "T1", "blue", "B")
    # Swap player IDs between JUNGLE (index 1) and SUPPORT (index 4) in G9
    g9_blue[1]["player_id"], g9_blue[4]["player_id"] = g9_blue[4]["player_id"], g9_blue[1]["player_id"]
    rows.extend(g9_blue)
    rows.extend(_make_team_rows("G9", "T2", "red", "R"))

    inferred = infer_all_roles(pd.DataFrame(rows))
    g9 = inferred.loc[(inferred["game_id"] == "G9") & (inferred["team_id"] == "T1")].set_index("player_id")
    assert g9.loc["B_1", "realized_role"] == "SUPPORT"
    assert g9.loc["B_4", "realized_role"] == "JUNGLE"


def test_summary_helpers_on_synthetic_games():
    rows = []
    for g in range(1, 4):
        rows.extend(_make_team_rows(f"G{g}", "T1", "blue", "B"))
        rows.extend(_make_team_rows(f"G{g}", "T2", "red", "R"))
    # Make champ_top flex to MID in G3 on blue team
    signals = pd.DataFrame(rows)
    mask = (signals["game_id"] == "G3") & (signals["team_id"] == "T1") & (signals["player_id"] == "B_2")
    signals.loc[mask, "champion_id"] = "champ_top"

    games = pd.DataFrame(
        [
            {
                "series_id": "S1",
                "session": "1",
                "game_id": f"G{g}",
                "league": "LCK",
                "season": "2025",
                "draft_complete": True,
                "draft_undo_unresolved": False,
                "analysis_eligible": True,
            }
            for g in range(1, 4)
        ]
    )

    inferred = infer_all_roles(signals)
    avail = summarize_signal_availability(inferred)
    agree = summarize_signal_agreement(inferred)
    cov, reasons = summarize_unresolved_games(inferred, games)
    per_player, p_buckets = summarize_player_main_role(inferred)
    flex_sum, per_champ = summarize_champion_flex(inferred, min_secondary_picks=1, min_secondary_share=0.10)

    assert len(avail) == 6
    assert set(agree["role"]) == set(ROLES) | {"ALL"}
    assert agree.loc[agree["role"] == "ALL", "picks_n"].iloc[0] == 30
    assert cov.loc[cov["universe"].str.startswith("Draft"), "all_10_assigned_n"].iloc[0] == 3
    assert reasons.loc[reasons["reason"] == "resolved_confident", "state_games_n"].iloc[0] == 3
    assert (per_player["main_role_share"] == 1.0).all()
    assert p_buckets.loc[p_buckets["main_role_share_bucket"] == "100% single role", "players_n"].iloc[0] == 10
    assert per_champ.loc[per_champ["champion_id"] == "champ_top", "distinct_roles"].iloc[0] == 2
    assert flex_sum.loc[0, "champions_n"] == 1


def test_majority_lane_swap_team_resolved_by_champion_tb_profile_and_flagged():
    # Team T_SWAP swaps TOP/BOT in 7 of 10 games (>50%), mirroring LCK 2025 HLE/T1.
    # Normal teams play 10 non-swap games using the same TOP/BOT champions.
    rows = []
    for g in range(1, 11):
        rows.extend(_make_team_rows(f"GS{g}", "T_SWAP", "blue", "SW", swap_top_bot_pos=(g <= 7)))
        rows.extend(_make_team_rows(f"GS{g}", "T_NORM1", "red", "N1", swap_top_bot_pos=False))
    for g in range(1, 11):
        rows.extend(_make_team_rows(f"GN{g}", "T_NORM2", "blue", "N2", swap_top_bot_pos=False))
        rows.extend(_make_team_rows(f"GN{g}", "T_NORM3", "red", "N3", swap_top_bot_pos=False))

    inferred = infer_all_roles(pd.DataFrame(rows))
    sw = inferred.loc[inferred["team_id"] == "T_SWAP"]

    # SW_0 (true TOP) and SW_3 (true BOT) must NOT invert despite swapping 70% of games
    assert (sw.loc[sw["player_id"] == "SW_0", "realized_role"] == "TOP").all()
    assert (sw.loc[sw["player_id"] == "SW_3", "realized_role"] == "BOT").all()

    # lane_swap flag must be constant per team-game and True on GS1..GS7, False on GS8..GS10
    sw_flags = sw.groupby("game_id")["lane_swap"].unique()
    assert all(len(v) == 1 for v in sw_flags)
    for g in range(1, 8):
        assert bool(sw_flags[f"GS{g}"][0]) is True
    for g in range(8, 11):
        assert bool(sw_flags[f"GS{g}"][0]) is False


def test_external_check_summaries_on_synthetic_games():
    rows = []
    games_rows = []
    # 6 games in 2026 (no swaps, establishes pure TOP/BOT champions) + 4 games in 2025 (2 swapped)
    for g in range(1, 7):
        rows.extend(_make_team_rows(f"G26_{g}", "T1", "blue", "B"))
        rows.extend(_make_team_rows(f"G26_{g}", "T2", "red", "R"))
        games_rows.append(
            {
                "series_id": "S1",
                "session": "1",
                "game_id": f"G26_{g}",
                "league": "LEC",
                "season": "2026",
                "draft_complete": True,
                "draft_undo_unresolved": False,
                "analysis_eligible": True,
            }
        )
    for g in range(1, 5):
        rows.extend(_make_team_rows(f"G25_{g}", "T3", "blue", "K", swap_top_bot_pos=(g <= 2)))
        rows.extend(_make_team_rows(f"G25_{g}", "T4", "red", "L", swap_top_bot_pos=False))
        games_rows.append(
            {
                "series_id": "S1",
                "session": "1",
                "game_id": f"G25_{g}",
                "league": "LCK",
                "season": "2025",
                "draft_complete": True,
                "draft_undo_unresolved": False,
                "analysis_eligible": True,
            }
        )

    inferred = infer_all_roles(pd.DataFrame(rows))
    games = pd.DataFrame(games_rows)

    swap_df = summarize_lane_swaps(inferred, games)
    lck25 = swap_df.loc[(swap_df["league_group"] == "LCK") & (swap_df["season"] == "2025")].iloc[0]
    lec26 = swap_df.loc[(swap_df["league_group"] == "LEC") & (swap_df["season"] == "2026")].iloc[0]
    assert lck25["lane_swap_n"] == 2 and lck25["team_games_n"] == 8
    assert lec26["lane_swap_n"] == 0 and lec26["team_games_n"] == 12

    sr_df, sr_meta = summarize_single_role_champion_check(inferred, games, reference_season="2026", min_ref_picks=5)
    assert sr_meta["n_pure_top"] == 1 and sr_meta["n_pure_bot"] == 1
    assert (sr_df["other_lane_n"] == 0).all()

    p_map = {"K_0": "Zeus", "K_3": "Gumayusi", "B_2": "Caps"}
    kp_df = summarize_known_players(
        inferred, games, p_map, player_list=(("Zeus", "TOP"), ("Gumayusi", "BOT"), ("Caps", "MID"))
    )
    assert len(kp_df) == 3
    assert kp_df["matches_expected"].all()
