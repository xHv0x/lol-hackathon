"""Unit tests for src/research/data_overview.py on synthetic data only."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.research.data_overview import (
    ROLE_ORDER,
    build_eligibility_waterfall,
    build_join_schema_table,
    build_overview_context,
    champion_pick_ban_summary,
    champion_picks_by_role,
    champion_support_summary,
    check_table_keys,
    filter_games,
    games_by_league_season_split,
    games_by_month_and_league,
    games_per_patch,
    games_per_team_with_roster_changes,
    gold_staleness_at_horizons,
    lane_swap_rate_by_league_season,
    load_overview_tables,
    minute_gold_coverage_and_survival,
    objectives_per_game_by_season,
    patch_sort_key,
    player_champion_pair_summary,
    player_representation_summary,
    quality_flag_cooccurrence,
    quality_flag_prevalence,
    summarize_missing_values,
    summarize_role_null_breakdown,
    summarize_table_dtypes,
    summarize_table_inventory,
    summarize_universe_and_splits,
)
from src.research.splits import build_and_save_splits


def _build_synthetic_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create a synthetic Stage 0 derived/ directory, splits, and meta/ CSVs."""
    derived_dir = tmp_path / "derived"
    derived_dir.mkdir(parents=True)
    splits_path = derived_dir / "research" / "splits" / "assignment.parquet"
    meta_dir = tmp_path / "data" / "meta"
    meta_dir.mkdir(parents=True)

    # 8 games across 4 series, 2 league groups (LCK 2025, LCS 2026), patches "15.2", "15.10", "16.1"
    # Game g2 has incomplete draft (draft_eligible=False), g4 has clock_regression=True.
    game_specs = [
        ("s1", "1", "g1", "LCK", "Spring 2025", "2025-02-01T10:00:00Z", "15.2", "2025", "t1", "t2", 1800, False, True, True, True, False),
        ("s1", "1", "g2", "LCK", "Spring 2025", "2025-02-01T11:00:00Z", "15.2", "2025", "t2", "t1", 1500, False, False, False, False, False),
        ("s2", "1", "g3", "LCK", "Summer 2025", "2025-06-10T10:00:00Z", "15.10", "2025", "t1", "t2", 2100, False, True, True, True, True),
        ("s3", "1", "g4", "LCK", "Summer 2025", "2025-08-20T10:00:00Z", "15.10", "2025", "t1", "t2", 1900, True, True, True, False, False),
        ("s4", "1", "g5", "LCS", "Spring 2026", "2026-02-15T18:00:00Z", "16.1", "2026", "t3", "t4", 1850, False, True, True, False, False),
        ("s4", "1", "g6", "LCS", "Spring 2026", "2026-02-15T19:00:00Z", "16.1", "2026", "t4", "t3", 1700, False, True, True, False, False),
        ("s5", "1", "g7", "LCS", "Summer 2026", "2026-08-30T18:00:00Z", "16.1", "2026", "t3", "t4", 2000, True, True, True, False, False),
    ]

    games_rows = []
    qf_rows = []
    cov_rows = []
    cons_rows = []
    part_rows = []
    da_rows = []
    sg_rows = []
    obj_rows = []

    champs = [
        ("c1", "Aatrox"),
        ("c2", "Lee Sin"),
        ("c3", "Orianna"),
        ("c4", "Jinx"),
        ("c5", "Nautilus"),
        ("c6", "Poppy"),
        ("c7", "Sejuani"),
        ("c8", "Azir"),
        ("c9", "Kai'Sa"),
        ("c10", "Rell"),
    ]
    ban_champs = [(f"b{i}", f"BanChamp{i}") for i in range(1, 11)]

    for idx, (sid, sess, gid, lg, tsplit, dt, patch, season, blue, red, dur, clk_reg, d_comp, d_elig, b_swap, r_swap) in enumerate(game_specs):
        games_rows.append(
            {
                "series_id": sid,
                "session": sess,
                "game_id": gid,
                "game_number": "1",
                "league": lg,
                "split": tsplit,
                "date": dt,
                "patch": patch,
                "season": season,
                "rule_regime": None,
                "blue_team_id": blue,
                "red_team_id": red,
                "winner_team_id": blue,
                "feed_winner_team_id": blue,
                "winner_matches_metadata": True,
                "duration_seconds": dur,
                "series_format": "best-of-3",
                "session_valid": True,
                "feed_game_observed": True,
                "clock_regression": clk_reg,
                "checkpoint_gold_disagreement": False,
                "checkpoint_xp_disagreement": True,
                "checkpoint_kills_disagreement": False,
                "checkpoint_vision_disagreement": True,
                "draft_picks": 10 if d_comp else 9,
                "draft_bans": 10,
                "draft_complete": d_comp,
                "undo_unresolved": True,
                "draft_undo_unresolved": False,
                "analysis_eligible": True,
                "blue_lane_swap": b_swap,
                "red_lane_swap": r_swap,
            }
        )
        qf_rows.append(
            {
                "series_id": sid,
                "session": sess,
                "game_id": gid,
                "analysis_eligible": True,
                "feed_game_observed": True,
                "clock_regression": clk_reg,
                "checkpoint_gold_disagreement": False,
                "checkpoint_xp_disagreement": True,
                "checkpoint_kills_disagreement": False,
                "checkpoint_vision_disagreement": True,
                "draft_complete": d_comp,
                "winner_matches_metadata": True,
                "undo_unresolved": True,
                "draft_undo_unresolved": False,
                "draft_eligible": d_elig,
                "gold_15_available": True,
                "gold_10_available": True,
                "gold_20_available": True,
                "player_gold_sum_matches_team": True,
                "player_kill_sum_matches_team": gid != "g4",
                "kill_events_match_final_team_kills": gid != "g4",
                "gold_15_review_required": clk_reg,
                "gold_10_review_required": clk_reg,
                "gold_20_review_required": clk_reg,
                "winner_available": True,
                "objective_timing_complete": True,
            }
        )
        cov_rows.append(
            {
                "series_id": sid,
                "session": sess,
                "game_id": gid,
                "league": lg,
                "season": season,
                "games.rule_regime": False,
            }
        )
        for tid in (blue, red):
            cons_rows.append(
                {
                    "series_id": sid,
                    "session": sess,
                    "game_id": gid,
                    "team_id": tid,
                    "player_gold_sum_matches_team": True,
                    "player_kill_sum_matches_team": gid != "g4",
                    "kill_events_match_final_team_kills": gid != "g4",
                }
            )

        # Participants: 5 per team. Team t1 swaps its TOP player in g3/g4 to create a roster change.
        # Champion c6 (Poppy) plays TOP in odd games and SUPPORT in even games -> meaningful flex.
        order_num = 1
        for side_idx, (tid, side) in enumerate(((blue, "blue"), (red, "red"))):
            for r_idx, role in enumerate(ROLE_ORDER):
                pid = f"{tid}_p{r_idx + 1}"
                if tid == "t1" and r_idx == 0 and gid in ("g3", "g4"):
                    pid = "t1_p1_sub"
                if side_idx == 0:
                    cid, cname = champs[r_idx]
                    # Make Poppy (c6) flex between SUPPORT (r_idx=4) and JUNGLE (r_idx=1)
                    if idx % 2 == 0 and r_idx == 4:
                        cid, cname = ("c6", "Poppy")
                    elif idx % 2 == 1 and r_idx == 1:
                        cid, cname = ("c6", "Poppy")
                else:
                    cid, cname = champs[5 + r_idx]
                    if idx % 2 == 0 and r_idx == 0:
                        cid, cname = ("c1", "Aatrox")
                part_rows.append(
                    {
                        "series_id": sid,
                        "session": sess,
                        "game_id": gid,
                        "team_id": tid,
                        "side": side,
                        "player_id": pid,
                        "champion_id": cid,
                        "realized_role": role,
                        "role_inference_confidence": 0.99,
                        "participation_status": "active",
                    }
                )
                da_rows.append(
                    {
                        "series_id": sid,
                        "session": sess,
                        "game_id": gid,
                        "order": order_num,
                        "phase": None,
                        "team_id": tid,
                        "side": side,
                        "action_type": "pick",
                        "champion_id": cid,
                        "champion_name": cname,
                        "known_actions_json": "[]",
                        "plausible_roles": None,
                        "flex": None,
                        "blind": None,
                        "counter": None,
                        "realized_role": role,
                        "player_id": pid,
                    }
                )
                order_num += 1

        # Add 1 inactive sub row on g1 and 1 extra active 6th row on g3 (both null role)
        if gid == "g1":
            part_rows.append(
                {
                    "series_id": sid,
                    "session": sess,
                    "game_id": gid,
                    "team_id": blue,
                    "side": "blue",
                    "player_id": "t1_inactive_sub",
                    "champion_id": "c1",
                    "realized_role": None,
                    "role_inference_confidence": None,
                    "participation_status": "inactive",
                }
            )
        if gid == "g3":
            part_rows.append(
                {
                    "series_id": sid,
                    "session": sess,
                    "game_id": gid,
                    "team_id": red,
                    "side": "red",
                    "player_id": "t2_extra_active",
                    "champion_id": "c10",
                    "realized_role": None,
                    "role_inference_confidence": None,
                    "participation_status": "active",
                }
            )

        # Add 10 bans (with null realized_role and player_id)
        for b_idx, (bcid, bcname) in enumerate(ban_champs):
            btid = blue if b_idx % 2 == 0 else red
            bside = "blue" if b_idx % 2 == 0 else "red"
            da_rows.append(
                {
                    "series_id": sid,
                    "session": sess,
                    "game_id": gid,
                    "order": order_num,
                    "phase": None,
                    "team_id": btid,
                    "side": bside,
                    "action_type": "ban",
                    "champion_id": bcid,
                    "champion_name": bcname,
                    "known_actions_json": "[]",
                    "plausible_roles": None,
                    "flex": None,
                    "blind": None,
                    "counter": None,
                    "realized_role": None,
                    "player_id": None,
                }
            )
            order_num += 1

        # State grid minutes 0..dur//60
        max_m = dur // 60
        for m in range(0, max_m + 1):
            for tid, side, stale in ((blue, "blue", 2), (red, "red", 5 if m == 15 else 1)):
                sg_rows.append(
                    {
                        "series_id": sid,
                        "session": sess,
                        "game_id": gid,
                        "team_id": tid,
                        "minute": m,
                        "side": side,
                        "towers": 0,
                        "seconds_since_last_snapshot": stale,
                        "gold": 2500 + m * 1500,
                        "gold_staleness_seconds": stale,
                        "xp": 0,
                        "xp_staleness_seconds": stale,
                        "kills": 0,
                        "kills_staleness_seconds": stale,
                        "vision_score": 0.0,
                        "vision_score_staleness_seconds": stale,
                        "structures_destroyed": 0,
                        "structures_destroyed_staleness_seconds": stale,
                    }
                )

        # Objectives: 1 elemental drake + 1 duplicate generic Dragon row per game; Atakhan only in 2025
        obj_rows.append(
            {
                "series_id": sid,
                "session": sess,
                "game_id": gid,
                "event_id": f"{gid}_e1",
                "clock_seconds": 400,
                "effective_clock_seconds": 400,
                "team_id": blue,
                "type": "dragon",
                "subtype": "InfernalDrake",
            }
        )
        obj_rows.append(
            {
                "series_id": sid,
                "session": sess,
                "game_id": gid,
                "event_id": f"{gid}_e2",
                "clock_seconds": 400,
                "effective_clock_seconds": 400,
                "team_id": blue,
                "type": "dragon",
                "subtype": "Dragon",
            }
        )
        if season == "2025":
            obj_rows.append(
                {
                    "series_id": sid,
                    "session": sess,
                    "game_id": gid,
                    "event_id": f"{gid}_e3",
                    "clock_seconds": 1200,
                    "effective_clock_seconds": 1200,
                    "team_id": blue,
                    "type": "atakhan",
                    "subtype": "VoraciousAtakhan",
                }
            )

    pd.DataFrame(games_rows).to_parquet(derived_dir / "games.parquet", index=False)
    pd.DataFrame(qf_rows).to_parquet(derived_dir / "quality_flags.parquet", index=False)
    pd.DataFrame(cov_rows).to_parquet(derived_dir / "coverage_by_game.parquet", index=False)
    pd.DataFrame(cons_rows).to_parquet(derived_dir / "consistency_checks.parquet", index=False)
    pd.DataFrame(part_rows).to_parquet(derived_dir / "participants.parquet", index=False)
    pd.DataFrame(da_rows).to_parquet(derived_dir / "draft_actions.parquet", index=False)
    pd.DataFrame(sg_rows).to_parquet(derived_dir / "state_grid.parquet", index=False)
    pd.DataFrame(obj_rows).to_parquet(derived_dir / "objectives.parquet", index=False)

    # Exclusion log with 2 distinct games across 3 rows (overlapping reason on ex2)
    pd.DataFrame(
        [
            {"series_id": "sx1", "session": "1", "game_id": "ex1", "reason": "session_valid=false"},
            {"series_id": "sx2", "session": "2", "game_id": "ex2", "reason": "session_valid=false"},
            {"series_id": "sx2", "session": "2", "game_id": "ex2", "reason": "series_2885343_nonprimary_session"},
        ]
    ).to_csv(derived_dir / "exclusion_log.csv", index=False)

    # Build splits using the single source of truth in src/research/splits.py
    build_and_save_splits(
        games_path=derived_dir / "games.parquet",
        output_path=splits_path,
        vault_fraction=0.20,
        target_block_size=2,
        train_only_blocks=1,
    )

    # Meta CSVs with trailing spaces to verify stripping
    pd.DataFrame(
        [
            {"title": "lol", "team_id": "t1", "name": "Alpha Squad "},
            {"title": "lol", "team_id": "t2", "name": "Beta Five"},
            {"title": "lol", "team_id": "t3", "name": "Cloud9 Kia "},
            {"title": "lol", "team_id": "t4", "name": "Delta Esports"},
        ]
    ).to_csv(meta_dir / "teams.csv", index=False)
    pd.DataFrame(
        [{"title": "lol", "player_id": "t1_p1", "name": "Loki "}]
    ).to_csv(meta_dir / "players.csv", index=False)
    pd.DataFrame(
        [{"title": "lol", "character_id": c[0], "name": f"{c[1]} "} for c in champs]
    ).to_csv(meta_dir / "characters.csv", index=False)
    pd.DataFrame(
        [{"title": "lol"} for _ in range(9)] + [{"title": "val"}]
    ).to_csv(meta_dir / "games.csv", index=False)

    return derived_dir, splits_path, tmp_path / "data"


def test_patch_sort_key_orders_text_naturally():
    patches = ["15.10", "15.2", "16.1", "15.1", "16.10", "15.9"]
    assert sorted(patches, key=patch_sort_key) == ["15.1", "15.2", "15.9", "15.10", "16.1", "16.10"]


def test_load_and_filter_games(tmp_path: Path):
    derived_dir, splits_path, data_dir = _build_synthetic_fixture(tmp_path)
    tables = load_overview_tables(derived_dir=derived_dir, splits_path=splits_path, data_dir=data_dir)

    assert len(tables.games) == 7
    assert "tournament_split" in tables.games.columns
    assert "eval_split" in tables.games.columns
    assert tables.team_names["t1"] == "Alpha Squad"
    assert tables.player_names["t1_p1"] == "Loki"
    assert tables.champion_names["c6"] == "Poppy"
    assert tables.meta_total_lol_games == 9

    # Vault assignment: LCK latest series s3 (g4) and LCS latest series s5 (g7) -> 2 vault games
    assert int(tables.games["is_vault"].sum()) == 2

    all_state = filter_games(tables, universe="state", include_vault=True)
    assert len(all_state) == 7

    dev_state = filter_games(tables, universe="state", include_vault=False)
    assert len(dev_state) == 5
    assert not dev_state["is_vault"].any()

    all_draft = filter_games(tables, universe="draft", include_vault=True)
    assert len(all_draft) == 6  # g2 excluded

    clean_clock = filter_games(tables, universe="state", include_vault=True, include_flagged_clock=False)
    assert len(clean_clock) == 5  # g4 and g7 excluded

    only_2025 = filter_games(tables, universe="state", include_vault=True, seasons=[2025])
    assert len(only_2025) == 4

    with pytest.raises(ValueError, match="universe"):
        filter_games(tables, universe="invalid")


def test_section1_inventory_joins_and_key_checks(tmp_path: Path):
    derived_dir, splits_path, data_dir = _build_synthetic_fixture(tmp_path)
    tables = load_overview_tables(derived_dir=derived_dir, splits_path=splits_path, data_dir=data_dir)

    inv = summarize_table_inventory(tables)
    assert len(inv) == 8
    assert set(inv["distinct_games"]) == {7}

    dtypes = summarize_table_dtypes(tables)
    assert len(dtypes) == 8

    joins = build_join_schema_table()
    assert len(joins) == 8

    keys = check_table_keys(tables)
    assert bool(keys["clean"].all())
    assert int(keys["duplicate_keys"].sum()) == 0
    assert int(keys["orphan_games"].sum()) == 0


def test_section2_and_section3_waterfall_and_missingness(tmp_path: Path):
    derived_dir, splits_path, data_dir = _build_synthetic_fixture(tmp_path)
    tables = load_overview_tables(derived_dir=derived_dir, splits_path=splits_path, data_dir=data_dir)

    wf = build_eligibility_waterfall(tables)
    by_step = dict(zip(wf["step"], wf["games_remaining"]))
    assert by_step["All GRID LoL games (meta/games.csv)"] == 9
    assert by_step["Valid sessions (session_valid=True)"] == 7
    assert by_step["State universe (analysis_eligible)"] == 7
    assert by_step["Draft universe (draft_eligible)"] == 6

    state_idx = int(wf.index[wf["step"] == "State universe (analysis_eligible)"][0])
    assert wf.loc[: state_idx - 1, "share_of_state_pct"].isna().all()
    assert wf.loc[state_idx:, "share_of_state_pct"].notna().all()
    assert float(wf.loc[state_idx, "share_of_state_pct"]) == 100.0

    univ = summarize_universe_and_splits(tables)
    assert int(univ.loc[univ["universe"].str.startswith("State"), "vault"].iloc[0]) == 2
    assert int(univ.loc[univ["universe"].str.startswith("Draft"), "total_games"].iloc[0]) == 6

    miss = summarize_missing_values(tables)
    empty_cols = set(miss.loc[miss["status"] == "completely_empty", "column"])
    assert {"rule_regime", "phase", "plausible_roles", "flex", "blind", "counter"}.issubset(empty_cols)

    role_bd = summarize_role_null_breakdown(tables)
    part_nulls = role_bd[(role_bd["table"] == "participants.parquet") & (role_bd["role_status"] == "null")]
    assert int(part_nulls["rows"].sum()) == 2  # 1 inactive + 1 extra active
    pick_nulls = role_bd[
        (role_bd["table"] == "draft_actions.parquet")
        & (role_bd["subgroup"] == "action_type=pick")
        & (role_bd["role_status"] == "null")
    ]
    assert pick_nulls.empty


def test_section4_time_teams_and_patches(tmp_path: Path):
    derived_dir, splits_path, data_dir = _build_synthetic_fixture(tmp_path)
    tables = load_overview_tables(derived_dir=derived_dir, splits_path=splits_path, data_dir=data_dir)
    ctx = build_overview_context(tables, universe="state", include_vault=True)

    monthly = games_by_month_and_league(ctx)
    assert int(monthly["total"].sum()) == 7

    lss = games_by_league_season_split(ctx)
    assert int(lss.loc[lss["league_group"] == "ALL", "total"].iloc[0]) == 7

    teams = games_per_team_with_roster_changes(ctx, tables)
    t1_row = teams[teams["team_id"] == "t1"].iloc[0]
    t2_row = teams[teams["team_id"] == "t2"].iloc[0]
    assert t1_row["team_name"] == "Alpha Squad"
    assert int(t1_row["distinct_players"]) == 6
    assert int(t1_row["distinct_lineups"]) == 2
    assert bool(t1_row["had_roster_change"]) is True
    # t2 has 1 extra unassigned active row in g3, which must not falsely count as a roster change
    assert int(t2_row["distinct_players"]) == 5
    assert bool(t2_row["had_roster_change"]) is False

    patches = games_per_patch(ctx)
    assert list(patches["patch"]) == ["15.2", "15.10", "16.1"]


def test_section5_champions_roles_and_players(tmp_path: Path):
    derived_dir, splits_path, data_dir = _build_synthetic_fixture(tmp_path)
    tables = load_overview_tables(derived_dir=derived_dir, splits_path=splits_path, data_dir=data_dir)
    ctx = build_overview_context(tables, universe="state", include_vault=True, min_support=5)

    champ_df = champion_pick_ban_summary(ctx, tables)
    assert not champ_df.empty
    supp = champion_support_summary(champ_df, min_support=5)
    assert supp["champions_picked"] > 0

    flex_df = champion_picks_by_role(ctx, tables)
    poppy = flex_df[flex_df["champion_id"] == "c6"].iloc[0]
    assert poppy["champion_name"] == "Poppy"
    assert int(poppy["SUPPORT"]) == 4
    assert int(poppy["JUNGLE"]) == 3
    assert bool(poppy["meaningful_flex"]) is True

    players_df, p_stats = player_representation_summary(ctx, tables)
    assert p_stats["total_player_games"] == 70  # 7 games * 10 assigned roles
    assert not players_df.empty

    buckets, counts, pair_stats = player_champion_pair_summary(ctx)
    assert int(buckets["total_picks"].sum()) == 70
    assert int(counts.sum()) == 70
    assert pair_stats["total_picks"] == 70


def test_section6_and_section7_coverage_objectives_swaps_and_flags(tmp_path: Path):
    derived_dir, splits_path, data_dir = _build_synthetic_fixture(tmp_path)
    tables = load_overview_tables(derived_dir=derived_dir, splits_path=splits_path, data_dir=data_dir)
    ctx_all = build_overview_context(tables, universe="state", include_vault=True)
    ctx_dev = build_overview_context(tables, universe="state", include_vault=False)

    cov = minute_gold_coverage_and_survival(ctx_all)
    m15 = cov[cov["minute"] == 15].iloc[0]
    assert int(m15["games_still_running"]) == 7
    assert int(m15["games_with_both_team_gold"]) == 7

    stale = gold_staleness_at_horizons(ctx_all, horizons=(10, 15, 20))
    s15 = stale[stale["horizon_min"] == 15].iloc[0]
    assert float(s15["median_seconds"]) == 5.0  # worse of (2, 5)
    assert int(s15["games_with_reading"]) == 7

    obj_df, diag = objectives_per_game_by_season(ctx_all)
    assert diag["generic_dragon_rows_excluded"] == 7
    assert diag["specific_dragon_rows_kept"] == 7
    drake_2025 = obj_df[(obj_df["objective_type"] == "dragon") & (obj_df["season"] == "2025")].iloc[0]
    assert float(drake_2025["events_per_game"]) == 1.0
    atakhan_2026 = obj_df[(obj_df["objective_type"] == "atakhan") & (obj_df["season"] == "2026")].iloc[0]
    assert float(atakhan_2026["events_per_game"]) == 0.0

    # Lane swaps: g1 blue=True, g3 blue=True & red=True -> 3 team-games out of 8 LCK 2025 team-games (37.5%)
    swaps_all = lane_swap_rate_by_league_season(ctx_all)
    lck_all = swaps_all[(swaps_all["league_group"] == "LCK") & (swaps_all["season"] == "2025")].iloc[0]
    assert int(lck_all["team_games"]) == 8
    assert int(lck_all["lane_swap_team_games"]) == 3
    assert float(lck_all["lane_swap_pct"]) == 37.5

    # Excluding vault removes g4 (LCK 2025) -> 6 LCK team-games, still 3 swaps -> 50.0%
    swaps_dev = lane_swap_rate_by_league_season(ctx_dev)
    lck_dev = swaps_dev[(swaps_dev["league_group"] == "LCK") & (swaps_dev["season"] == "2025")].iloc[0]
    assert int(lck_dev["team_games"]) == 6
    assert float(lck_dev["lane_swap_pct"]) == 50.0

    overall_qf, by_lg_qf = quality_flag_prevalence(ctx_all)
    cr_row = overall_qf[overall_qf["flag"] == "clock_regression"].iloc[0]
    assert int(cr_row["games_true"]) == 2
    assert not by_lg_qf.empty

    cooc = quality_flag_cooccurrence(ctx_all)
    assert int(cooc.loc["clock_regression", "clock_regression"]) == 2
    assert int(cooc.loc["clock_regression", "player_kill_sum_mismatch"]) == 1  # g4 has both
    assert int(cooc.loc["incomplete_draft", "incomplete_draft"]) == 1  # g2


def test_empty_parameter_selection_handles_all_sections_cleanly(tmp_path: Path):
    derived_dir, splits_path, data_dir = _build_synthetic_fixture(tmp_path)
    tables = load_overview_tables(derived_dir=derived_dir, splits_path=splits_path, data_dir=data_dir)

    # Synthetic fixture has LCK only in 2025 and LCS only in 2026 -> LCK x 2026 selects 0 games
    ctx = build_overview_context(
        tables,
        universe="state",
        include_vault=True,
        league_groups=["LCK"],
        seasons=[2026],
    )
    assert ctx.n_games == 0
    assert ctx.games.empty
    assert ctx.draft_actions.empty
    assert ctx.participants.empty
    assert ctx.objectives.empty
    assert ctx.state_grid.empty
    assert ctx.quality_flags.empty

    # Section 4 helpers
    monthly = games_by_month_and_league(ctx)
    assert monthly.empty
    lss = games_by_league_season_split(ctx)
    assert lss.empty
    teams_df = games_per_team_with_roster_changes(ctx, tables)
    assert teams_df.empty
    assert int(teams_df["had_roster_change"].sum()) == 0
    patches = games_per_patch(ctx)
    assert patches.empty

    # Section 5 helpers (including boolean masks & support checks)
    champ_df = champion_pick_ban_summary(ctx, tables)
    assert champ_df.empty
    assert champ_df[champ_df["distinct_games_picked"] > 0].empty
    supp = champion_support_summary(champ_df, min_support=20)
    assert supp["champions_in_draft"] == 0
    assert supp["champions_picked"] == 0

    role_df = champion_picks_by_role(ctx, tables)
    assert role_df.empty
    assert role_df[role_df["meaningful_flex"]].empty
    assert role_df[role_df["n_roles"] > 1].empty

    players_df, p_stats = player_representation_summary(ctx, tables)
    assert players_df.empty
    assert p_stats["n_players"] == 0

    pair_buckets, pair_counts, pair_stats = player_champion_pair_summary(ctx)
    assert pair_buckets.empty
    assert len(pair_counts) == 0
    assert pair_stats["n_pairs"] == 0

    # Section 6 helpers (including full diagnostics keys on empty objectives)
    cov = minute_gold_coverage_and_survival(ctx)
    assert cov.empty
    stale = gold_staleness_at_horizons(ctx, horizons=(10, 15, 20))
    assert stale.empty
    obj_df, obj_diag = objectives_per_game_by_season(ctx)
    assert obj_df.empty
    assert obj_diag == {
        "generic_dragon_rows_excluded": 0,
        "raw_dragon_rows": 0,
        "specific_dragon_rows_kept": 0,
    }
    swaps = lane_swap_rate_by_league_season(ctx)
    assert swaps.empty

    # Section 7 helpers
    overall_qf, by_lg_qf = quality_flag_prevalence(ctx)
    assert overall_qf.empty
    assert by_lg_qf.empty
    cooc = quality_flag_cooccurrence(ctx)
    assert cooc.empty
