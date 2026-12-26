"""Synthetic-data unit tests for src/research/feed_triage.py."""

from __future__ import annotations

import copy

import pandas as pd
import pytest

from src.build_tables import _prepare_session
from src.research.feed_triage import (
    BLUE_FIRST_ORDER,
    RED_FIRST_ORDER,
    classify_unresolved_draft_undos,
    compare_flagged_vs_clean,
    compute_g15_alternative_rule,
    compute_g15_current_rule,
    extract_clock_jumps,
    is_legal_draft_order,
    jump_touches_window,
    prepare_session_proposed,
)


def _make_record(
    event_type: str,
    actor_type: str,
    actor_id: str,
    action: str,
    target_type: str,
    target_id: str,
    *,
    actor_side: str | None = None,
    target_name: str | None = None,
) -> dict:
    return {
        "id": f"ev-{event_type}-{target_id}",
        "type": event_type,
        "action": action,
        "actor_type": actor_type,
        "actor_id": actor_id,
        "actor_team_id": None,
        "actor_side": actor_side,
        "target_type": target_type,
        "target_id": target_id,
        "target_name": target_name or target_id,
        "target_state_type": None,
        "state": {},
        "delta": None,
        "full": False,
        "sequence": 1,
        "active": True,
        "game_id": None,
    }


def test_extract_clock_jumps_and_window_overlap():
    assert extract_clock_jumps([0, 60, 120, 900, 1500]) == []

    jumps = extract_clock_jumps([100, 200, 190, 800, 910, 895, 1200, 1180])
    assert len(jumps) == 3
    assert jumps[0]["from_seconds"] == 200.0
    assert jumps[0]["to_seconds"] == 190.0
    assert jumps[0]["jump_size_seconds"] == 10.0
    assert jumps[0]["touches_13_17"] is False

    assert jumps[1]["from_seconds"] == 910.0
    assert jumps[1]["to_seconds"] == 895.0
    assert jumps[1]["jump_size_seconds"] == 15.0
    assert jumps[1]["touches_13_17"] is True

    assert jumps[2]["touches_13_17"] is False

    # Jump that straddles [780, 1020] completely
    assert jump_touches_window(1100, 700, 780, 1020) is True
    assert jump_touches_window(779, 750, 780, 1020) is False
    assert jump_touches_window(1050, 1021, 780, 1020) is False


def test_g15_current_vs_alternative_rule_on_regression_across_900():
    # Clock reaches 905s, then jumps back to 895s with updated gold values.
    snapshots = [
        {"order": 1, "seconds": 880, "effective_seconds": 880, "team_id": "B", "values": {"gold": 25000}},
        {"order": 2, "seconds": 880, "effective_seconds": 880, "team_id": "R", "values": {"gold": 24000}},
        {"order": 3, "seconds": 905, "effective_seconds": 905, "team_id": "B", "values": {"gold": 26500}},
        {"order": 4, "seconds": 905, "effective_seconds": 905, "team_id": "R", "values": {"gold": 24500}},
        {"order": 5, "seconds": 895, "effective_seconds": 905, "team_id": "B", "values": {"gold": 26000}},
        {"order": 6, "seconds": 895, "effective_seconds": 905, "team_id": "R", "values": {"gold": 24200}},
    ]
    cur = compute_g15_current_rule(snapshots, "B", "R", horizon_seconds=900)
    alt = compute_g15_alternative_rule(snapshots, "B", "R", horizon_seconds=900)

    # Current rule stops at high_water=880 (25000 - 24000 = 1000)
    assert cur["g15_current"] == 1000.0
    assert cur["blue_staleness_current"] == 20.0

    # Alternative rule includes raw seconds=895 (26000 - 24200 = 1800)
    assert alt["g15_alt"] == 1800.0
    assert alt["blue_staleness_alt"] == 5.0


def test_g15_rules_agree_when_regression_is_well_before_900():
    snapshots = [
        {"order": 1, "seconds": 300, "effective_seconds": 300, "team_id": "B", "values": {"gold": 8000}},
        {"order": 2, "seconds": 295, "effective_seconds": 300, "team_id": "B", "values": {"gold": 7900}},
        {"order": 3, "seconds": 899, "effective_seconds": 899, "team_id": "B", "values": {"gold": 25500}},
        {"order": 4, "seconds": 899, "effective_seconds": 899, "team_id": "R", "values": {"gold": 25000}},
        {"order": 5, "seconds": 910, "effective_seconds": 910, "team_id": "B", "values": {"gold": 26000}},
    ]
    cur = compute_g15_current_rule(snapshots, "B", "R", horizon_seconds=900)
    alt = compute_g15_alternative_rule(snapshots, "B", "R", horizon_seconds=900)
    assert cur["g15_current"] == 500.0
    assert alt["g15_alt"] == 500.0


def test_is_legal_draft_order_blue_and_red_first():
    blue_actions = [
        {"action_type": act, "side": side, "champion_id": f"c{i}"}
        for i, (act, side) in enumerate(BLUE_FIRST_ORDER)
    ]
    res_b = is_legal_draft_order(blue_actions)
    assert res_b["legal_draft"] is True
    assert res_b["order_variant"] == "blue_first"

    red_actions = [
        {"action_type": act, "side": side, "champion_id": f"c{i}"}
        for i, (act, side) in enumerate(RED_FIRST_ORDER)
    ]
    res_r = is_legal_draft_order(red_actions)
    assert res_r["legal_draft"] is True
    assert res_r["order_variant"] == "red_first"

    # Duplicate champion breaks legality
    dup_actions = copy.deepcopy(blue_actions)
    dup_actions[1]["champion_id"] = "c0"
    assert is_legal_draft_order(dup_actions)["legal_draft"] is False

    # Swapped order breaks legality
    bad_order = copy.deepcopy(blue_actions)
    bad_order[0], bad_order[1] = bad_order[1], bad_order[0]
    assert is_legal_draft_order(bad_order)["legal_draft"] is False


def test_proposed_undo_fix_resolves_cross_game_repeat_ban():
    # Game 1: Team A bans Azir, then Game 1 starts.
    # Game 2: Team A bans Azir again, then undoes it during Game 2's draft, then bans Orianna, then Game 2 starts.
    records = [
        _make_record("team-banned-character", "team", "T1", "banned", "character", "Azir", actor_side="blue"),
        _make_record("series-started-game", "series", "S1", "started", "game", "G1"),
        _make_record("team-banned-character", "team", "T1", "banned", "character", "Azir", actor_side="blue"),
        _make_record("team-!banned-character", "team", "T1", "!banned", "character", "Azir", actor_side="blue"),
        _make_record("team-banned-character", "team", "T1", "banned", "character", "Orianna", actor_side="blue"),
        _make_record("series-started-game", "series", "S1", "started", "game", "G2"),
    ]

    # build_tables._prepare_session now includes the F3-fix rule and resolves cleanly
    cur_recs = copy.deepcopy(records)
    cur_diag = _prepare_session(cur_recs)
    assert cur_diag["ambiguous_draft_undo_events"] == 0

    # Classifier labels it pending_1_plus_prior_game
    classified = classify_unresolved_draft_undos(records)
    assert len(classified) == 1
    assert classified[0]["pattern"] == "pending_1_plus_prior_game"
    assert classified[0]["n_pending_matches"] == 1
    assert classified[0]["n_prior_game_matches"] == 1

    # Proposed rule resolves cleanly: Game 1's Azir ban stays active, Game 2's Azir ban is undone, Orianna stays active
    prop_recs = copy.deepcopy(records)
    prop_diag = prepare_session_proposed(prop_recs)
    assert prop_diag["ambiguous_draft_undo_events"] == 0
    assert prop_diag["unmatched_draft_undo_events"] == 0
    assert prop_recs[0]["active"] is True and prop_recs[0]["game_id"] == "G1"
    assert prop_recs[2]["active"] is False
    assert prop_recs[4]["active"] is True and prop_recs[4]["game_id"] == "G2"


def test_proposed_undo_fix_resolves_post_rollback_teardown():
    # Game 1 draft + start, then series-!started-game rollback, then explicit teardown undos, then clean re-draft + start.
    records = [
        _make_record("team-banned-character", "team", "T1", "banned", "character", "Azir", actor_side="blue"),
        _make_record("team-picked-character", "team", "T1", "picked", "character", "Ahri", actor_side="blue"),
        _make_record("series-started-game", "series", "S1", "started", "game", "G1"),
        _make_record("series-!started-game", "series", "S1", "!started", "game", "G1"),
        _make_record("team-!picked-character", "team", "T1", "!picked", "character", "Ahri", actor_side="blue"),
        _make_record("team-!banned-character", "team", "T1", "!banned", "character", "Azir", actor_side="blue"),
        _make_record("team-banned-character", "team", "T1", "banned", "character", "Orianna", actor_side="blue"),
        _make_record("series-started-game", "series", "S1", "started", "game", "G1"),
    ]

    cur_recs = copy.deepcopy(records)
    cur_diag = _prepare_session(cur_recs)
    assert cur_diag["unmatched_draft_undo_events"] == 0

    classified = classify_unresolved_draft_undos(records)
    assert len(classified) == 2
    assert all(ev["pattern"] == "post_rollback_teardown" for ev in classified)

    prop_recs = copy.deepcopy(records)
    prop_diag = prepare_session_proposed(prop_recs)
    assert prop_diag["unmatched_draft_undo_events"] == 0
    assert prop_diag["ambiguous_draft_undo_events"] == 0
    assert prop_diag["resolved_post_rollback_draft_undos"] == 2
    assert prop_recs[6]["active"] is True and prop_recs[6]["game_id"] == "G1"


def test_proposed_undo_fix_still_flags_genuine_unmatched_and_pending_ambiguous():
    # Genuine unmatched: undo a ban that never happened
    recs_unmatched = [
        _make_record("team-!banned-character", "team", "T1", "!banned", "character", "Azir"),
    ]
    diag_u = prepare_session_proposed(copy.deepcopy(recs_unmatched))
    assert diag_u["unmatched_draft_undo_events"] == 1

    # Genuine pending ambiguity: two identical active bans in the SAME pending draft
    recs_ambig = [
        _make_record("team-banned-character", "team", "T1", "banned", "character", "Azir"),
        _make_record("team-banned-character", "team", "T1", "banned", "character", "Azir"),
        _make_record("team-!banned-character", "team", "T1", "!banned", "character", "Azir"),
    ]
    diag_a = prepare_session_proposed(copy.deepcopy(recs_ambig))
    assert diag_a["ambiguous_draft_undo_events"] == 1


def test_compare_flagged_vs_clean_excludes_vault_by_default():
    df = pd.DataFrame(
        [
            {
                "series_id": "S1", "session": "1", "game_id": "G1",
                "analysis_eligible": True, "clock_regression": False,
                "eval_split": "tuning", "league_group": "LCK", "season": "2025",
                "patch": "15.1", "series_start_date": "2025-02-01",
                "duration_minutes": 30.0, "blue_won": 1.0, "g15_grid": 1000.0,
            },
            {
                "series_id": "S2", "session": "1", "game_id": "G2",
                "analysis_eligible": True, "clock_regression": True,
                "eval_split": "confirmation", "league_group": "LCK", "season": "2025",
                "patch": "15.2", "series_start_date": "2025-03-01",
                "duration_minutes": 32.0, "blue_won": 0.0, "g15_grid": -500.0,
            },
            {
                "series_id": "S3", "session": "1", "game_id": "G3",
                "analysis_eligible": True, "clock_regression": True,
                "eval_split": "vault", "league_group": "LCK", "season": "2025",
                "patch": "15.3", "series_start_date": "2025-08-01",
                "duration_minutes": 40.0, "blue_won": 1.0, "g15_grid": 9999.0,
            },
        ]
    )
    res_no_vault = compare_flagged_vs_clean(df, include_vault=False)
    overall = res_no_vault["overall"].set_index("group")
    assert overall.loc["flagged", "n_games"] == 1
    assert overall.loc["flagged", "g15_mean"] == pytest.approx(-500.0)
    assert overall.loc["flagged", "blue_win_rate"] == pytest.approx(0.0)
