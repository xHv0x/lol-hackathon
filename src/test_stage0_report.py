import pandas as pd

from src.stage0_report import (
    build_funnel,
    consistency_summary,
    freshness_summary,
    freshness_verdict,
    open_problems,
)


def _key(game_id):
    return {"series_id": "series", "session": "1", "game_id": game_id}


def test_funnel_deduplicates_overlapping_exclusion_reasons_and_honors_draft_flag():
    games = pd.DataFrame([_key("g1"), _key("g2")])
    flags = pd.DataFrame(
        [
            {
                **_key("g1"),
                "analysis_eligible": True,
                "draft_eligible": True,
                "draft_complete": True,
                "draft_undo_unresolved": False,
            },
            {
                **_key("g2"),
                "analysis_eligible": True,
                "draft_eligible": False,
                "draft_complete": False,
                "draft_undo_unresolved": True,
            },
        ]
    )
    exclusions = pd.DataFrame(
        [
            {**_key("g3"), "reason": "session_valid=false"},
            {**_key("g3"), "reason": "series_2885343_nonprimary_session"},
        ]
    )

    result = build_funnel(games, flags, exclusions)

    assert result["source_total"] == 3
    assert result["valid"] == 2
    assert result["draft_usable"] == 1
    assert result["dropped"] == 1
    assert result["reason_overlap"] == 1
    assert result["draft_incomplete"] == 1
    assert result["draft_unresolved_undo"] == 1
    assert result["draft_reason_overlap"] == 1
    assert result["exclusion_reasons"]["games"].sum() == 2


def test_missing_draft_completeness_is_not_mislabeled_as_an_incomplete_draft():
    games = pd.DataFrame([_key("g1")])
    flags = pd.DataFrame(
        [
            {
                **_key("g1"),
                "analysis_eligible": True,
                "draft_eligible": False,
                "draft_complete": None,
                "draft_undo_unresolved": False,
            }
        ]
    )
    exclusions = pd.DataFrame(columns=[*list(_key("g1")), "reason"])

    result = build_funnel(games, flags, exclusions)

    assert result["draft_incomplete"] == 0
    assert result["other_draft_issue"] == 1


def test_freshness_uses_the_older_team_reading_and_counts_missing_pairs():
    games = pd.DataFrame(
        [
            {**_key("g1"), "analysis_eligible": True, "duration_seconds": 1800},
            {**_key("g2"), "analysis_eligible": True, "duration_seconds": 1800},
        ]
    )
    grid = pd.DataFrame(
        [
            {**_key("g1"), "team_id": "blue", "minute": 15, "gold": 10, "gold_staleness_seconds": 2},
            {**_key("g1"), "team_id": "red", "minute": 15, "gold": 11, "gold_staleness_seconds": 9},
            {**_key("g2"), "team_id": "blue", "minute": 15, "gold": 12, "gold_staleness_seconds": 1},
        ]
    )

    summary, observations = freshness_summary(games, grid)
    at_15 = summary.loc[summary["minute"] == 15].iloc[0]
    g1_age = observations.loc[(observations["minute"] == 15) & (observations["game_id"] == "g1"), "age_seconds"].iloc[0]

    assert g1_age == 9
    assert at_15["games_with_both_readings"] == 1
    assert at_15["games_missing_a_reading"] == 1
    verdict = freshness_verdict(summary)
    assert all(f"{horizon} minutes" in verdict for horizon in (10, 15, 20))
    assert "no freshness cutoff was set" in verdict


def test_consistency_counts_failures_and_unavailable_checks_separately():
    games = pd.DataFrame(
        [
            {**_key("g1"), "winner_matches_metadata": True},
            {**_key("g2"), "winner_matches_metadata": False},
            {**_key("g3"), "winner_matches_metadata": None},
        ]
    )
    checks = pd.DataFrame(
        [
            {**_key("g1"), "team_id": "blue", "player_gold_sum_matches_team": True, "player_kill_sum_matches_team": True, "kill_events_match_final_team_kills": True},
            {**_key("g1"), "team_id": "red", "player_gold_sum_matches_team": True, "player_kill_sum_matches_team": True, "kill_events_match_final_team_kills": True},
            {**_key("g2"), "team_id": "blue", "player_gold_sum_matches_team": True, "player_kill_sum_matches_team": False, "kill_events_match_final_team_kills": True},
            {**_key("g2"), "team_id": "red", "player_gold_sum_matches_team": True, "player_kill_sum_matches_team": True, "kill_events_match_final_team_kills": True},
            {**_key("g3"), "team_id": "blue", "player_gold_sum_matches_team": True, "player_kill_sum_matches_team": None, "kill_events_match_final_team_kills": True},
        ]
    )

    result = consistency_summary(games, checks).set_index("Check")
    kills = result.loc["Kills: player totals vs team total"]
    gold = result.loc["Gold: final player sums vs team total"]
    winner = result.loc["Winner: feed vs metadata"]

    assert (kills["Pass"], kills["Fail"], kills["Unavailable"]) == (1, 1, 1)
    assert (gold["Pass"], gold["Fail"], gold["Unavailable"]) == (2, 0, 1)
    assert (winner["Pass"], winner["Fail"], winner["Unavailable"]) == (1, 1, 1)


def test_unknown_feed_warning_is_reported_as_unmapped_not_silently_dropped():
    report = {
        "games_in_valid_sessions": 4,
        "games_with_clock_regression": 2,
        "games_with_incomplete_draft": 1,
        "snapshot_staleness": {"15": {"games_with_reading": 4, "games_eligible": 4}},
        "feed_diagnostics": {
            "new_pipeline_warning": {"occurrences": 3, "games_in_affected_sessions": 2},
        },
        "limitations": [
            "Gold is totalMoneyEarned, not unspent money; staleness is per field and the reported gold staleness is the worse team reading.",
            "When the clock moves backward, snapshots are not applied before the highest previously observed game time; flagged games need timing review.",
        ],
    }

    result = open_problems(report)
    warning = result.loc[result["Warning"] == "Feed diagnostic: new pipeline warning"].iloc[0]

    assert warning["Games affected"] == "2 / 4"
    assert "not documented" in warning["Meaning in plain words"]
    assert warning["Could affect G15?"] == "Unknown; review before using G15."

    gold_limit = result.loc[result["Warning"].str.startswith("Report limitation: Gold means")].iloc[0]
    clock_limit = result.loc[result["Warning"].str.startswith("Report limitation: After the clock")].iloc[0]
    assert gold_limit["Games affected"] == "4 / 4 G15 readings"
    assert clock_limit["Games affected"] == "2 / 4"