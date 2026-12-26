import json
from pathlib import Path

import pandas as pd
import zstandard

from src.build_tables import _compact_event, _minute_rows, _prepare_session, _replay_session, build_tables, merge_state


def _event(
    event_id,
    actor_type,
    actor_id,
    action,
    target_type,
    target_id,
    *,
    actor_state=None,
    target_state=None,
    series_state=None,
    full_state=False,
):
    return {
        "id": event_id,
        "type": f"{actor_type}-{action}-{target_type}",
        "includesFullState": full_state,
        "actor": {
            "type": actor_type,
            "id": actor_id,
            "state": actor_state or {"id": actor_id},
            "stateDelta": {"id": actor_id},
        },
        "action": action,
        "target": {
            "type": target_type,
            "id": target_id,
            "state": target_state or {"id": target_id},
            "stateDelta": {"id": target_id},
        },
        "seriesState": series_state,
    }


def _team(team_id, side, gold, xp, kills, *, won=False):
    return {
        "id": team_id,
        "name": team_id,
        "side": side,
        "money": gold,
        "totalMoneyEarned": gold,
        "experiencePoints": xp,
        "kills": kills,
        "structuresDestroyed": 1 if won else 0,
        "visionScore": 10,
        "won": won,
        "players": [
            {
                "id": f"player-{team_id}",
                "money": gold,
                "totalMoneyEarned": gold,
                "experiencePoints": xp,
                "kills": kills,
                "visionScore": 10,
            }
        ],
    }


def _series_state(game_id, seconds, *, finished=False):
    blue_won = finished
    teams = [
        _team("blue", "blue", 1000 + seconds, 2000 + seconds, int(seconds > 0), won=blue_won),
        _team("red", "red", 1000, 2000, 0),
    ]
    return {
        "id": "series-1",
        "format": "Best of 3",
        "finished": finished,
        "valid": True,
        "teams": [{"id": "blue", "won": blue_won}, {"id": "red", "won": False}],
        "games": [
            {
                "id": game_id,
                "sequenceNumber": 1,
                "started": True,
                "finished": finished,
                "clock": {"id": f"clock-{game_id}", "currentSeconds": seconds},
                "teams": teams,
                "draftActions": [],
            }
        ],
    }


def _feed_event_envelope(sequence, events):
    return {
        "id": f"transaction-{sequence}",
        "correlationId": f"correlation-{sequence}",
        "sequenceNumber": sequence,
        "seriesId": "series-1",
        "occurredAt": "2025-01-01T00:00:00Z",
        "events": events,
    }


def _session_start():
    return _event("feed-start", "grid", "grid", "started", "feed", "feed")


def _session_end():
    return _event("feed-end", "grid", "grid", "ended", "feed", "feed")


def _draft_event(number, action, character_id, side):
    return _event(
        f"draft-{number}",
        "team",
        side,
        action.removesuffix("-character"),
        "character",
        character_id,
        actor_state={"id": side, "side": side},
        target_state={"id": character_id, "name": character_id},
    )


def _game_event(action, game_id, state, *, full_state=False, event_id=None):
    return _event(
        event_id or f"game-{game_id}-{action}-{state['games'][0]['clock']['currentSeconds']}",
        "series",
        "series-1",
        action,
        "game",
        game_id,
        target_state={"id": game_id, "clock": state["games"][0]["clock"]},
        series_state=state,
        full_state=full_state,
    )


def _write_synthetic_data(root: Path):
    data_dir = root / "data"
    (data_dir / "lol").mkdir(parents=True)
    (data_dir / "meta").mkdir()

    pd.DataFrame(
        [
            {
                "title": "lol",
                "series_id": "series-1",
                "game_id": game_id,
                "game_number": game_number,
                "map": "Summoners Rift",
                "patch": "15.10",
                "started_at": "2025-01-01T00:00:00Z",
                "finished": "true",
                "winner_team_id": "blue",
                "team1_id": "blue",
                "team1_name": "Blue",
                "team1_side": "blue",
                "team1_score": "1",
                "team2_id": "red",
                "team2_name": "Red",
                "team2_side": "red",
                "team2_score": "0",
                "session": session,
                "session_valid": valid,
            }
            for game_id, game_number, session, valid in (
                ("game-1", 1, "1", "true"),
                ("game-2", 2, "2", "false"),
            )
        ]
    ).to_csv(data_dir / "meta" / "games.csv", index=False)
    pd.DataFrame(
        [
            {
                "title": "lol",
                "series_id": "series-1",
                "event": "LCS - Split A 2025",
                "stage": "Regular Season",
            }
        ]
    ).to_csv(data_dir / "lol" / "series.csv", index=False)
    pd.DataFrame(
        [
            {
                "title": "lol",
                "series_id": "series-1",
                "game_id": game_id,
                "game_number": game_number,
                "team_id": team_id,
                "team_name": team_id,
                "side": side,
                "player_id": f"player-{team_id}",
                "player_name": team_id,
                "character_id": f"character-{team_id}",
                "character_name": f"character-{team_id}",
                "participation_status": "active",
                "session": session,
            }
            for game_id, game_number, session in (("game-1", 1, "1"), ("game-2", 2, "2"))
            for team_id, side in (("blue", "blue"), ("red", "red"))
        ]
    ).to_csv(data_dir / "meta" / "rosters.csv", index=False)

    session_one = [_session_start()]
    session_one.append(_draft_event(0, "picked-character", "ghost-character", "blue"))
    session_one.append(_game_event("started", "ghost-game", _series_state("ghost-game", 0), full_state=True))
    session_one.append(_event("undo-ghost", "series", "series-1", "!started", "game", "ghost-game"))

    # One pick is undone and replaced; only ten picks should survive replay.
    undone_pick = _draft_event(1, "picked-character", "undone-character", "blue")
    session_one.extend(
        [
            undone_pick,
            _event(
                "undo-pick",
                "team",
                "blue",
                "!picked",
                "character",
                "undone-character",
                actor_state={"id": "blue", "side": "blue"},
                target_state={"id": "undone-character", "name": "undone-character"},
            ),
        ]
    )
    session_one.extend(
        _draft_event(number, "picked-character", f"pick-{number}", "blue" if number % 2 else "red")
        for number in range(10)
    )
    session_one.extend(
        _draft_event(number + 10, "banned-character", f"ban-{number}", "blue" if number % 2 else "red")
        for number in range(10)
    )

    initial = _series_state("game-1", 0)
    session_one.append(_game_event("started", "game-1", initial, full_state=True))
    partial_at_14 = {
        "id": "series-1",
        "games": [
            {
                "id": "game-1",
                "clock": {"id": "clock-game-1", "currentSeconds": 840},
                "teams": [_team("blue", "blue", 1840, 2840, 1), _team("red", "red", 1000, 2000, 0)],
            }
        ],
    }
    session_one.append(_game_event("updated", "game-1", partial_at_14))
    session_one.append(
        _game_event("ended", "game-1", _series_state("game-1", 1800, finished=True), full_state=True)
    )
    session_one.append(_session_end())

    session_two = [
        _session_start(),
        _draft_event(1, "picked-character", "session-two-pick", "blue"),
        _game_event("started", "game-2", _series_state("game-2", 0), full_state=True),
        _game_event("ended", "game-2", _series_state("game-2", 1200, finished=True), full_state=True),
        _session_end(),
    ]
    envelopes = []
    for session in (session_one, session_two):
        envelopes.extend(
            _feed_event_envelope(index, [event])
            for index, event in enumerate(session, start=1)
        )
    payload = "".join(json.dumps(envelope) + "\n" for envelope in envelopes).encode("utf-8")
    feed_path = data_dir / "lol" / "events_series-1_grid.jsonl.zst"
    feed_path.write_bytes(zstandard.ZstdCompressor().compress(payload))
    return data_dir


def test_merge_state_preserves_fields_missing_from_partial_updates():
    original = {
        "id": "series-1",
        "games": [
            {
                "id": "game-1",
                "clock": {"id": "clock-1", "currentSeconds": 10},
                "teams": [{"id": "blue", "money": 100, "players": [{"id": "p1", "kills": 2}]}],
            }
        ],
    }
    partial = {
        "id": "series-1",
        "games": [{"id": "game-1", "clock": {"id": "clock-1", "currentSeconds": 20}, "teams": [{"id": "blue", "money": 200}]}],
    }

    merged = merge_state(original, partial)

    assert merged["games"][0]["clock"]["currentSeconds"] == 20
    assert merged["games"][0]["teams"][0]["money"] == 200
    assert merged["games"][0]["teams"][0]["players"] == [{"id": "p1", "kills": 2}]


def test_build_tables_replays_undo_and_sessions_and_reports_15_minute_staleness(tmp_path):
    data_dir = _write_synthetic_data(tmp_path)
    output_dir = tmp_path / "derived"

    build_tables(data_dir, output_dir)

    games = pd.read_parquet(output_dir / "games.parquet")
    actions = pd.read_parquet(output_dir / "draft_actions.parquet")
    state_grid = pd.read_parquet(output_dir / "state_grid.parquet")
    exclusions = pd.read_csv(output_dir / "exclusion_log.csv")
    report = json.loads((output_dir / "data_quality_report.json").read_text(encoding="utf-8"))

    game_one = games.loc[games["game_id"] == "game-1"].iloc[0]
    assert game_one["patch"] == "15.10"
    assert bool(game_one["analysis_eligible"])
    assert set(games["game_id"]) == {"game-1"}
    assert set(actions["game_id"]) == {"game-1"}
    game_one_actions = actions.loc[actions["game_id"] == "game-1"]
    assert len(game_one_actions) == 20
    assert game_one_actions["action_type"].value_counts().to_dict() == {"pick": 10, "ban": 10}
    assert "undone-character" not in set(game_one_actions["champion_id"])
    assert "ghost-character" not in set(actions["champion_id"])
    assert "ghost-game" not in set(state_grid["game_id"])

    blue_at_15 = state_grid.loc[
        (state_grid["game_id"] == "game-1")
        & (state_grid["team_id"] == "blue")
        & (state_grid["minute"] == 15)
    ].iloc[0]
    assert blue_at_15["seconds_since_last_snapshot"] == 60
    assert report["snapshot_staleness"]["15"]["games_with_reading"] == 1
    assert report["snapshot_staleness"]["15"]["median_seconds"] == 60
    assert "session_valid=false" in set(exclusions["reason"])

    flags = pd.read_parquet(output_dir / "quality_flags.parquet")
    assert bool(flags.loc[0, "gold_15_available"])
    assert not bool(flags.loc[0, "gold_15_review_required"])
    assert not bool(flags.loc[0, "kill_events_match_final_team_kills"])
    coverage = pd.read_parquet(output_dir / "coverage_by_game.parquet")
    assert bool(coverage.loc[0, "state_grid.gold"])
    assert bool(coverage.loc[0, "participants.realized_role"])
    assert not bool(coverage.loc[0, "draft_actions.phase"])


def test_minute_grid_keeps_per_field_age_and_stops_at_game_end():
    snapshots = [
        {"seconds": 0, "order": 0, "team_id": "blue", "values": {"gold": 100, "kills": 0}},
        {"seconds": 840, "order": 1, "team_id": "blue", "values": {"kills": 1}},
    ]
    objectives = [{"type": "tower", "team_id": "blue", "clock_seconds": 840}]

    rows = _minute_rows(("series", "1", "game"), snapshots, 900, objectives)

    assert rows[-1]["minute"] == 15
    assert rows[-1]["gold"] == 100
    assert rows[-1]["gold_staleness_seconds"] == 900
    assert rows[-1]["kills_staleness_seconds"] == 60
    assert rows[-1]["seconds_since_last_snapshot"] == 60
    assert rows[-1]["towers"] == 1


def test_untimed_tower_does_not_produce_false_tower_counts():
    snapshots = [{"seconds": 0, "order": 0, "team_id": "blue", "values": {"gold": 100}}]
    objectives = [{"type": "tower", "team_id": "blue", "clock_seconds": None}]

    rows = _minute_rows(("series", "1", "game"), snapshots, 60, objectives)

    assert all(row["towers"] is None for row in rows)


def test_clock_regression_does_not_move_later_events_into_the_past():
    snapshots = [
        {"seconds": 0, "order": 0, "team_id": "blue", "values": {"gold": 100}},
        {"seconds": 960, "order": 1, "team_id": "blue", "values": {"gold": 200}},
        {"seconds": 840, "order": 2, "team_id": "blue", "values": {"gold": 300}},
    ]

    rows = _minute_rows(("series", "1", "game"), snapshots, 1020, [])

    assert rows[15]["gold"] == 100
    assert rows[16]["gold"] == 300
    assert rows[16]["gold_staleness_seconds"] == 120


def test_missing_feed_is_flagged_and_logged(tmp_path):
    data_dir = _write_synthetic_data(tmp_path)
    (data_dir / "lol" / "events_series-1_grid.jsonl.zst").unlink()
    output_dir = tmp_path / "derived"

    build_tables(data_dir, output_dir)

    games = pd.read_parquet(output_dir / "games.parquet")
    exclusions = pd.read_csv(output_dir / "exclusion_log.csv")
    assert not bool(games.loc[0, "analysis_eligible"])
    assert "game_start_not_observed" in set(exclusions["reason"])
    assert pd.read_parquet(output_dir / "state_grid.parquet").empty
    assert bool(pd.read_parquet(output_dir / "quality_flags.parquet").loc[0, "gold_15_review_required"])


def _compact_record(event_type, actor_type, actor_id, action, target_type, target_id, *, actor_side=None):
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
        "target_name": target_id,
        "target_state_type": None,
        "state": None,
        "delta": None,
        "full": False,
        "sequence": 1,
        "active": True,
        "game_id": None,
    }


def test_prepare_session_resolves_cross_game_repeat_ban_undo():
    records = [
        _compact_record("team-banned-character", "team", "blue", "banned", "character", "Azir", actor_side="blue"),
        _compact_record("series-started-game", "series", "series-1", "started", "game", "game-1"),
        _compact_record("team-banned-character", "team", "blue", "banned", "character", "Azir", actor_side="blue"),
        _compact_record("team-!banned-character", "team", "blue", "!banned", "character", "Azir", actor_side="blue"),
        _compact_record("team-banned-character", "team", "blue", "banned", "character", "Orianna", actor_side="blue"),
        _compact_record("series-started-game", "series", "series-1", "started", "game", "game-2"),
    ]

    diagnostics = _prepare_session(records)

    assert diagnostics["ambiguous_draft_undo_events"] == 0
    assert diagnostics["unmatched_draft_undo_events"] == 0
    assert records[0]["active"] is True and records[0]["game_id"] == "game-1"
    assert records[2]["active"] is False
    assert records[4]["active"] is True and records[4]["game_id"] == "game-2"


def test_prepare_session_resolves_post_rollback_draft_teardown():
    records = [
        _compact_record("team-banned-character", "team", "blue", "banned", "character", "Azir", actor_side="blue"),
        _compact_record("team-picked-character", "team", "blue", "picked", "character", "Ahri", actor_side="blue"),
        _compact_record("series-started-game", "series", "series-1", "started", "game", "game-1"),
        _compact_record("series-!started-game", "series", "series-1", "!started", "game", "game-1"),
        _compact_record("team-!picked-character", "team", "blue", "!picked", "character", "Ahri", actor_side="blue"),
        _compact_record("team-!banned-character", "team", "blue", "!banned", "character", "Azir", actor_side="blue"),
        _compact_record("team-banned-character", "team", "blue", "banned", "character", "Orianna", actor_side="blue"),
        _compact_record("series-started-game", "series", "series-1", "started", "game", "game-1"),
    ]

    diagnostics = _prepare_session(records)

    assert diagnostics["unmatched_draft_undo_events"] == 0
    assert diagnostics["ambiguous_draft_undo_events"] == 0
    assert diagnostics["resolved_post_rollback_draft_undos"] == 2
    assert records[6]["active"] is True and records[6]["game_id"] == "game-1"


def test_prepare_session_still_flags_genuine_unmatched_and_same_draft_ambiguous_undos():
    unmatched = [
        _compact_record("team-!banned-character", "team", "blue", "!banned", "character", "Azir"),
    ]
    diag_unmatched = _prepare_session(unmatched)
    assert diag_unmatched["unmatched_draft_undo_events"] == 1

    same_draft_ambiguous = [
        _compact_record("team-banned-character", "team", "blue", "banned", "character", "Azir"),
        _compact_record("team-banned-character", "team", "blue", "banned", "character", "Azir"),
        _compact_record("team-!banned-character", "team", "blue", "!banned", "character", "Azir"),
    ]
    diag_ambiguous = _prepare_session(same_draft_ambiguous)
    assert diag_ambiguous["ambiguous_draft_undo_events"] == 1


def test_replay_session_skips_clock_spike_over_one_hour_without_raising_high_water():
    game_key = ("series-1", "1", "game-1")
    events = [
        _game_event("started", "game-1", _series_state("game-1", 0), full_state=True),
        _game_event("updated", "game-1", _series_state("game-1", 1200)),
        # Glitch spike: +98,800 seconds (> 3,600s) then return to normal 1210s.
        _game_event("updated", "game-1", _series_state("game-1", 100000)),
        _game_event("updated", "game-1", _series_state("game-1", 1210)),
        _event(
            "kill-after-spike",
            "player",
            "player-blue",
            "killed",
            "player",
            "player-red",
            actor_state={"id": "player-blue", "teamId": "blue"},
            series_state=_series_state("game-1", 1500),
        ),
        _game_event("updated", "game-1", _series_state("game-1", 1790)),
        _game_event("ended", "game-1", _series_state("game-1", 1810, finished=True), full_state=True),
    ]
    records = [_compact_event(ev, idx) for idx, ev in enumerate(events, start=1)]

    result = _replay_session("series-1", 1, records, {game_key: {}}, {})

    assert result["diagnostics"]["clock_spikes"] == 1
    assert game_key not in result["clock_regressions"]
    assert result["durations"][game_key] == 1810
    kill = result["objectives"][game_key][0]
    assert kill["clock_seconds"] == 1500
    assert kill["effective_clock_seconds"] == 1500

    rows = _minute_rows(game_key, result["snapshots"][game_key], result["durations"][game_key], result["objectives"][game_key])
    blue_30 = next(r for r in rows if r["team_id"] == "blue" and r["minute"] == 30)
    assert blue_30["gold"] == 1000 + 1790
    assert blue_30["gold_staleness_seconds"] == 10


def test_replay_session_still_flags_ordinary_small_backward_clock_jump():
    game_key = ("series-1", "1", "game-1")
    events = [
        _game_event("started", "game-1", _series_state("game-1", 0), full_state=True),
        _game_event("updated", "game-1", _series_state("game-1", 910)),
        _game_event("updated", "game-1", _series_state("game-1", 895)),
        _game_event("ended", "game-1", _series_state("game-1", 1200, finished=True), full_state=True),
    ]
    records = [_compact_event(ev, idx) for idx, ev in enumerate(events, start=1)]

    result = _replay_session("series-1", 1, records, {game_key: {}}, {})

    assert result["diagnostics"]["clock_spikes"] == 0
    assert result["diagnostics"]["clock_regressions"] == 1
    assert game_key in result["clock_regressions"]
    snaps = [s for s in result["snapshots"][game_key] if s["team_id"] == "blue"]
    # The 895s snapshot keeps high-water effective_seconds = 910
    assert snaps[2]["seconds"] == 895
    assert snaps[2]["effective_seconds"] == 910


def test_build_tables_populates_roles_and_lane_swap_flags(tmp_path):
    """End-to-end synthetic check: 5v5 game with blue lane swap and normal red lanes."""
    data_dir = tmp_path / "data"
    (data_dir / "meta").mkdir(parents=True)
    (data_dir / "lol").mkdir(parents=True)

    pd.DataFrame(
        [
            {
                "series_id": "s-roles",
                "file": "lol/events_s-roles_grid.jsonl.zst",
                "event": "LCK - Split 1 2025",
                "scheduled_start": "2025-02-01T10:00:00Z",
            }
        ]
    ).to_csv(data_dir / "lol" / "series.csv", index=False)

    # Five games: g1..g4 normal lanes for both teams (establishes player/champion priors),
    # g5 blue TOP/BOT swap lanes while red stays normal.
    game_specs = [("g1", False), ("g2", False), ("g3", False), ("g4", False), ("g5", True)]
    pd.DataFrame(
        [
            {
                "title": "lol",
                "series_id": "s-roles",
                "session": "1",
                "session_valid": "true",
                "game_id": gid,
                "game_number": idx,
                "started_at": "2025-02-01T10:00:00Z",
                "patch": "15.2",
                "team1_id": "blue",
                "team1_side": "blue",
                "team2_id": "red",
                "team2_side": "red",
                "winner_team_id": "blue",
            }
            for idx, (gid, _) in enumerate(game_specs, start=1)
        ]
    ).to_csv(data_dir / "meta" / "games.csv", index=False)

    role_specs = [
        ("TOP", (1800, 13000), [], 110),
        ("JUNGLE", (4500, 9000), [{"id": "7dfff6bf-3991-31c7-8d03-ac1479e04fc0", "name": "Gustwalker Hatchling"}], 15),
        ("MID", (7400, 7400), [], 120),
        ("BOT", (13000, 1800), [], 115),
        ("SUPPORT", (12800, 2000), [{"id": "8ab7ac32-702d-3c63-8dea-be07300d075e", "name": "World Atlas"}], 18),
    ]
    roster_rows = []
    for gid, _ in game_specs:
        for side in ("blue", "red"):
            for r_idx, (role, _, _, _) in enumerate(role_specs):
                roster_rows.append(
                    {
                        "title": "lol",
                        "series_id": "s-roles",
                        "session": "1",
                        "game_id": gid,
                        "team_id": side,
                        "side": side,
                        "player_id": f"{side}-p{r_idx}",
                        "character_id": f"{side}-champ-{role}",
                        "participation_status": "active",
                    }
                )
    pd.DataFrame(roster_rows).to_csv(data_dir / "meta" / "rosters.csv", index=False)

    def _players_state(side, swap_tb=False):
        players = []
        for r_idx, (role, (px, py), items, cs) in enumerate(role_specs):
            pos = (px, py)
            if swap_tb and role == "TOP":
                pos = (13000, 1800)
            elif swap_tb and role == "BOT":
                pos = (1800, 13000)
            players.append(
                {
                    "id": f"{side}-p{r_idx}",
                    "money": 3000,
                    "totalMoneyEarned": 3000,
                    "experiencePoints": 4000,
                    "kills": 0,
                    "visionScore": 10,
                    "position": {"x": pos[0], "y": pos[1]},
                    "inventory": {"items": items},
                    "unitKills": [{"unitName": "minion", "count": cs}],
                }
            )
        return players

    def _state(gid, sec, *, swap_blue=False, finished=False):
        teams = [
            {
                "id": "blue", "name": "blue", "side": "blue",
                "money": 15000, "totalMoneyEarned": 15000, "experiencePoints": 20000,
                "kills": 0, "structuresDestroyed": 1 if finished else 0, "visionScore": 50,
                "won": finished, "players": _players_state("blue", swap_tb=swap_blue),
            },
            {
                "id": "red", "name": "red", "side": "red",
                "money": 15000, "totalMoneyEarned": 15000, "experiencePoints": 20000,
                "kills": 0, "structuresDestroyed": 0, "visionScore": 50,
                "won": False, "players": _players_state("red", swap_tb=False),
            },
        ]
        return {
            "id": "s-roles",
            "format": "Best of 3",
            "finished": finished,
            "valid": True,
            "teams": [{"id": "blue", "won": finished}, {"id": "red", "won": False}],
            "games": [
                {
                    "id": gid,
                    "sequenceNumber": 1 if gid == "g1" else 2,
                    "started": True,
                    "finished": finished,
                    "clock": {"id": f"clk-{gid}", "currentSeconds": sec},
                    "teams": teams,
                    "draftActions": [],
                }
            ],
        }

    events = [_session_start()]
    for gid, swap_blue in game_specs:
        for i in range(5):
            events.append(_event(f"{gid}-bb-{i}", "team", "blue", "banned", "character", f"ban-b-{i}", actor_state={"id": "blue", "side": "blue"}))
            events.append(_event(f"{gid}-rb-{i}", "team", "red", "banned", "character", f"ban-r-{i}", actor_state={"id": "red", "side": "red"}))
        for role, _, _, _ in role_specs:
            events.append(_event(f"{gid}-bp-{role}", "team", "blue", "picked", "character", f"blue-champ-{role}", actor_state={"id": "blue", "side": "blue"}))
            events.append(_event(f"{gid}-rp-{role}", "team", "red", "picked", "character", f"red-champ-{role}", actor_state={"id": "red", "side": "red"}))
        events.append(_event(f"{gid}-start", "series", "s-roles", "started", "game", gid, series_state=_state(gid, 0, swap_blue=swap_blue), full_state=True))
        for sec in (180, 300, 420, 540, 900):
            events.append(_event(f"{gid}-u-{sec}", "game", gid, "updated", "game", gid, series_state=_state(gid, sec, swap_blue=swap_blue)))
        events.append(_event(f"{gid}-end", "series", "s-roles", "ended", "game", gid, series_state=_state(gid, 1200, swap_blue=swap_blue, finished=True), full_state=True))
    events.append(_session_end())

    payload = "\n".join(json.dumps(_feed_event_envelope(i, [ev])) for i, ev in enumerate(events, start=1)) + "\n"
    with (data_dir / "lol" / "events_s-roles_grid.jsonl.zst").open("wb") as handle:
        handle.write(zstandard.ZstdCompressor().compress(payload.encode("utf-8")))

    output_dir = tmp_path / "derived"
    build_tables(data_dir, output_dir)

    games = pd.read_parquet(output_dir / "games.parquet")
    parts = pd.read_parquet(output_dir / "participants.parquet")
    actions = pd.read_parquet(output_dir / "draft_actions.parquet")

    assert parts["realized_role"].notna().all()
    assert parts["role_inference_confidence"].notna().all()
    expected_map = {f"{side}-p{i}": role for side in ("blue", "red") for i, (role, _, _, _) in enumerate(role_specs)}
    for row in parts.itertuples(index=False):
        assert row.realized_role == expected_map[row.player_id]

    picks = actions.loc[actions["action_type"] == "pick"]
    bans = actions.loc[actions["action_type"] == "ban"]
    assert picks["realized_role"].notna().all()
    assert bans["realized_role"].isna().all()
    for row in picks.itertuples(index=False):
        assert row.realized_role == expected_map[row.player_id]

    g1 = games.loc[games["game_id"] == "g1"].iloc[0]
    g5 = games.loc[games["game_id"] == "g5"].iloc[0]
    assert bool(g1["blue_lane_swap"]) is False
    assert bool(g1["red_lane_swap"]) is False
    assert bool(g5["blue_lane_swap"]) is True
    assert bool(g5["red_lane_swap"]) is False