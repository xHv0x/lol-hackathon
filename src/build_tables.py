"""Build local stage-0 tables from the licensed GRID LoL event feeds."""

from __future__ import annotations

import argparse
import copy
import io
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import zstandard


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT.parent / "stl-hackathon-2026-grid-starter"
OUTPUT_DIR = ROOT / "derived"
TEAM_FIELDS = {
    "totalMoneyEarned": "gold",
    "experiencePoints": "xp",
    "kills": "kills",
    "visionScore": "vision_score",
    "structuresDestroyed": "structures_destroyed",
}
TEAM_STATE_KEYS = set(TEAM_FIELDS) | {"id", "side", "won", "name", "players"}
PLAYER_STATE_KEYS = {"id", "totalMoneyEarned", "kills", "character"}
GAME_STATE_KEYS = {"id", "clock", "started", "finished", "sequenceNumber", "teams"}
SERIES_STATE_KEYS = {"id", "format", "valid", "games"}
CLOCK_SPIKE_JUMP_SECONDS = 3600


def _merge_into(original, update):
    if isinstance(original, dict) and isinstance(update, dict):
        for key, value in update.items():
            if key in original:
                original[key] = _merge_into(original[key], value)
            else:
                original[key] = copy.deepcopy(value)
        return original
    if isinstance(original, list) and isinstance(update, list):
        if not update:
            return original
        if all(isinstance(item, dict) and "id" in item for item in update):
            indexes = {item.get("id"): i for i, item in enumerate(original) if isinstance(item, dict)}
            for item in update:
                item_id = item["id"]
                if item_id in indexes:
                    i = indexes[item_id]
                    original[i] = _merge_into(original[i], item)
                else:
                    indexes[item_id] = len(original)
                    original.append(copy.deepcopy(item))
            return original
    return copy.deepcopy(update)


def merge_state(original, update):
    """Merge a partial state by ID without treating absent fields as deletions."""
    return _merge_into(copy.deepcopy(original), update)


def _project_state(state):
    if not isinstance(state, dict):
        return None
    projected = {key: copy.deepcopy(state[key]) for key in SERIES_STATE_KEYS - {"games"} if key in state}
    if "games" in state:
        games = []
        for game in state["games"] or []:
            if not isinstance(game, dict):
                continue
            item = {key: copy.deepcopy(game[key]) for key in GAME_STATE_KEYS - {"teams"} if key in game}
            if "teams" in game:
                item["teams"] = []
                for team in game["teams"] or []:
                    if not isinstance(team, dict):
                        continue
                    team_item = {
                        key: copy.deepcopy(team[key]) for key in TEAM_STATE_KEYS - {"players"} if key in team
                    }
                    if "players" in team:
                        team_item["players"] = [
                            {key: copy.deepcopy(player[key]) for key in PLAYER_STATE_KEYS if key in player}
                            for player in team["players"] or []
                            if isinstance(player, dict)
                        ]
                    item["teams"].append(team_item)
            games.append(item)
        projected["games"] = games
    return projected


def _iter_envelopes(path):
    with path.open("rb") as compressed:
        with zstandard.ZstdDecompressor().stream_reader(compressed) as reader:
            with io.TextIOWrapper(reader, encoding="utf-8") as lines:
                for line in lines:
                    if line.strip():
                        yield json.loads(line)


def _compact_event(event, sequence):
    actor = event.get("actor") or {}
    target = event.get("target") or {}
    actor_state = actor.get("state") or {}
    target_state = target.get("state") or {}
    return {
        "id": event.get("id"),
        "type": event.get("type", ""),
        "action": event.get("action", ""),
        "actor_type": actor.get("type"),
        "actor_id": actor.get("id"),
        "actor_team_id": actor_state.get("teamId"),
        "actor_side": actor_state.get("side"),
        "target_type": target.get("type"),
        "target_id": target.get("id"),
        "target_name": target_state.get("name"),
        "target_state_type": target_state.get("type"),
        "state": _project_state(event.get("seriesState")),
        "delta": _project_state(event.get("seriesStateDelta")) if event.get("includesFullState") else None,
        "full": bool(event.get("includesFullState")),
        "sequence": sequence,
        "active": True,
        "game_id": None,
    }


def _signature(record, action=None):
    return (
        record["actor_type"],
        record["actor_id"],
        action if action is not None else record["action"],
        record["target_type"],
        record["target_id"],
    )


def _prepare_session(records):
    """Attach drafts to starts and match reversals within one feed session."""
    history = defaultdict(list)
    pending_history = defaultdict(list)
    rolled_back_drafts = defaultdict(list)
    pending = []
    current_game = None
    start_drafts = {}
    diagnostics = Counter()
    rolled_back = set()
    for index, record in enumerate(records):
        expected = f"{record['actor_type']}-{record['action']}-{record['target_type']}"
        if record["type"] != expected:
            diagnostics["event_type_violations"] += 1
        action = record["action"] or ""
        if action.startswith("!"):
            base_action = action[1:]
            sig = _signature(record, base_action)
            is_draft = record["actor_type"] == "team" and base_action in {"picked", "banned"}
            is_game_start = (
                record["actor_type"] == "series"
                and base_action == "started"
                and record["target_type"] == "game"
            )
            if is_draft:
                p_matches = pending_history[sig]
                while p_matches and not records[p_matches[-1]]["active"]:
                    p_matches.pop()
                if p_matches:
                    if len(p_matches) > 1:
                        diagnostics["ambiguous_undo_events"] += 1
                        diagnostics["ambiguous_draft_undo_events"] += 1
                    undone_index = p_matches.pop()
                    records[undone_index]["active"] = False
                    record["active"] = False
                    continue
                rb_matches = rolled_back_drafts[sig]
                if rb_matches:
                    rb_matches.pop()
                    diagnostics["resolved_post_rollback_draft_undos"] += 1
                    record["active"] = False
                    continue
            matches = history[sig]
            while matches and not records[matches[-1]]["active"]:
                matches.pop()
            if not matches:
                diagnostics["unmatched_undo_events"] += 1
                if is_draft:
                    diagnostics["unmatched_draft_undo_events"] += 1
                if is_game_start:
                    diagnostics["unmatched_game_start_undo_events"] += 1
            else:
                if len(matches) > 1:
                    diagnostics["ambiguous_undo_events"] += 1
                    if is_draft:
                        diagnostics["ambiguous_draft_undo_events"] += 1
                    if is_game_start:
                        diagnostics["ambiguous_game_start_undo_events"] += 1
                undone_index = matches.pop()
                undone = records[undone_index]
                undone["active"] = False
                if undone["type"] == "series-started-game":
                    game_id = undone["target_id"]
                    rolled_back.add(game_id)
                    for draft_index in start_drafts.get(undone_index, []):
                        if records[draft_index]["active"]:
                            records[draft_index]["active"] = False
                            rolled_back_drafts[_signature(records[draft_index])].append(draft_index)
                    for previous in records[undone_index:index]:
                        if previous["game_id"] == game_id:
                            previous["active"] = False
                    if current_game == game_id:
                        current_game = None
            record["active"] = False
            continue
        sig = _signature(record)
        history[sig].append(index)
        if record["type"] in {"team-picked-character", "team-banned-character"}:
            pending.append(index)
            pending_history[sig].append(index)
        elif record["type"] == "series-started-game":
            current_game = record["target_id"]
            start_drafts[index] = pending
            for draft_index in pending:
                records[draft_index]["game_id"] = current_game
            pending = []
            pending_history.clear()
            record["game_id"] = current_game
        else:
            record["game_id"] = current_game
    diagnostics["unattached_draft_actions"] += sum(records[index]["active"] for index in pending)
    diagnostics["rolled_back_games"] += len(rolled_back)
    return diagnostics


def _sessions(path, *, envelope_hook=None):
    session = 0
    records = []
    previous_sequence = None
    diagnostics = Counter()
    for envelope in _iter_envelopes(path):
        sequence = envelope.get("sequenceNumber")
        events = envelope.get("events") or []
        starts = any(event.get("type") == "grid-started-feed" for event in events)
        if starts:
            if records:
                diagnostics["missing_feed_end"] += 1
                yield session, records, diagnostics
            session += 1
            records, diagnostics, previous_sequence = [], Counter(), None
        elif session == 0:
            session = 1
            diagnostics["missing_feed_start"] += 1
        if envelope_hook is not None:
            envelope_hook(session, events)
        if sequence is not None and previous_sequence is not None and sequence <= previous_sequence:
            diagnostics["sequence_order_violations"] += 1
        if sequence is not None:
            previous_sequence = sequence
        records.extend(_compact_event(event, sequence) for event in events)
        if any(event.get("type") == "grid-ended-feed" for event in events):
            yield session, records, diagnostics
            records, diagnostics, previous_sequence = [], Counter(), None
    if records:
        diagnostics["missing_feed_end"] += 1
        yield session, records, diagnostics


def _key(row):
    return str(row["series_id"]), str(row["session"]), str(row["game_id"])


def _read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _truth(value):
    return str(value).strip().lower() in {"true", "1", "yes"}


def _league_and_split(event):
    parts = str(event).split(" - ", 1)
    return parts[0] or None, parts[1] if len(parts) > 1 else None


def _season(date):
    text = str(date)
    return text[:4] if re.match(r"^\d{4}", text) else None


def _minute_rows(game_key, snapshots, duration, objectives):
    snapshots = sorted(snapshots, key=lambda row: row["order"])
    high_water = 0
    timeline = []
    for snapshot in snapshots:
        high_water = max(high_water, snapshot.get("effective_seconds", snapshot["seconds"]))
        timeline.append((high_water, snapshot))
    if not snapshots or duration is None or duration < 0:
        return []
    values = defaultdict(dict)
    last_seen = defaultdict(dict)
    rows = []
    index = 0
    towers = Counter()
    tower_events = sorted(
        (event for event in objectives if event["type"] == "tower" and event["team_id"] and event["clock_seconds"] is not None),
        key=lambda event: event.get("effective_clock_seconds", event["clock_seconds"]),
    )
    towers_complete = not any(
        event["type"] == "tower" and (not event["team_id"] or event["clock_seconds"] is None)
        for event in objectives
    )
    tower_index = 0
    for minute in range(int(duration // 60) + 1):
        target = minute * 60
        while tower_index < len(tower_events) and tower_events[tower_index].get("effective_clock_seconds", tower_events[tower_index]["clock_seconds"]) <= target:
            towers[tower_events[tower_index]["team_id"]] += 1
            tower_index += 1
        while index < len(timeline) and timeline[index][0] <= target:
            snapshot = timeline[index][1]
            team_id = snapshot["team_id"]
            for field, value in snapshot["values"].items():
                if value is not None:
                    values[team_id][field] = value
                    last_seen[team_id][field] = snapshot["seconds"]
            index += 1
        for team_id, team_values in values.items():
            row = {
                "series_id": game_key[0],
                "session": game_key[1],
                "game_id": game_key[2],
                "team_id": team_id,
                "minute": minute,
                "side": team_values.get("side"),
                "towers": towers[team_id] if towers_complete else None,
            }
            for field in TEAM_FIELDS.values():
                row[field] = team_values.get(field)
                observed = last_seen[team_id].get(field)
                row[f"{field}_staleness_seconds"] = target - observed if observed is not None else None
            team_observed = [seen for field, seen in last_seen[team_id].items() if field != "side"]
            row["seconds_since_last_snapshot"] = target - max(team_observed) if team_observed else None
            rows.append(row)
    return rows


def _objective(record):
    event_type = record["type"]
    if event_type == "player-killed-player":
        return "kill", None
    if event_type == "player-destroyed-tower":
        return "tower", record["target_state_type"] or record["target_name"]
    if event_type.endswith("-destroyed-inhibitor") or event_type.endswith("-destroyed-fortifier"):
        return "inhibitor", record["target_state_type"] or record["target_name"]
    match = re.search(r"-completed-slay(.+)$", event_type, flags=re.IGNORECASE)
    if match:
        subtype = match.group(1)
        lower = subtype.lower()
        if "drake" in lower or "dragon" in lower:
            return "dragon", subtype
        for marker, category in (("voidgrub", "void_grub"), ("herald", "herald"), ("baron", "baron"), ("atakhan", "atakhan")):
            if marker in lower:
                return category, subtype
    return None


def _replay_session(series_id, session, records, game_lookup, roster_lookup):
    diagnostics = _prepare_session(records)
    state = {}
    snapshots = defaultdict(list)
    actions = defaultdict(list)
    objectives = defaultdict(list)
    observed_games = set()
    last_full = None
    format_name = None
    current_times = {}
    high_water_times = {}
    games_with_clock_regressions = set()
    checkpoint_mismatches = Counter()
    for order, record in enumerate(records):
        if not record["active"]:
            continue
        game_id = record["game_id"]
        game_key = (series_id, str(session), str(game_id)) if game_id is not None else None
        if record["type"] == "series-started-game" and game_key in game_lookup:
            observed_games.add(game_key)
        if game_key in game_lookup and record["type"] in {"team-picked-character", "team-banned-character"}:
            prior = actions[game_key]
            action_type = "pick" if record["type"] == "team-picked-character" else "ban"
            prior.append(
                {
                    "series_id": series_id,
                    "session": str(session),
                    "game_id": game_id,
                    "order": len(prior) + 1,
                    "phase": None,
                    "team_id": record["actor_id"],
                    "side": record["actor_side"],
                    "action_type": action_type,
                    "champion_id": record["target_id"],
                    "champion_name": record["target_name"],
                    "known_actions_json": json.dumps(
                        [{"team_id": a["team_id"], "action_type": a["action_type"], "champion_id": a["champion_id"]} for a in prior],
                        separators=(",", ":"),
                    ),
                    "plausible_roles": None,
                    "flex": None,
                    "blind": None,
                    "counter": None,
                    "realized_role": None,
                    "player_id": None,
                }
            )
        partial = record["state"]
        event_seconds = None
        if partial:
            if record["full"]:
                if state and record["delta"]:
                    expected = merge_state(state, record["delta"])
                    for game in partial.get("games", []):
                        for team in game.get("teams", []):
                            previous_game = next((g for g in expected.get("games", []) if g.get("id") == game.get("id")), {})
                            previous_team = next((t for t in previous_game.get("teams", []) if t.get("id") == team.get("id")), {})
                            for field in TEAM_FIELDS:
                                if field in previous_team and field in team and previous_team[field] != team[field]:
                                    checkpoint_mismatches[field] += 1
                state = copy.deepcopy(partial)
                last_full = copy.deepcopy(partial)
            else:
                _merge_into(state, partial)
            format_name = state.get("format") or format_name
            for game in partial.get("games", []):
                partial_game_id = game.get("id")
                key = (series_id, str(session), str(partial_game_id))
                if key not in game_lookup or partial_game_id != game_id:
                    continue
                clock = game.get("clock") or {}
                seconds = clock.get("currentSeconds")
                if not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or seconds < 0:
                    continue
                if key in current_times and (seconds - current_times[key]) > CLOCK_SPIKE_JUMP_SECONDS:
                    diagnostics["clock_spikes"] += 1
                    continue
                event_seconds = seconds
                if key in current_times and seconds < current_times[key]:
                    diagnostics["clock_regressions"] += 1
                    games_with_clock_regressions.add(key)
                current_times[key] = seconds
                high_water_times[key] = max(high_water_times.get(key, 0), seconds)
                for team in game.get("teams", []):
                    team_id = team.get("id")
                    if not team_id:
                        continue
                    values = {output: team[source] for source, output in TEAM_FIELDS.items() if source in team}
                    if "side" in team:
                        values["side"] = team["side"]
                    if values:
                        snapshots[key].append({"seconds": seconds, "effective_seconds": high_water_times[key], "team_id": team_id, "values": values, "order": order})
        if game_key in game_lookup:
            objective = _objective(record)
            if objective:
                team_id = record["actor_id"] if record["actor_type"] == "team" else record["actor_team_id"]
                if not team_id:
                    team_id = roster_lookup.get((game_key, record["actor_id"]))
                objectives[game_key].append(
                    {
                        "series_id": series_id,
                        "session": str(session),
                        "game_id": game_id,
                        "event_id": record["id"],
                        "clock_seconds": event_seconds,
                        "effective_clock_seconds": high_water_times.get(game_key) if event_seconds is not None else None,
                        "team_id": team_id,
                        "type": objective[0],
                        "subtype": objective[1],
                    }
                )
    final_games = {}
    if last_full:
        for game in last_full.get("games", []):
            key = (series_id, str(session), str(game.get("id")))
            winners = [team.get("id") for team in game.get("teams", []) if team.get("won") is True]
            final_games[key] = {
                "winner": winners[0] if len(winners) == 1 else None,
                "teams": game.get("teams", []),
                "finished": game.get("finished"),
            }
    diagnostics.update({f"checkpoint_mismatch_{field}": count for field, count in checkpoint_mismatches.items()})
    return {
        "diagnostics": diagnostics,
        "snapshots": snapshots,
        "actions": actions,
        "objectives": objectives,
        "observed_games": observed_games,
        "final_games": final_games,
        "durations": current_times,
        "clock_regressions": games_with_clock_regressions,
        "format": format_name,
    }


def _dataframe(rows, columns):
    return pd.DataFrame(rows, columns=columns)


def _write_parquet(rows, columns, path):
    _dataframe(rows, columns).to_parquet(path, index=False)


def build_tables(data_dir=None, output_dir=OUTPUT_DIR, series_limit=None):
    """Stream the indexed feeds and write all generated artifacts locally."""
    data_dir = Path(data_dir) if data_dir is not None else Path(os.environ.get("STL_DATA_DIR", DEFAULT_DATA_DIR))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    games_meta = _read_csv(data_dir / "meta" / "games.csv")
    rosters = _read_csv(data_dir / "meta" / "rosters.csv")
    index = _read_csv(data_dir / "lol" / "series.csv")
    games_meta = games_meta.loc[games_meta["title"].str.lower() == "lol"]
    rosters = rosters.loc[rosters["title"].str.lower() == "lol"]
    if series_limit is not None:
        if series_limit < 1:
            raise ValueError("series_limit must be at least one")
        selected = set(index["series_id"].head(series_limit))
        index = index.loc[index["series_id"].isin(selected)]
        games_meta = games_meta.loc[games_meta["series_id"].isin(selected)]
        rosters = rosters.loc[rosters["series_id"].isin(selected)]
    indexed = {row["series_id"]: row for row in index.to_dict("records")}
    game_lookup = {}
    exclusions = []
    for row in games_meta.to_dict("records"):
        key = _key(row)
        reasons = []
        if not _truth(row.get("session_valid")):
            reasons.append("session_valid=false")
        if key[0] == "2885343" and key[1] != "1":
            reasons.append("series_2885343_nonprimary_session")
        if reasons:
            exclusions.extend({"series_id": key[0], "session": key[1], "game_id": key[2], "reason": reason} for reason in reasons)
        else:
            if key in game_lookup:
                raise ValueError(f"Duplicate game/session metadata key: {key}")
            game_lookup[key] = row
    roster_rows = []
    roster_lookup = {}
    for row in rosters.to_dict("records"):
        key = _key(row)
        if key not in game_lookup:
            continue
        roster_lookup[(key, row["player_id"])] = row["team_id"]
        roster_rows.append(
            {
                "series_id": key[0], "session": key[1], "game_id": key[2],
                "team_id": row["team_id"], "side": row.get("side"),
                "player_id": row["player_id"], "champion_id": row.get("character_id"),
                "realized_role": None, "role_inference_confidence": None,
                "participation_status": row.get("participation_status"),
            }
        )

    from src.research.roles import RoleSignalAccumulator, infer_all_roles

    valid_keys_by_series = defaultdict(lambda: defaultdict(set))
    for key in game_lookup:
        valid_keys_by_series[key[0]][key[1]].add(key[2])
    role_accumulator = RoleSignalAccumulator(valid_keys_by_series)

    all_actions, all_objectives, grid_rows = [], [], []
    game_results, feed_diagnostics = {}, []
    series_ids = sorted({key[0] for key in game_lookup})
    for series_id in series_ids:
        index_row = indexed.get(series_id, {})
        relative = index_row.get("file") or f"lol/events_{series_id}_grid.jsonl.zst"
        feed_path = (data_dir / relative).resolve()
        if not feed_path.is_relative_to(data_dir.resolve()):
            raise ValueError("Series index contains a feed path outside the data directory")
        if not feed_path.is_file():
            feed_diagnostics.append({"series_id": series_id, "session": None, "issue": "missing_feed", "count": 1})
            continue
        hook = lambda sess, evs, sid=series_id: role_accumulator.process_events(sid, str(sess), evs)
        for session, records, session_diagnostics in _sessions(feed_path, envelope_hook=hook):
            keys_in_session = {key for key in game_lookup if key[0] == series_id and key[1] == str(session)}
            if not keys_in_session:
                continue
            result = _replay_session(series_id, session, records, game_lookup, roster_lookup)
            session_diagnostics.update(result["diagnostics"])
            for issue, count in session_diagnostics.items():
                if count:
                    feed_diagnostics.append({"series_id": series_id, "session": session, "issue": issue, "count": count})
            for key in keys_in_session:
                game_results[key] = {
                    "observed": key in result["observed_games"],
                    "duration": result["durations"].get(key),
                    "clock_regression": key in result["clock_regressions"],
                    "final": result["final_games"].get(key),
                    "format": result["format"],
                    "diagnostics": dict(session_diagnostics),
                }
                all_actions.extend(result["actions"].get(key, []))
                all_objectives.extend(result["objectives"].get(key, []))
                grid_rows.extend(_minute_rows(key, result["snapshots"].get(key, []), result["durations"].get(key), result["objectives"].get(key, [])))

    action_counts = Counter((a["series_id"], a["session"], a["game_id"], a["action_type"]) for a in all_actions)
    roster_by_pick = defaultdict(list)
    for participant in roster_rows:
        roster_by_pick[(participant["series_id"], participant["session"], participant["game_id"], participant["team_id"], participant["champion_id"])].append(participant["player_id"])
    for action in all_actions:
        key = (action["series_id"], action["session"], action["game_id"])
        if not action["side"]:
            meta = game_lookup[key]
            action["side"] = next((meta.get(f"team{i}_side") for i in (1, 2) if meta.get(f"team{i}_id") == action["team_id"]), None)
        players = roster_by_pick.get((*key, action["team_id"], action["champion_id"]), [])
        if action["action_type"] == "pick" and len(players) == 1:
            action["player_id"] = players[0]
    game_rows = []
    for key, meta in game_lookup.items():
        result = game_results.get(key, {})
        index_row = indexed.get(key[0], {})
        league, split = _league_and_split(index_row.get("event", ""))
        date = meta.get("started_at") or index_row.get("scheduled_start")
        final = result.get("final") or {}
        meta_winner = meta.get("winner_team_id") or None
        feed_winner = final.get("winner")
        winner_match = feed_winner == meta_winner if feed_winner and meta_winner else None
        picks = action_counts[(*key, "pick")]
        bans = action_counts[(*key, "ban")]
        sides = {meta.get(f"team{i}_side", "").lower(): meta.get(f"team{i}_id") for i in (1, 2)}
        diagnostics = result.get("diagnostics", {})
        if not result.get("observed"):
            exclusions.append({"series_id": key[0], "session": key[1], "game_id": key[2], "reason": "game_start_not_observed"})
        if winner_match is False:
            exclusions.append({"series_id": key[0], "session": key[1], "game_id": key[2], "reason": "winner_disagreement"})
        if winner_match is None:
            exclusions.append({"series_id": key[0], "session": key[1], "game_id": key[2], "reason": "winner_comparison_unavailable"})
        game_rows.append(
            {
                "series_id": key[0], "session": key[1], "game_id": key[2],
                "game_number": meta.get("game_number"), "league": league, "split": split,
                "date": date, "patch": meta.get("patch") or None, "season": _season(date),
                "rule_regime": None, "blue_team_id": sides.get("blue"), "red_team_id": sides.get("red"),
                "winner_team_id": meta_winner, "feed_winner_team_id": feed_winner,
                "winner_matches_metadata": winner_match, "duration_seconds": result.get("duration"),
                "series_format": result.get("format"), "session_valid": True,
                "feed_game_observed": bool(result.get("observed")),
                "clock_regression": result.get("clock_regression"),
                "checkpoint_gold_disagreement": bool(diagnostics.get("checkpoint_mismatch_totalMoneyEarned")) if result.get("observed") else None,
                "checkpoint_xp_disagreement": bool(diagnostics.get("checkpoint_mismatch_experiencePoints")) if result.get("observed") else None,
                "checkpoint_kills_disagreement": bool(diagnostics.get("checkpoint_mismatch_kills")) if result.get("observed") else None,
                "checkpoint_vision_disagreement": bool(diagnostics.get("checkpoint_mismatch_visionScore")) if result.get("observed") else None,
                "draft_picks": picks, "draft_bans": bans, "draft_complete": picks == 10 and bans == 10,
                "undo_unresolved": bool(diagnostics.get("unmatched_undo_events") or diagnostics.get("ambiguous_undo_events")),
                "draft_undo_unresolved": any(diagnostics.get(f"{kind}_{target}_undo_events") for kind in ("unmatched", "ambiguous") for target in ("draft", "game_start")),
                "analysis_eligible": bool(result.get("observed")) and winner_match is True,
            }
        )
    games = pd.DataFrame(game_rows)
    participant_columns = ["series_id", "session", "game_id", "team_id", "side", "player_id", "champion_id", "realized_role", "role_inference_confidence", "participation_status"]
    role_by_player = {}
    team_lane_swap = {}
    if not games.empty and roster_rows:
        participants_df = _dataframe(roster_rows, participant_columns)
        role_signals = role_accumulator.to_dataframe(participants_df)
        inferred_roles = infer_all_roles(role_signals)
        for row in inferred_roles.itertuples(index=False):
            role_val = row.realized_role if pd.notna(row.realized_role) else None
            conf_val = float(row.role_inference_confidence) if pd.notna(row.role_inference_confidence) else None
            role_by_player[(str(row.series_id), str(row.session), str(row.game_id), str(row.player_id))] = (role_val, conf_val)
            if role_val is not None:
                tkey = (str(row.series_id), str(row.session), str(row.game_id), str(row.team_id))
                team_lane_swap[tkey] = team_lane_swap.get(tkey, False) or bool(row.lane_swap)

    for participant in roster_rows:
        pkey = (str(participant["series_id"]), str(participant["session"]), str(participant["game_id"]), str(participant["player_id"]))
        role_info = role_by_player.get(pkey)
        if role_info is not None:
            participant["realized_role"] = role_info[0]
            participant["role_inference_confidence"] = role_info[1]

    for action in all_actions:
        if action["action_type"] == "pick" and action.get("player_id") is not None:
            pkey = (str(action["series_id"]), str(action["session"]), str(action["game_id"]), str(action["player_id"]))
            role_info = role_by_player.get(pkey)
            if role_info is not None:
                action["realized_role"] = role_info[0]

    for game_row in game_rows:
        gkey = (str(game_row["series_id"]), str(game_row["session"]), str(game_row["game_id"]))
        blue_tid = game_row.get("blue_team_id")
        red_tid = game_row.get("red_team_id")
        game_row["blue_lane_swap"] = team_lane_swap.get((*gkey, str(blue_tid))) if blue_tid is not None else None
        game_row["red_lane_swap"] = team_lane_swap.get((*gkey, str(red_tid))) if red_tid is not None else None

    games = pd.DataFrame(game_rows)
    actions_df = pd.DataFrame(all_actions)
    grid_df = pd.DataFrame(grid_rows)
    _write_outputs(output_dir, games, actions_df, roster_rows, all_objectives, grid_df, exclusions, feed_diagnostics, game_results)
    return output_dir


def _summary_staleness(games, grid, horizon):
    eligible = games.loc[games["analysis_eligible"]]
    available = grid.loc[grid["minute"] == horizon].merge(
        eligible[["series_id", "session", "game_id"]], on=["series_id", "session", "game_id"], how="inner"
    ) if not grid.empty else pd.DataFrame()
    game_staleness = []
    if not available.empty:
        for _, team_rows in available.groupby(["series_id", "session", "game_id"], dropna=False):
            gold = team_rows.loc[team_rows["gold"].notna() & team_rows["gold_staleness_seconds"].notna()]
            if len(gold["team_id"].unique()) == 2:
                game_staleness.append(float(gold["gold_staleness_seconds"].max()))
    return {
        "games_eligible": int(len(eligible)),
        "games_with_reading": len(game_staleness),
        "games_ended_before_horizon": int((pd.to_numeric(eligible["duration_seconds"], errors="coerce") < horizon * 60).sum()),
        "median_seconds": float(pd.Series(game_staleness).median()) if game_staleness else None,
        "p90_seconds": float(pd.Series(game_staleness).quantile(0.9)) if game_staleness else None,
        "max_seconds": max(game_staleness) if game_staleness else None,
    }


def _write_outputs(output_dir, games, actions, rosters, objectives, grid, exclusions, diagnostics, results):
    game_columns = ["series_id", "session", "game_id", "game_number", "league", "split", "date", "patch", "season", "rule_regime", "blue_team_id", "red_team_id", "winner_team_id", "feed_winner_team_id", "winner_matches_metadata", "duration_seconds", "series_format", "session_valid", "feed_game_observed", "clock_regression", "checkpoint_gold_disagreement", "checkpoint_xp_disagreement", "checkpoint_kills_disagreement", "checkpoint_vision_disagreement", "draft_picks", "draft_bans", "draft_complete", "undo_unresolved", "draft_undo_unresolved", "analysis_eligible", "blue_lane_swap", "red_lane_swap"]
    action_columns = ["series_id", "session", "game_id", "order", "phase", "team_id", "side", "action_type", "champion_id", "champion_name", "known_actions_json", "plausible_roles", "flex", "blind", "counter", "realized_role", "player_id"]
    participant_columns = ["series_id", "session", "game_id", "team_id", "side", "player_id", "champion_id", "realized_role", "role_inference_confidence", "participation_status"]
    objective_columns = ["series_id", "session", "game_id", "event_id", "clock_seconds", "effective_clock_seconds", "team_id", "type", "subtype"]
    grid_columns = ["series_id", "session", "game_id", "team_id", "minute", "side", "towers", "seconds_since_last_snapshot"]
    for field in TEAM_FIELDS.values():
        grid_columns.extend([field, f"{field}_staleness_seconds"])
    games = games.reindex(columns=game_columns)
    actions = actions.reindex(columns=action_columns)
    grid = grid.reindex(columns=grid_columns)
    games.to_parquet(output_dir / "games.parquet", index=False)
    actions.to_parquet(output_dir / "draft_actions.parquet", index=False)
    _write_parquet(rosters, participant_columns, output_dir / "participants.parquet")
    _write_parquet(objectives, objective_columns, output_dir / "objectives.parquet")
    grid.to_parquet(output_dir / "state_grid.parquet", index=False)
    _dataframe(exclusions, ["series_id", "session", "game_id", "reason"]).to_csv(output_dir / "exclusion_log.csv", index=False)
    _dataframe(diagnostics, ["series_id", "session", "issue", "count"]).to_csv(output_dir / "feed_diagnostics.csv", index=False)
    games[["series_id", "session", "game_id", "league", "season", "draft_picks", "draft_bans", "draft_complete"]].to_csv(output_dir / "draft_counts.csv", index=False)

    coverage = games[["series_id", "session", "game_id", "league", "season"]].copy()
    for field in game_columns:
        if field not in {"series_id", "session", "game_id", "league", "season"}:
            coverage[f"games.{field}"] = games[field].notna() & games[field].astype(str).ne("")
    keys = ["series_id", "session", "game_id"]
    for table_name, frame, columns in (
        ("draft_actions", actions, action_columns),
        ("participants", _dataframe(rosters, participant_columns), participant_columns),
        ("objectives", _dataframe(objectives, objective_columns), objective_columns),
        ("state_grid", grid, grid_columns),
    ):
        indexed_coverage = coverage.set_index(keys).index
        for field in columns:
            if field in keys:
                continue
            if frame.empty:
                coverage[f"{table_name}.{field}"] = False
            else:
                present = frame[field].notna() & frame[field].astype(str).ne("")
                by_game = frame[keys].assign(present=present).groupby(keys)["present"].any()
                coverage[f"{table_name}.{field}"] = by_game.reindex(indexed_coverage, fill_value=False).to_numpy()
    coverage.to_parquet(output_dir / "coverage_by_game.parquet", index=False)
    coverage_long = coverage.melt(id_vars=["series_id", "session", "game_id", "league", "season"], var_name="field", value_name="available")
    coverage_long.groupby(["league", "season", "field"], dropna=False)["available"].agg(games_with_field="sum", games_total="count").reset_index().to_csv(output_dir / "coverage_by_league_season.csv", index=False)

    flags = games[["series_id", "session", "game_id", "analysis_eligible", "feed_game_observed", "clock_regression", "checkpoint_gold_disagreement", "checkpoint_xp_disagreement", "checkpoint_kills_disagreement", "checkpoint_vision_disagreement", "draft_complete", "winner_matches_metadata", "undo_unresolved", "draft_undo_unresolved"]].copy()
    flags["draft_eligible"] = flags["analysis_eligible"] & flags["draft_complete"] & ~flags["draft_undo_unresolved"]
    for horizon in (15, 10, 20):
        available = grid.loc[(grid["minute"] == horizon) & grid["gold"].notna()] if not grid.empty else grid
        if not available.empty:
            counts = available.groupby(["series_id", "session", "game_id"])["team_id"].nunique()
            flags[f"gold_{horizon}_available"] = [counts.get((row.series_id, row.session, row.game_id), 0) == 2 for row in flags.itertuples()]
        else:
            flags[f"gold_{horizon}_available"] = False
    kill_events = Counter(
        (row["series_id"], row["session"], row["game_id"], row["team_id"])
        for row in objectives if row["type"] == "kill" and row["team_id"]
    )
    unknown_kill_team = {
        (row["series_id"], row["session"], row["game_id"])
        for row in objectives if row["type"] == "kill" and not row["team_id"]
    }
    consistency_rows = []
    for key, result in results.items():
        final = result.get("final") or {}
        for team in final.get("teams", []):
            players = team.get("players", [])
            team_gold = team.get("totalMoneyEarned")
            player_golds = [player.get("totalMoneyEarned") for player in players]
            team_kills = team.get("kills")
            player_kills = [player.get("kills") for player in players]
            consistency_rows.append(
                {
                    "series_id": key[0], "session": key[1], "game_id": key[2], "team_id": team.get("id"),
                    "player_gold_sum_matches_team": (sum(player_golds) == team_gold) if team_gold is not None and players and all(value is not None for value in player_golds) else None,
                    "player_kill_sum_matches_team": (sum(player_kills) == team_kills) if team_kills is not None and players and all(value is not None for value in player_kills) else None,
                    "kill_events_match_final_team_kills": (kill_events[(*key, team.get("id"))] == team_kills) if team_kills is not None and key not in unknown_kill_team and result.get("observed") else None,
                }
            )
    consistency_columns = ["player_gold_sum_matches_team", "player_kill_sum_matches_team", "kill_events_match_final_team_kills"]
    consistency = _dataframe(consistency_rows, ["series_id", "session", "game_id", "team_id", *consistency_columns])
    consistency.to_parquet(output_dir / "consistency_checks.parquet", index=False)
    for column in consistency_columns:
        by_game = consistency.groupby(keys)[column].agg(lambda values: bool(values.all()) if values.notna().all() and len(values) == 2 else None)
        flags[column] = by_game.reindex(flags.set_index(keys).index).to_numpy()
    for horizon in (15, 10, 20):
        flags[f"gold_{horizon}_review_required"] = (
            flags["analysis_eligible"].ne(True)
            | flags[f"gold_{horizon}_available"].ne(True)
            | flags["clock_regression"].ne(False)
            | flags["checkpoint_gold_disagreement"].ne(False)
            | flags["player_gold_sum_matches_team"].ne(True)
        )
    flags["winner_available"] = games["winner_team_id"].notna()
    incomplete_objectives = {
        (row["series_id"], row["session"], row["game_id"])
        for row in objectives if row["clock_seconds"] is None or not row["team_id"]
    }
    flags["objective_timing_complete"] = [
        (game.series_id, game.session, game.game_id) not in incomplete_objectives
        for game in flags.itertuples()
    ]
    flags.to_parquet(output_dir / "quality_flags.parquet", index=False)
    duration = pd.to_numeric(games["duration_seconds"], errors="coerce").dropna()
    outliers = []
    if not duration.empty:
        q1, q3 = duration.quantile([0.25, 0.75])
        lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        outliers = games.loc[(pd.to_numeric(games["duration_seconds"], errors="coerce") < lower) | (pd.to_numeric(games["duration_seconds"], errors="coerce") > upper), ["series_id", "session", "game_id", "duration_seconds"]].to_dict("records")
    _dataframe(outliers, ["series_id", "session", "game_id", "duration_seconds"]).to_csv(output_dir / "duration_outliers.csv", index=False)

    diagnostic_summary = {}
    for issue in {row["issue"] for row in diagnostics}:
        affected = [row for row in diagnostics if row["issue"] == issue]
        affected_games = games.loc[
            [any(row["series_id"] == game.series_id and (row["session"] is None or str(row["session"]) == game.session) for row in affected) for game in games.itertuples()]
        ]
        diagnostic_summary[issue] = {
            "occurrences": sum(row["count"] for row in affected),
            "games_in_affected_sessions": len(affected_games),
        }
    exclusion_summary = {
        reason: len({(row["series_id"], row["session"], row["game_id"]) for row in exclusions if row["reason"] == reason})
        for reason in {row["reason"] for row in exclusions}
    }
    report = {
        "games_in_valid_sessions": int(len(games)),
        "games_analysis_eligible": int(games["analysis_eligible"].fillna(False).sum()),
        "games_excluded": len({(row["series_id"], row["session"], row["game_id"]) for row in exclusions}),
        "games_observed_in_feed": int(games["feed_game_observed"].fillna(False).sum()),
        "games_with_incomplete_draft": int((~games["draft_complete"].fillna(False)).sum()),
        "games_with_winner_disagreement": int(games["winner_matches_metadata"].eq(False).sum()),
        "games_with_unavailable_winner_comparison": int(games["winner_matches_metadata"].isna().sum()),
        "games_with_clock_regression": int(games["clock_regression"].fillna(False).sum()),
        "snapshot_staleness": {str(horizon): _summary_staleness(games, grid, horizon) for horizon in (15, 10, 20)},
        "consistency": {},
        "duration_outlier_games": len(outliers),
        "feed_diagnostics": diagnostic_summary,
        "exclusion_games_by_reason": exclusion_summary,
        "limitations": [
            "Draft phase and rule regime are not inferred; unavailable fields are null.",
            "Tower counts use player-destroyed-tower events; a game's tower counts are null if any tower event lacks a clock or team.",
            "Gold is totalMoneyEarned, not unspent money; staleness is per field and the reported gold staleness is the worse team reading.",
            "When the clock moves backward, snapshots are not applied before the highest previously observed game time; flagged games need timing review.",
            "No staleness cutoff is imposed. Incomplete drafts are flagged, not automatically excluded from all targets.",
            "A diagnostic affects an entire session conservatively; the games-in-affected-sessions count is not necessarily the number of games with that issue.",
            "Full-state checkpoints compare projected team fields after applying the checkpoint delta; discrepancies require review.",
            "Coverage of a field in a game means at least one non-empty value in that table, not a fully observed roster or time series.",
        ],
    }
    for column in consistency_columns:
        checked = consistency.loc[consistency[column].notna()] if not consistency.empty else consistency
        failed = checked.loc[checked[column] == False] if not checked.empty else checked
        report["consistency"][column] = {
            "games_checked": int(checked["game_id"].nunique()),
            "games_with_mismatch": int(failed["game_id"].nunique()),
        }
    with (output_dir / "data_quality_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-series", type=int, help="Build only the first N indexed series in derived/stage0_sample")
    args = parser.parse_args()
    output_dir = OUTPUT_DIR / "stage0_sample" if args.sample_series is not None else OUTPUT_DIR
    output = build_tables(output_dir=output_dir, series_limit=args.sample_series)
    print(f"Stage 0 outputs written to {output}")
    print("Review data_quality_report.json and exclusion_log.csv before using the tables.")


if __name__ == "__main__":
    main()