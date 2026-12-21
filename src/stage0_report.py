"""Helpers for the aggregate-only Stage 0 report notebook."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

GAME_KEYS = ["series_id", "session", "game_id"]

ROOT_WARNING_NOTES = {
    "games_with_incomplete_draft": (
        "The draft did not contain exactly 10 picks and 10 bans.",
        "No direct effect on G15; this limits draft analysis.",
    ),
    "games_with_winner_disagreement": (
        "The feed winner disagrees with the winner recorded in metadata.",
        "No direct effect on G15; it affects the outcome label.",
    ),
    "games_with_unavailable_winner_comparison": (
        "A feed winner could not be compared with the metadata winner.",
        "No direct effect on G15; the outcome label is unverified.",
    ),
    "games_with_clock_regression": (
        "The in-game clock moved backward; snapshots before the highest earlier time are not applied.",
        "Yes; the timing and selected G15 snapshot may be affected.",
    ),
    "duration_outlier_games": (
        "Game length falls outside the report's interquartile-range outlier bounds.",
        "No direct G15 effect is reported; this is a separate duration-quality check.",
    ),
}

CONSISTENCY_NOTES = {
    "player_gold_sum_matches_team": (
        "Player gold totals are compared with the team's gold total at the final state.",
        "Possibly; this is a gold-field check, but it does not test the 15-minute reading directly.",
    ),
    "player_kill_sum_matches_team": (
        "The players' kills are added and compared with the team's final kill total.",
        "No direct effect on G15 gold.",
    ),
    "kill_events_match_final_team_kills": (
        "Kill events are counted and compared with the team's final kill total.",
        "No direct effect on G15 gold.",
    ),
}

FEED_DIAGNOSTIC_NOTES = {
    "clock_regressions": (
        "The in-game clock moved backward in the event stream.",
        "Yes; timing can change which snapshot is used at 15 minutes.",
    ),
    "checkpoint_mismatch_visionScore": (
        "A reconstructed vision score differs from a full-state checkpoint.",
        "No direct effect on G15 gold; it is a separate field check.",
    ),
    "checkpoint_mismatch_experiencePoints": (
        "Reconstructed experience differs from a full-state checkpoint.",
        "No direct effect on G15 gold; it is a separate field check.",
    ),
    "rolled_back_games": (
        "A game-start event was later undone and removed from the replay.",
        "Unclear; review the affected session's replay before relying on its timeline.",
    ),
    "missing_feed_start": (
        "Events appeared before a feed-session start marker.",
        "Unclear; a missing boundary marker can complicate session interpretation.",
    ),
    "ambiguous_undo_events": (
        "An undo matched more than one earlier event, so the intended event was ambiguous.",
        "Possibly; event reconstruction may be affected, so review the session.",
    ),
    "ambiguous_draft_undo_events": (
        "A draft undo could match more than one earlier pick or ban.",
        "No direct effect on G15 gold; it affects draft reconstruction.",
    ),
    "unmatched_undo_events": (
        "An undo had no matching earlier event in the replay.",
        "Possibly; event reconstruction may be affected, so review the session.",
    ),
    "unmatched_draft_undo_events": (
        "A draft undo had no matching earlier pick or ban.",
        "No direct effect on G15 gold; it affects draft reconstruction.",
    ),
}

LIMITATION_NOTES = {
    "Roles, draft phase, and rule regime are not inferred; unavailable fields are null.": (
        "Roles, draft phases, and rule regimes are not filled in, so those fields can be blank.",
        "scope",
        "No per-field count reported",
        "No direct effect on measured G15 gold; it limits role and draft interpretation.",
    ),
    "Tower counts use player-destroyed-tower events; a game's tower counts are null if any tower event lacks a clock or team.": (
        "A tower total is left blank if one tower event is missing its time or team.",
        "scope",
        "No count of tower totals left blank was reported",
        "No direct effect on G15 gold; it limits tower analyses.",
    ),
    "Gold is totalMoneyEarned, not unspent money; staleness is per field and the reported gold staleness is the worse team reading.": (
        "Gold means total earned, not the amount currently unspent; freshness is the older of the two teams' readings.",
        "gold_readings",
        "Exact available readings; cutoff not specified",
        "Yes for interpretation: G15 is earned gold, not cash on hand; its freshness has no pass/fail cutoff.",
    ),
    "When the clock moves backward, snapshots are not applied before the highest previously observed game time; flagged games need timing review.": (
        "After the clock moves backward, earlier snapshots are not applied until the prior high-water time is passed.",
        "clock_regressions",
        "Exact game-level clock-regression count",
        "Yes; timing can change the selected G15 snapshot, so these games need review.",
    ),
    "No staleness cutoff is imposed. Incomplete drafts are flagged, not automatically excluded from all targets.": (
        "Freshness is described, not passed or failed against a threshold; incomplete drafts are not removed from every analysis.",
        "freshness_cutoff",
        "Exact G15 availability and incomplete-draft counts",
        "Yes; without a cutoff, G15 freshness is not certified as acceptable.",
    ),
    "A diagnostic affects an entire session conservatively; the games-in-affected-sessions count is not necessarily the number of games with that issue.": (
        "A session-level warning may be counted against every game in that session even when only some games had the issue.",
        "session_diagnostics",
        "Conservative session counts, not confirmed game counts",
        "Possibly; inspect each issue before treating affected-session counts as G15-affected games.",
    ),
    "Full-state checkpoints compare projected team fields after applying the checkpoint delta; discrepancies require review.": (
        "The reconstructed field is updated with a checkpoint and compared with its reported full state; mismatches need review.",
        "checkpoint_sessions",
        "Conservative session counts for non-gold fields",
        "No direct effect on G15 gold; the reported checkpoint mismatches are XP and vision.",
    ),
    "Coverage of a field in a game means at least one non-empty value in that table, not a fully observed roster or time series.": (
        "A field counts as present if it appears once; this does not guarantee every player or time point was observed.",
        "scope",
        "No per-field completeness count reported",
        "No direct effect on the measured G15 snapshot; other features may be incomplete.",
    ),
}


def load_stage0(derived_dir: str | Path) -> dict:
    """Load only the Stage 0 outputs needed for this report."""
    derived_dir = Path(derived_dir)
    with (derived_dir / "data_quality_report.json").open(encoding="utf-8") as handle:
        quality_report = json.load(handle)
    return {
        "games": pd.read_parquet(derived_dir / "games.parquet"),
        "quality_flags": pd.read_parquet(derived_dir / "quality_flags.parquet"),
        "consistency_checks": pd.read_parquet(derived_dir / "consistency_checks.parquet"),
        "state_grid": pd.read_parquet(derived_dir / "state_grid.parquet"),
        "draft_counts": pd.read_csv(derived_dir / "draft_counts.csv"),
        "exclusion_log": pd.read_csv(derived_dir / "exclusion_log.csv"),
        "quality_report": quality_report,
    }


def _unique_game_keys(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[:, GAME_KEYS].dropna(subset=GAME_KEYS).drop_duplicates()


def _true_values(values: pd.Series) -> pd.Series:
    return values.fillna(False).astype(bool)


def build_funnel(
    games: pd.DataFrame,
    quality_flags: pd.DataFrame,
    exclusion_log: pd.DataFrame,
) -> dict:
    """Count source, analysis-valid and draft-usable games without double-counting."""
    required_flags = {
        *GAME_KEYS,
        "analysis_eligible",
        "draft_eligible",
        "draft_complete",
        "draft_undo_unresolved",
    }
    missing_flags = required_flags.difference(quality_flags.columns)
    if missing_flags:
        raise ValueError(f"quality_flags is missing columns: {sorted(missing_flags)}")

    game_keys = _unique_game_keys(games)
    flag_rows = quality_flags.loc[
        :, [*GAME_KEYS, "analysis_eligible", "draft_eligible", "draft_complete", "draft_undo_unresolved"]
    ].copy()
    if flag_rows.duplicated(GAME_KEYS).any():
        raise ValueError("quality_flags must have one row per game key")
    flag_rows = flag_rows.merge(game_keys, on=GAME_KEYS, how="inner", validate="one_to_one")
    valid_rows = flag_rows.loc[_true_values(flag_rows["analysis_eligible"])]
    draft_rows = valid_rows.loc[_true_values(valid_rows["draft_eligible"])]
    not_draft_rows = valid_rows.loc[~_true_values(valid_rows["draft_eligible"])]
    incomplete_draft = not_draft_rows["draft_complete"].notna() & ~_true_values(
        not_draft_rows["draft_complete"]
    )
    unresolved_draft_undo = _true_values(not_draft_rows["draft_undo_unresolved"])
    incomplete_count = int(incomplete_draft.sum())
    unresolved_undo_count = int(unresolved_draft_undo.sum())
    draft_reason_overlap = int((incomplete_draft & unresolved_draft_undo).sum())
    other_draft_issue_count = int((~incomplete_draft & ~unresolved_draft_undo).sum())

    exclusion_keys = _unique_game_keys(exclusion_log)
    source_keys = pd.concat([game_keys, exclusion_keys], ignore_index=True).drop_duplicates()
    reason_rows = exclusion_log.dropna(subset=[*GAME_KEYS, "reason"]).drop_duplicates(["reason", *GAME_KEYS])
    if reason_rows.empty:
        reason_counts = pd.DataFrame(columns=["reason", "games"])
    else:
        reason_counts = (
            reason_rows.groupby("reason", dropna=False)[GAME_KEYS]
            .apply(lambda group: len(group.drop_duplicates()))
            .rename("games")
            .reset_index()
        )
    reason_counts["share_of_starting_games"] = (
        reason_counts["games"] / len(source_keys) * 100 if len(source_keys) else 0.0
    )
    reason_overlap = int(
        reason_rows.groupby(GAME_KEYS, dropna=False)["reason"].nunique().gt(1).sum()
    )

    total = len(source_keys)
    valid = len(valid_rows)
    draft_usable = len(draft_rows)
    table_rows = [
        {
            "Stage or exclusion reason": "Games in source and exclusion records",
            "Games": total,
            "Share of starting games (%)": 100.0 if total else 0.0,
            "What this count means": "Unique game/session keys before the analysis filters.",
        },
        {
            "Stage or exclusion reason": "Valid for analysis",
            "Games": valid,
            "Share of starting games (%)": valid / total * 100 if total else 0.0,
            "What this count means": "Games marked analysis-eligible after feed and winner checks.",
        },
        {
            "Stage or exclusion reason": "Draft-usable",
            "Games": draft_usable,
            "Share of starting games (%)": draft_usable / total * 100 if total else 0.0,
            "What this count means": "Analysis-eligible games with a complete draft and no unresolved draft undo.",
        },
    ]
    for row in reason_counts.sort_values("reason").itertuples(index=False):
        label = str(row.reason).replace("_", " ")
        table_rows.append(
            {
                "Stage or exclusion reason": f"Reason: {label}",
                "Games": int(row.games),
                "Share of starting games (%)": float(row.share_of_starting_games),
                "What this count means": "Reason counts can overlap; they are not added to get the number dropped.",
            }
        )
    draft_reasons = [
        ("Not draft-usable: incomplete draft", incomplete_count),
        ("Not draft-usable: unresolved draft undo", unresolved_undo_count),
        ("Not draft-usable: other eligibility issue", other_draft_issue_count),
    ]
    for label, count in draft_reasons:
        if count:
            table_rows.append(
                {
                    "Stage or exclusion reason": label,
                    "Games": count,
                    "Share of starting games (%)": count / total * 100 if total else 0.0,
                    "What this count means": "These reasons can overlap; the verdict states how many games had both.",
                }
            )

    return {
        "table": pd.DataFrame(table_rows),
        "exclusion_reasons": reason_counts,
        "source_total": total,
        "valid": valid,
        "draft_usable": draft_usable,
        "dropped": total - valid,
        "not_draft_usable": valid - draft_usable,
        "reason_overlap": reason_overlap,
        "draft_incomplete": incomplete_count,
        "draft_unresolved_undo": unresolved_undo_count,
        "draft_reason_overlap": draft_reason_overlap,
        "other_draft_issue": other_draft_issue_count,
    }


def funnel_verdict(funnel: dict) -> str:
    exclusion_overlap = (
        f"{funnel['reason_overlap']:,} excluded game has more than one reason"
        if funnel["reason_overlap"] == 1
        else f"{funnel['reason_overlap']:,} excluded games have more than one reason"
    )
    draft_overlap = funnel["draft_reason_overlap"]
    overlap_note = (
        f"{draft_overlap:,} of {funnel['not_draft_usable']:,} non-draft-usable games had both issues"
    )
    draft_reasons = (
        f"{funnel['draft_incomplete']:,} had incomplete drafts and "
        f"{funnel['draft_unresolved_undo']:,} had unresolved draft undos"
    )
    if funnel["other_draft_issue"]:
        draft_reasons += f"; {funnel['other_draft_issue']:,} had another eligibility issue"
    return (
        f"Of {funnel['source_total']:,} starting games, {funnel['dropped']:,} were not analysis-valid, "
        f"leaving {funnel['valid']:,}; {exclusion_overlap}. Of those {funnel['valid']:,} valid games, "
        f"{funnel['not_draft_usable']:,} were not draft-usable ({draft_reasons}; {overlap_note}), "
        f"leaving {funnel['draft_usable']:,}."
    )


def freshness_summary(games: pd.DataFrame, state_grid: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize the older of two team gold-reading ages per eligible game and horizon."""
    eligible = games.loc[_true_values(games["analysis_eligible"])].drop_duplicates(GAME_KEYS)
    eligible_keys = _unique_game_keys(eligible)
    summaries = []
    observations = []

    for horizon in (10, 15, 20):
        at_horizon = state_grid.loc[pd.to_numeric(state_grid["minute"], errors="coerce").eq(horizon)]
        at_horizon = at_horizon.merge(eligible_keys, on=GAME_KEYS, how="inner")
        age_by_game = {}
        for key, rows in at_horizon.groupby(GAME_KEYS, sort=False, dropna=False):
            gold_rows = rows.loc[
                rows["gold"].notna()
                & rows["gold_staleness_seconds"].notna()
                & rows["team_id"].notna()
            ].copy()
            gold_rows["age"] = pd.to_numeric(gold_rows["gold_staleness_seconds"], errors="coerce")
            team_ages = gold_rows.dropna(subset=["age"]).groupby("team_id")["age"].max()
            if len(team_ages) == 2:
                age_by_game[tuple(key)] = float(team_ages.max())

        ages = []
        for key_row in eligible_keys.itertuples(index=False, name=None):
            age = age_by_game.get(tuple(key_row))
            ages.append(age)
            observations.append({**dict(zip(GAME_KEYS, key_row)), "minute": horizon, "age_seconds": age})
        available = pd.Series([age for age in ages if age is not None], dtype="float64")
        durations = pd.to_numeric(eligible["duration_seconds"], errors="coerce")
        summaries.append(
            {
                "minute": horizon,
                "eligible_games": len(eligible_keys),
                "games_with_both_readings": int(available.count()),
                "games_missing_a_reading": len(eligible_keys) - int(available.count()),
                "games_ended_before_horizon": int((durations < horizon * 60).sum()),
                "median_age_seconds": float(available.median()) if not available.empty else None,
                "p90_age_seconds": float(available.quantile(0.9)) if not available.empty else None,
                "max_age_seconds": float(available.max()) if not available.empty else None,
            }
        )

    return pd.DataFrame(summaries), pd.DataFrame(observations)


def freshness_verdict(summary: pd.DataFrame) -> str:
    horizon_results = []
    for row in summary.sort_values("minute").itertuples(index=False):
        available = int(row.games_with_both_readings)
        eligible = int(row.eligible_games)
        if available:
            median_unit = "second" if row.median_age_seconds == 1 else "seconds"
            p90_unit = "second" if row.p90_age_seconds == 1 else "seconds"
            age_result = (
                f"median older-reading age {row.median_age_seconds:g} {median_unit} "
                f"(90th percentile {row.p90_age_seconds:g} {p90_unit}) among those {available:,} games"
            )
        else:
            age_result = "no complete two-team reading was available to summarize"
        horizon_results.append(
            f"{int(row.minute)} minutes: both-team readings in {available:,}/{eligible:,} games, {age_result}"
        )
    return (
        "; ".join(horizon_results)
        + "; no freshness cutoff was set, so these descriptions do not establish pass or fail."
    )


def plot_gold_age_histograms(per_game: pd.DataFrame):
    """Plot aggregate reading-age histograms without displaying individual records."""
    import matplotlib.pyplot as plt

    observed = pd.to_numeric(per_game["age_seconds"], errors="coerce").dropna()
    maximum = float(observed.max()) if not observed.empty else 0.0
    upper = max(5, math.ceil(maximum / 5) * 5)
    bins = list(range(0, upper + 6, 5))
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for axis, horizon in zip(axes, (10, 15, 20)):
        horizon_rows = per_game.loc[per_game["minute"] == horizon]
        ages = pd.to_numeric(horizon_rows["age_seconds"], errors="coerce").dropna()
        missing = len(horizon_rows) - len(ages)
        axis.hist(ages, bins=bins, color="#2a7f9e", edgecolor="white")
        axis.set_title(f"{horizon} minutes")
        axis.set_xlabel("Age of older team reading (seconds)")
        axis.text(
            0.97,
            0.95,
            f"{len(ages):,} games with both readings\n{missing:,} missing",
            ha="right",
            va="top",
            transform=axis.transAxes,
        )
    axes[0].set_ylabel("Number of games")
    figure.suptitle("Gold snapshot age by game (one conservative age per game)")
    figure.tight_layout()
    return figure


def draft_completeness_by_league(draft_counts: pd.DataFrame) -> pd.DataFrame:
    """Return complete-draft counts and rates by league."""
    frame = draft_counts.drop_duplicates(GAME_KEYS).copy()
    frame["league"] = frame["league"].fillna("Unknown")
    frame["draft_complete"] = _true_values(frame["draft_complete"])
    result = (
        frame.groupby("league", dropna=False)
        .agg(games=("game_id", "size"), complete_drafts=("draft_complete", "sum"))
        .reset_index()
    )
    result["share_complete"] = result["complete_drafts"] / result["games"]
    return result.sort_values("league").reset_index(drop=True)


def draft_completeness_verdict(by_league: pd.DataFrame) -> str:
    total = int(by_league["games"].sum())
    complete = int(by_league["complete_drafts"].sum())
    lowest = by_league.loc[by_league["share_complete"].idxmin()]
    highest = by_league.loc[by_league["share_complete"].idxmax()]
    return (
        f"{complete:,} of {total:,} games had a complete draft; by league, the range was "
        f"{int(lowest['complete_drafts']):,}/{int(lowest['games']):,} games in {lowest['league']} "
        f"to {int(highest['complete_drafts']):,}/{int(highest['games']):,} games in {highest['league']}."
    )


def _game_check_states(checks: pd.DataFrame, column: str) -> dict[tuple, str]:
    states = {}
    for key, rows in checks.groupby(GAME_KEYS, sort=False, dropna=False):
        values = rows[column]
        if values.eq(False).any():
            states[tuple(key)] = "fail"
        elif (
            len(rows) == 2
            and rows["team_id"].nunique(dropna=True) == 2
            and values.notna().all()
            and values.eq(True).all()
        ):
            states[tuple(key)] = "pass"
        else:
            states[tuple(key)] = "unavailable"
    return states


def consistency_summary(games: pd.DataFrame, consistency_checks: pd.DataFrame) -> pd.DataFrame:
    """Count checks per game; incomplete comparisons are unavailable, never passes."""
    game_keys = _unique_game_keys(games)
    specs = [
        ("Gold: final player sums vs team total", "player_gold_sum_matches_team"),
        ("Kills: player totals vs team total", "player_kill_sum_matches_team"),
        ("Kills: event count vs final team total", "kill_events_match_final_team_kills"),
    ]
    rows = []
    for label, column in specs:
        states = _game_check_states(consistency_checks, column)
        counts = {status: 0 for status in ("pass", "fail", "unavailable")}
        for key in game_keys.itertuples(index=False, name=None):
            counts[states.get(tuple(key), "unavailable")] += 1
        rows.append(
            {
                "Check": label,
                "Pass": counts["pass"],
                "Fail": counts["fail"],
                "Unavailable": counts["unavailable"],
                "Games checked": counts["pass"] + counts["fail"],
                "Games in denominator": len(game_keys),
            }
        )

    winner_counts = {status: 0 for status in ("pass", "fail", "unavailable")}
    for value in games.drop_duplicates(GAME_KEYS)["winner_matches_metadata"]:
        if pd.isna(value):
            winner_counts["unavailable"] += 1
        elif bool(value):
            winner_counts["pass"] += 1
        else:
            winner_counts["fail"] += 1
    rows.append(
        {
            "Check": "Winner: feed vs metadata",
            "Pass": winner_counts["pass"],
            "Fail": winner_counts["fail"],
            "Unavailable": winner_counts["unavailable"],
            "Games checked": winner_counts["pass"] + winner_counts["fail"],
            "Games in denominator": len(game_keys),
        }
    )
    return pd.DataFrame(rows)


def consistency_verdict(summary: pd.DataFrame) -> str:
    by_name = summary.set_index("Check")
    gold = by_name.loc["Gold: final player sums vs team total"]
    player_kills = by_name.loc["Kills: player totals vs team total"]
    event_kills = by_name.loc["Kills: event count vs final team total"]
    winner = by_name.loc["Winner: feed vs metadata"]
    return (
        f"Gold totals passed in {int(gold['Pass']):,}/{int(gold['Games in denominator']):,} games; "
        f"the two kill checks each failed in {int(player_kills['Fail']):,}/{int(player_kills['Games in denominator']):,} "
        f"and {int(event_kills['Fail']):,}/{int(event_kills['Games in denominator']):,} games; "
        f"winner records matched in {int(winner['Pass']):,}/{int(winner['Games in denominator']):,} games."
    )


def open_problems(quality_report: dict) -> pd.DataFrame:
    """Explain report warnings and distinguish exact game counts from session estimates."""
    total_games = int(quality_report.get("games_in_valid_sessions", 0))
    rows = []

    def add(name, meaning, affected, basis, impact, occurrences="—"):
        rows.append(
            {
                "Warning": name,
                "Meaning in plain words": meaning,
                "Games affected": affected,
                "Count basis": basis,
                "Could affect G15?": impact,
                "Reported occurrences": occurrences,
            }
        )

    for key, (meaning, impact) in ROOT_WARNING_NOTES.items():
        if key in quality_report:
            count = int(quality_report[key])
            add(
                f"Game-level: {key.replace('games_with_', '').replace('_', ' ').capitalize()}",
                meaning,
                f"{count:,} / {total_games:,}",
                "Exact game-level report count",
                impact,
            )

    for key, details in quality_report.get("consistency", {}).items():
        meaning, impact = CONSISTENCY_NOTES.get(
            key,
            ("A consistency comparison is reported by the pipeline.", "Unknown; review before using G15."),
        )
        failed = int(details.get("games_with_mismatch", 0))
        checked = int(details.get("games_checked", 0))
        add(
            f"Consistency: {key.replace('_', ' ')}",
            meaning,
            f"{failed:,} / {checked:,}",
            "Exact mismatches among games checked",
            impact,
        )

    for issue, details in sorted(quality_report.get("feed_diagnostics", {}).items()):
        meaning, impact = FEED_DIAGNOSTIC_NOTES.get(
            issue,
            (
                "This diagnostic is present in the report, but its meaning is not documented in this notebook.",
                "Unknown; review before using G15.",
            ),
        )
        affected = details.get("games_in_affected_sessions")
        affected_text = f"{int(affected):,} / {total_games:,}" if affected is not None else "Not reported"
        add(
            f"Feed diagnostic: {issue.replace('_', ' ')}",
            meaning,
            affected_text,
            "Games in affected sessions; conservative, not confirmed game-level counts",
            impact,
            f"{int(details.get('occurrences', 0)):,}",
        )

    for limitation in quality_report.get("limitations", []):
        meaning, count_type, basis, impact = LIMITATION_NOTES.get(
            limitation,
            (
                "This report limitation is listed, but has no plain-language explanation in this notebook.",
                "scope",
                "No affected-game count reported",
                "Unknown; review before using G15.",
            ),
        )
        snapshot_15 = quality_report.get("snapshot_staleness", {}).get("15", {})
        if count_type == "gold_readings":
            affected = (
                f"{int(snapshot_15.get('games_with_reading', 0)):,} / "
                f"{int(snapshot_15.get('games_eligible', total_games)):,} G15 readings"
            )
        elif count_type == "clock_regressions":
            affected = f"{int(quality_report.get('games_with_clock_regression', 0)):,} / {total_games:,}"
        elif count_type == "freshness_cutoff":
            incomplete = int(quality_report.get("games_with_incomplete_draft", 0))
            affected = (
                f"{int(snapshot_15.get('games_with_reading', 0)):,} / "
                f"{int(snapshot_15.get('games_eligible', total_games)):,} G15 readings; "
                f"{incomplete:,} incomplete drafts"
            )
        elif count_type == "session_diagnostics":
            affected = "Exact game count not known; see session-level counts above"
        elif count_type == "checkpoint_sessions":
            diagnostics = quality_report.get("feed_diagnostics", {})
            xp_games = diagnostics.get("checkpoint_mismatch_experiencePoints", {}).get("games_in_affected_sessions")
            vision_games = diagnostics.get("checkpoint_mismatch_visionScore", {}).get("games_in_affected_sessions")
            if xp_games is None or vision_games is None:
                affected = "Not reported; exact affected games are unknown"
            else:
                affected = (
                    f"{int(xp_games):,} XP and {int(vision_games):,} vision affected-session counts; "
                    "exact game counts unknown"
                )
        else:
            affected = f"Not quantified; report scope is {total_games:,} games"
        add(
            f"Report limitation: {meaning.split(';')[0].split('.')[0]}",
            meaning,
            affected,
            basis,
            impact,
        )

    return pd.DataFrame(rows)


def stage1_verdict(
    funnel: dict,
    freshness: pd.DataFrame,
    games: pd.DataFrame,
    quality_flags: pd.DataFrame,
) -> str:
    """Give a cautious go-forward statement for the Stage 1 vault check."""
    g15 = freshness.loc[freshness["minute"] == 15].iloc[0]
    valid_flags = quality_flags.loc[_true_values(quality_flags["analysis_eligible"])]
    clock_regressions = int(_true_values(valid_flags["clock_regression"]).sum())
    leagues = int(games.loc[_true_values(games["analysis_eligible"]), "league"].nunique())
    return (
        f"Stage 0 is adequate to start Stage 1's vault-representation check: {funnel['valid']:,} analysis-valid "
        f"games across {leagues} leagues have G15 readings in {int(g15['games_with_both_readings']):,}/"
        f"{int(g15['eligible_games']):,} games; keep the {clock_regressions:,}/{funnel['valid']:,} clock-regression "
        "games flagged for later gold analyses, and use Stage 1 to check league and team representation before fixing the vault."
    )