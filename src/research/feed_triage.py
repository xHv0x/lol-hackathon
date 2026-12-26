"""F3 feed-problem triage: clock regressions and unresolved draft undos.

All real analysis logic for F3 lives here so it can be unit-tested on
synthetic data (src/research/test_feed_triage.py) and imported cleanly by the
F3 PyCharm notebook (research/F3_feed_problems/F3_feed_problems.ipynb).

Vault rule (PROTOCOL.md §3):
    Any summary involving a game outcome (win rate, G15 distribution, or
    G15 rule comparison) accepts ``include_vault=False`` by default and
    excludes vault games unless explicitly requested.

Data license rule:
    Caches written under ``derived/research/F3/`` are git-ignored.
    Committed summaries contain aggregate counts, rates, and distributions only.
"""

from __future__ import annotations

import copy
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.build_tables import DEFAULT_DATA_DIR, TEAM_FIELDS, _merge_into, _prepare_session, _sessions, _signature
from src.research.splits import GAME_KEY_COLS

# Standard LoL tournament 20-step draft order in terms of First-pick (F) and Second-pick (S):
# Phase 1 bans (6): F, S, F, S, F, S
# Phase 1 picks (6): F, S, S, F, F, S
# Phase 2 bans (4): S, F, S, F
# Phase 2 picks (4): S, F, F, S
TOURNAMENT_DRAFT_TEMPLATE: tuple[tuple[str, str], ...] = (
    ("ban", "F"), ("ban", "S"), ("ban", "F"), ("ban", "S"), ("ban", "F"), ("ban", "S"),
    ("pick", "F"), ("pick", "S"), ("pick", "S"), ("pick", "F"), ("pick", "F"), ("pick", "S"),
    ("ban", "S"), ("ban", "F"), ("ban", "S"), ("ban", "F"),
    ("pick", "S"), ("pick", "F"), ("pick", "F"), ("pick", "S"),
)

BLUE_FIRST_ORDER: tuple[tuple[str, str], ...] = tuple(
    (act, "blue" if slot == "F" else "red") for act, slot in TOURNAMENT_DRAFT_TEMPLATE
)
RED_FIRST_ORDER: tuple[tuple[str, str], ...] = tuple(
    (act, "red" if slot == "F" else "blue") for act, slot in TOURNAMENT_DRAFT_TEMPLATE
)


# ---------------------------------------------------------------------------
# Part A: Clock regressions — pure functions
# ---------------------------------------------------------------------------


def jump_touches_window(
    from_seconds: float,
    to_seconds: float,
    low_seconds: float = 13 * 60,
    high_seconds: float = 17 * 60,
) -> bool:
    """Return True if backward jump [to_seconds, from_seconds] overlaps [low, high]."""
    lo = min(float(from_seconds), float(to_seconds))
    hi = max(float(from_seconds), float(to_seconds))
    return lo <= float(high_seconds) and hi >= float(low_seconds)


def extract_clock_jumps(clock_series: list[float]) -> list[dict[str, Any]]:
    """Extract all backward clock jumps (s[t] < s[t-1]) from an ordered clock sequence."""
    jumps: list[dict[str, Any]] = []
    if not clock_series:
        return jumps
    prev = float(clock_series[0])
    for step_idx, raw_sec in enumerate(clock_series[1:], start=1):
        sec = float(raw_sec)
        if sec < prev:
            jumps.append(
                {
                    "jump_index": len(jumps) + 1,
                    "event_step": step_idx,
                    "from_seconds": prev,
                    "to_seconds": sec,
                    "jump_size_seconds": prev - sec,
                    "from_minute": prev / 60.0,
                    "to_minute": sec / 60.0,
                    "touches_13_17": jump_touches_window(prev, sec, 13 * 60, 17 * 60),
                }
            )
        prev = sec
    return jumps


def compute_g15_current_rule(
    snapshots: list[dict[str, Any]],
    blue_team_id: str,
    red_team_id: str,
    horizon_seconds: int = 900,
) -> dict[str, Any]:
    """Compute G15 using the current build_tables.py high-water clock rule.

    Snapshots are ordered by feed ``order``; each snapshot is stamped with
    ``effective_seconds = max(high_water, seconds)``. Only snapshots with
    ``effective_seconds <= horizon_seconds`` are consumed, and the last gold
    value per team is used.
    """
    ordered = sorted(snapshots, key=lambda row: row["order"])
    high_water = 0.0
    gold_by_team: dict[str, float] = {}
    last_sec_by_team: dict[str, float] = {}

    for snap in ordered:
        sec = float(snap["seconds"])
        eff = float(snap.get("effective_seconds", max(high_water, sec)))
        high_water = max(high_water, eff)
        if high_water > horizon_seconds:
            break
        team_id = str(snap["team_id"])
        gold_val = snap.get("values", {}).get("gold")
        if gold_val is not None:
            gold_by_team[team_id] = float(gold_val)
            last_sec_by_team[team_id] = sec

    blue_gold = gold_by_team.get(str(blue_team_id))
    red_gold = gold_by_team.get(str(red_team_id))
    g15 = (blue_gold - red_gold) if (blue_gold is not None and red_gold is not None) else None
    blue_stale = (horizon_seconds - last_sec_by_team[str(blue_team_id)]) if str(blue_team_id) in last_sec_by_team else None
    red_stale = (horizon_seconds - last_sec_by_team[str(red_team_id)]) if str(red_team_id) in last_sec_by_team else None
    return {
        "blue_gold_current": blue_gold,
        "red_gold_current": red_gold,
        "g15_current": g15,
        "blue_staleness_current": blue_stale,
        "red_staleness_current": red_stale,
    }


def compute_g15_alternative_rule(
    snapshots: list[dict[str, Any]],
    blue_team_id: str,
    red_team_id: str,
    horizon_seconds: int = 900,
) -> dict[str, Any]:
    """Compute G15 using the alternative rule: last snapshot with raw seconds <= horizon.

    Iterates snapshots in feed ``order`` and keeps every snapshot whose raw
    ``seconds <= horizon_seconds`` regardless of whether an earlier snapshot
    had a higher clock value.
    """
    ordered = sorted(snapshots, key=lambda row: row["order"])
    gold_by_team: dict[str, float] = {}
    last_sec_by_team: dict[str, float] = {}

    for snap in ordered:
        sec = float(snap["seconds"])
        if sec > horizon_seconds:
            continue
        team_id = str(snap["team_id"])
        gold_val = snap.get("values", {}).get("gold")
        if gold_val is not None:
            gold_by_team[team_id] = float(gold_val)
            last_sec_by_team[team_id] = sec

    blue_gold = gold_by_team.get(str(blue_team_id))
    red_gold = gold_by_team.get(str(red_team_id))
    g15 = (blue_gold - red_gold) if (blue_gold is not None and red_gold is not None) else None
    blue_stale = (horizon_seconds - last_sec_by_team[str(blue_team_id)]) if str(blue_team_id) in last_sec_by_team else None
    red_stale = (horizon_seconds - last_sec_by_team[str(red_team_id)]) if str(red_team_id) in last_sec_by_team else None
    return {
        "blue_gold_alt": blue_gold,
        "red_gold_alt": red_gold,
        "g15_alt": g15,
        "blue_staleness_alt": blue_stale,
        "red_staleness_alt": red_stale,
    }


def _replay_clock_snapshots_for_session(
    series_id: str,
    session: str,
    records: list[dict[str, Any]],
    target_game_keys: set[tuple[str, str, str]],
) -> tuple[dict[tuple[str, str, str], list[float]], dict[tuple[str, str, str], list[dict[str, Any]]]]:
    """Replay one session's clock sequence and team gold snapshots for target games."""
    _prepare_session(records)
    state: dict[str, Any] = {}
    clock_series: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    snapshots: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    high_water_times: dict[tuple[str, str, str], float] = {}

    for order, record in enumerate(records):
        if not record["active"]:
            continue
        game_id = record["game_id"]
        partial = record["state"]
        if not partial:
            continue
        if record["full"]:
            state = copy.deepcopy(partial)
        else:
            _merge_into(state, partial)
        for game in partial.get("games", []):
            partial_game_id = game.get("id")
            key = (str(series_id), str(session), str(partial_game_id))
            if key not in target_game_keys or partial_game_id != game_id:
                continue
            clock = game.get("clock") or {}
            seconds = clock.get("currentSeconds")
            if not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or seconds < 0:
                continue
            sec_f = float(seconds)
            clock_series[key].append(sec_f)
            high_water_times[key] = max(high_water_times.get(key, 0.0), sec_f)
            for team in game.get("teams", []):
                team_id = team.get("id")
                if not team_id:
                    continue
                values = {output: team[source] for source, output in TEAM_FIELDS.items() if source in team}
                if "side" in team:
                    values["side"] = team["side"]
                if values:
                    snapshots[key].append(
                        {
                            "seconds": sec_f,
                            "effective_seconds": high_water_times[key],
                            "team_id": str(team_id),
                            "values": values,
                            "order": order,
                        }
                    )
    return clock_series, snapshots


def _resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    return Path(os.environ.get("STL_DATA_DIR", DEFAULT_DATA_DIR))


def _load_series_index(data_dir: Path) -> dict[str, str]:
    idx = pd.read_csv(data_dir / "lol" / "series.csv", dtype=str)
    return dict(zip(idx["series_id"], idx["file"]))


def load_base_game_table(derived_dir: str | Path = "derived") -> pd.DataFrame:
    """Load merged game-level table with splits, quality flags, and G15 from state_grid."""
    derived = Path(derived_dir)
    games = pd.read_parquet(derived / "games.parquet")
    qf = pd.read_parquet(derived / "quality_flags.parquet")[
        list(GAME_KEY_COLS) + ["draft_eligible", "gold_15_available", "gold_15_review_required"]
    ]
    splits = pd.read_parquet(derived / "research" / "splits" / "assignment.parquet").rename(
        columns={"split": "eval_split"}
    )
    grid = pd.read_parquet(derived / "state_grid.parquet")

    # Compute blue - red G15 from state_grid at minute 15
    g15_rows = grid.loc[grid["minute"] == 15, list(GAME_KEY_COLS) + ["team_id", "gold", "gold_staleness_seconds"]].copy()
    m = games.merge(qf, on=list(GAME_KEY_COLS), how="inner").merge(
        splits[list(GAME_KEY_COLS) + ["league_group", "series_start_date", "eval_split", "block"]],
        on=list(GAME_KEY_COLS),
        how="inner",
    )
    blue_g15 = g15_rows.rename(
        columns={"team_id": "blue_team_id", "gold": "blue_gold_15", "gold_staleness_seconds": "blue_gold_15_staleness"}
    )
    red_g15 = g15_rows.rename(
        columns={"team_id": "red_team_id", "gold": "red_gold_15", "gold_staleness_seconds": "red_gold_15_staleness"}
    )
    m = m.merge(blue_g15, on=list(GAME_KEY_COLS) + ["blue_team_id"], how="left")
    m = m.merge(red_g15, on=list(GAME_KEY_COLS) + ["red_team_id"], how="left")
    m["g15_grid"] = m["blue_gold_15"] - m["red_gold_15"]
    m["blue_won"] = (m["winner_team_id"] == m["blue_team_id"]).astype(float)
    m["duration_minutes"] = pd.to_numeric(m["duration_seconds"], errors="coerce") / 60.0
    return m


def analyze_clock_regressions(
    data_dir: str | Path | None = None,
    derived_dir: str | Path = "derived",
    cache_dir: str | Path = "derived/research/F3",
    *,
    rebuild_cache: bool = False,
    horizon_seconds: int = 900,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream flagged feeds to extract every backward clock jump and dual-rule G15.

    Caches per-jump and per-game tables in ``derived/research/F3/`` (git-ignored)
    so the PyCharm notebook runs quickly on repeat executions.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    jumps_file = cache_path / "clock_jumps.parquet"
    comp_file = cache_path / "clock_g15_comparison.parquet"

    if not rebuild_cache and jumps_file.is_file() and comp_file.is_file():
        return pd.read_parquet(jumps_file), pd.read_parquet(comp_file)

    data_root = _resolve_data_dir(data_dir)
    idx_map = _load_series_index(data_root)
    base = load_base_game_table(derived_dir)
    flagged = base.loc[base["analysis_eligible"] & base["clock_regression"]].copy()

    sessions_to_games: dict[tuple[str, str], dict[tuple[str, str, str], Any]] = defaultdict(dict)
    for row in flagged.itertuples(index=False):
        key = (str(row.series_id), str(row.session), str(row.game_id))
        sessions_to_games[(str(row.series_id), str(row.session))][key] = row

    jump_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []

    by_series: dict[str, set[str]] = defaultdict(set)
    for sid, sess in sessions_to_games:
        by_series[sid].add(sess)

    for sid in sorted(by_series):
        rel = idx_map.get(sid, f"lol/events_{sid}_grid.jsonl.zst")
        fpath = data_root / rel
        target_sessions = by_series[sid]
        for sess_num, records, _ in _sessions(fpath):
            sess_str = str(sess_num)
            if sess_str not in target_sessions:
                continue
            game_map = sessions_to_games[(sid, sess_str)]
            clock_series, snapshots = _replay_clock_snapshots_for_session(
                sid, sess_str, records, set(game_map.keys())
            )
            for key, row in game_map.items():
                jumps = extract_clock_jumps(clock_series.get(key, []))
                for j in jumps:
                    jump_rows.append(
                        {
                            "series_id": key[0],
                            "session": key[1],
                            "game_id": key[2],
                            "league_group": row.league_group,
                            "season": row.season,
                            "eval_split": row.eval_split,
                            **j,
                        }
                    )
                cur = compute_g15_current_rule(
                    snapshots.get(key, []),
                    blue_team_id=row.blue_team_id,
                    red_team_id=row.red_team_id,
                    horizon_seconds=horizon_seconds,
                )
                alt = compute_g15_alternative_rule(
                    snapshots.get(key, []),
                    blue_team_id=row.blue_team_id,
                    red_team_id=row.red_team_id,
                    horizon_seconds=horizon_seconds,
                )
                g15_diff = (
                    (alt["g15_alt"] - cur["g15_current"])
                    if (alt["g15_alt"] is not None and cur["g15_current"] is not None)
                    else None
                )
                comp_rows.append(
                    {
                        "series_id": key[0],
                        "session": key[1],
                        "game_id": key[2],
                        "league_group": row.league_group,
                        "season": row.season,
                        "eval_split": row.eval_split,
                        "draft_eligible": bool(row.draft_eligible),
                        "gold_15_available": bool(row.gold_15_available),
                        "duration_seconds": row.duration_seconds,
                        "n_jumps": len(jumps),
                        "max_jump_seconds": max((j["jump_size_seconds"] for j in jumps), default=0.0),
                        "any_jump_13_17": any(j["touches_13_17"] for j in jumps),
                        "g15_grid": row.g15_grid,
                        **cur,
                        **alt,
                        "g15_diff_alt_minus_current": g15_diff,
                        "abs_g15_diff": abs(g15_diff) if g15_diff is not None else None,
                        "rules_differ": bool(g15_diff is not None and abs(g15_diff) > 1e-9),
                    }
                )

    jumps_df = pd.DataFrame(jump_rows)
    comp_df = pd.DataFrame(comp_rows)
    jumps_df.to_parquet(jumps_file, index=False)
    comp_df.to_parquet(comp_file, index=False)
    return jumps_df, comp_df


def summarize_jump_distributions(
    jumps_df: pd.DataFrame,
    low_min: float = 13.0,
    high_min: float = 17.0,
) -> dict[str, Any]:
    """Aggregate summary of backward clock jump magnitudes and timing."""
    if jumps_df.empty:
        return {"n_jumps": 0, "n_games": 0}
    touches = jumps_df.apply(
        lambda r: jump_touches_window(r["from_seconds"], r["to_seconds"], low_min * 60.0, high_min * 60.0),
        axis=1,
    )
    df = jumps_df.assign(_touches=touches)
    game_keys = df[list(GAME_KEY_COLS)].drop_duplicates()
    games_touching = df.loc[df["_touches"], list(GAME_KEY_COLS)].drop_duplicates()
    sizes = df["jump_size_seconds"]
    return {
        "n_jumps": int(len(df)),
        "n_games": int(len(game_keys)),
        "n_jumps_in_window": int(df["_touches"].sum()),
        "n_games_in_window": int(len(games_touching)),
        "pct_games_in_window": 100.0 * len(games_touching) / len(game_keys),
        "window_minutes": (low_min, high_min),
        "jump_size_min_s": float(sizes.min()),
        "jump_size_median_s": float(sizes.median()),
        "jump_size_mean_s": float(sizes.mean()),
        "jump_size_p90_s": float(sizes.quantile(0.90)),
        "jump_size_p95_s": float(sizes.quantile(0.95)),
        "jump_size_max_s": float(sizes.max()),
        "pct_jumps_le_1s": float(100.0 * (sizes <= 1.0).mean()),
        "pct_jumps_le_5s": float(100.0 * (sizes <= 5.0).mean()),
        "pct_jumps_gt_30s": float(100.0 * (sizes > 30.0).mean()),
    }


def compare_flagged_vs_clean(
    base_df: pd.DataFrame,
    *,
    include_vault: bool = False,
) -> dict[str, pd.DataFrame]:
    """Compare clock-regression flagged vs. clean State-universe games.

    Outcome columns (blue win rate, G15 distribution) respect ``include_vault``.
    Coverage/metadata tables (league group, season, patch) are returned on the
    selected scope (non-vault when ``include_vault=False``).
    """
    df = base_df.loc[base_df["analysis_eligible"]].copy()
    if not include_vault:
        df = df.loc[df["eval_split"] != "vault"].copy()

    df["group_label"] = np.where(df["clock_regression"], "flagged", "clean")

    by_league_season = (
        df.groupby(["league_group", "season"], dropna=False)
        .agg(
            n_games=("game_id", "count"),
            n_flagged=("clock_regression", "sum"),
        )
        .reset_index()
    )
    by_league_season["pct_flagged"] = 100.0 * by_league_season["n_flagged"] / by_league_season["n_games"]

    by_patch = (
        df.groupby("patch", dropna=False)
        .agg(
            n_games=("game_id", "count"),
            n_flagged=("clock_regression", "sum"),
            first_date=("series_start_date", "min"),
            last_date=("series_start_date", "max"),
        )
        .reset_index()
        .sort_values(["first_date", "patch"])
    )
    by_patch["pct_flagged"] = 100.0 * by_patch["n_flagged"] / by_patch["n_games"]

    summary_rows = []
    for label in ("clean", "flagged"):
        sub = df.loc[df["group_label"] == label]
        g15 = sub["g15_grid"].dropna()
        summary_rows.append(
            {
                "group": label,
                "n_games": int(len(sub)),
                "n_series": int(sub["series_id"].nunique()),
                "date_min": sub["series_start_date"].min(),
                "date_max": sub["series_start_date"].max(),
                "duration_mean_min": float(sub["duration_minutes"].mean()),
                "duration_median_min": float(sub["duration_minutes"].median()),
                "blue_win_rate": float(sub["blue_won"].mean()),
                "n_g15_available": int(len(g15)),
                "g15_mean": float(g15.mean()) if len(g15) else float("nan"),
                "g15_sd": float(g15.std(ddof=1)) if len(g15) > 1 else float("nan"),
                "g15_median": float(g15.median()) if len(g15) else float("nan"),
                "g15_iqr": float(g15.quantile(0.75) - g15.quantile(0.25)) if len(g15) else float("nan"),
            }
        )
    overall = pd.DataFrame(summary_rows)
    return {
        "overall": overall,
        "by_league_season": by_league_season,
        "by_patch": by_patch,
    }


def summarize_g15_rule_comparison(
    comp_df: pd.DataFrame,
    *,
    include_vault: bool = False,
) -> pd.DataFrame:
    """Summarize how often and by how much G15 differs between current and alternative rules."""
    df = comp_df.copy()
    if not include_vault:
        df = df.loc[df["eval_split"] != "vault"].copy()

    rows = []
    for subset_name, sub in (
        ("All flagged games", df),
        ("Jump touches min 13-17", df.loc[df["any_jump_13_17"]]),
        ("Jump outside min 13-17", df.loc[~df["any_jump_13_17"]]),
    ):
        both_avail = sub.loc[sub["g15_current"].notna() & sub["g15_alt"].notna()]
        diffs = both_avail["abs_g15_diff"]
        differ = both_avail.loc[both_avail["rules_differ"]]
        rows.append(
            {
                "subset": subset_name,
                "n_flagged_games": int(len(sub)),
                "n_both_g15_avail": int(len(both_avail)),
                "n_differ": int(len(differ)),
                "pct_differ": (100.0 * len(differ) / len(both_avail)) if len(both_avail) else 0.0,
                "mean_abs_diff_all": float(diffs.mean()) if len(diffs) else 0.0,
                "median_abs_diff_when_differ": float(differ["abs_g15_diff"].median()) if len(differ) else 0.0,
                "p90_abs_diff_when_differ": float(differ["abs_g15_diff"].quantile(0.90)) if len(differ) else 0.0,
                "max_abs_diff": float(diffs.max()) if len(diffs) else 0.0,
                "n_diff_gt_100g": int((diffs > 100.0).sum()) if len(diffs) else 0,
                "n_diff_gt_500g": int((diffs > 500.0).sum()) if len(diffs) else 0,
            }
        )
    return pd.DataFrame(rows)


def build_clock_options_table(
    base_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    *,
    low_min: float = 13.0,
    high_min: float = 17.0,
) -> pd.DataFrame:
    """Build the owner decision options table with exact game counts kept."""
    state = base_df.loc[base_df["analysis_eligible"]].copy()
    m = state.merge(
        comp_df[list(GAME_KEY_COLS) + ["any_jump_13_17", "rules_differ"]],
        on=list(GAME_KEY_COLS),
        how="left",
    )
    m["any_jump_13_17"] = m["any_jump_13_17"].fillna(False).astype(bool)
    m["rules_differ"] = m["rules_differ"].fillna(False).astype(bool)
    non_vault = m["eval_split"] != "vault"
    draft = m["draft_eligible"].astype(bool)

    options = [
        (
            "Option 1: Keep all flagged games with flag (current high-water G15 rule)",
            pd.Series(True, index=m.index),
        ),
        (
            f"Option 2: Drop only games with jumps touching min {int(low_min)}-{int(high_min)}",
            ~m["any_jump_13_17"],
        ),
        (
            "Option 3: Keep all games, switch G15 to alternative rule (last raw clock <= 15:00)",
            pd.Series(True, index=m.index),
        ),
        (
            "Reference (Option 4): Drop all clock_regression games",
            ~m["clock_regression"].astype(bool),
        ),
    ]
    rows = []
    total_state = int(len(m))
    total_draft = int(draft.sum())
    for label, keep_mask in options:
        rows.append(
            {
                "option": label,
                "state_kept": int(keep_mask.sum()),
                "state_dropped": int(total_state - keep_mask.sum()),
                "draft_kept": int((keep_mask & draft).sum()),
                "draft_dropped": int(total_draft - (keep_mask & draft).sum()),
                "non_vault_state_kept": int((keep_mask & non_vault).sum()),
                "non_vault_draft_kept": int((keep_mask & non_vault & draft).sum()),
                "vault_state_kept": int((keep_mask & ~non_vault).sum()),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Part B: Unresolved draft undos — pure functions + proposed fix
# ---------------------------------------------------------------------------


def is_legal_draft_order(actions: list[dict[str, Any]]) -> dict[str, Any]:
    """Check whether a game's draft actions form a legal 20-step LoL tournament draft.

    Accepts both Blue-first and Red-first (2026 First Pick rule) sequences.
    """
    n_actions = len(actions)
    picks = [a for a in actions if a["action_type"] == "pick"]
    bans = [a for a in actions if a["action_type"] == "ban"]
    n_picks = len(picks)
    n_bans = len(bans)
    champ_ids = [a["champion_id"] for a in actions]
    distinct_champs = len(set(champ_ids))
    picks_by_side = Counter(a["side"] for a in picks)
    bans_by_side = Counter(a["side"] for a in bans)
    seq = tuple((a["action_type"], a["side"]) for a in actions)

    if seq == BLUE_FIRST_ORDER:
        order_variant = "blue_first"
    elif seq == RED_FIRST_ORDER:
        order_variant = "red_first"
    else:
        order_variant = "non_standard"

    legal = (
        n_actions == 20
        and n_picks == 10
        and n_bans == 10
        and distinct_champs == 20
        and picks_by_side.get("blue", 0) == 5
        and picks_by_side.get("red", 0) == 5
        and bans_by_side.get("blue", 0) == 5
        and bans_by_side.get("red", 0) == 5
        and order_variant in {"blue_first", "red_first"}
    )
    return {
        "n_actions": n_actions,
        "n_picks": n_picks,
        "n_bans": n_bans,
        "distinct_champions": distinct_champs,
        "order_variant": order_variant,
        "legal_draft": legal,
    }


def classify_unresolved_draft_undos(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replay a session under current _prepare_session rules and classify unresolved draft undos.

    Operates on a deep copy so the caller's records are not mutated.
    """
    recs = copy.deepcopy(records)
    history: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    pending: list[int] = []
    start_drafts: dict[int, list[int]] = {}
    current_game: str | None = None
    rolled_back_draft_indices: set[int] = set()
    games_started = 0
    events_out: list[dict[str, Any]] = []

    for index, record in enumerate(recs):
        action = record["action"] or ""
        if action.startswith("!"):
            sig = _signature(record, action[1:])
            matches = history[sig]
            while matches and not recs[matches[-1]]["active"]:
                matches.pop()
            is_draft = record["actor_type"] == "team" and action[1:] in {"picked", "banned"}
            is_game_start = (
                record["actor_type"] == "series"
                and action[1:] == "started"
                and record["target_type"] == "game"
            )
            if is_draft or is_game_start:
                active_pending_count = sum(1 for pi in pending if recs[pi]["active"])
                if not matches:
                    in_rolled = any(
                        j in rolled_back_draft_indices and _signature(recs[j]) == sig
                        for j in range(index)
                    )
                    ever_seen = any(_signature(recs[j]) == sig for j in range(index))
                    pattern = (
                        "post_rollback_teardown"
                        if in_rolled
                        else ("previously_undone" if ever_seen else "never_seen")
                    )
                    events_out.append(
                        {
                            "issue_kind": "unmatched",
                            "event_type": record["type"],
                            "action_category": action[1:],
                            "pattern": pattern,
                            "game_number_in_session": games_started + 1,
                            "pending_active_before_undo": active_pending_count,
                            "n_pending_matches": 0,
                            "n_prior_game_matches": 0,
                        }
                    )
                elif len(matches) > 1:
                    pend_set = set(pending)
                    n_pend = sum(1 for m in matches if m in pend_set)
                    n_prior = sum(1 for m in matches if m not in pend_set)
                    if n_pend == 1 and n_prior >= 1:
                        pattern = "pending_1_plus_prior_game"
                    elif n_pend > 1:
                        pattern = "multiple_pending_matches"
                    else:
                        pattern = "prior_game_only_matches"
                    events_out.append(
                        {
                            "issue_kind": "ambiguous",
                            "event_type": record["type"],
                            "action_category": action[1:],
                            "pattern": pattern,
                            "game_number_in_session": games_started + 1,
                            "pending_active_before_undo": active_pending_count,
                            "n_pending_matches": n_pend,
                            "n_prior_game_matches": n_prior,
                        }
                    )
            if matches:
                undone_index = matches.pop()
                undone = recs[undone_index]
                undone["active"] = False
                if undone["type"] == "series-started-game":
                    game_id = undone["target_id"]
                    for draft_index in start_drafts.get(undone_index, []):
                        recs[draft_index]["active"] = False
                        rolled_back_draft_indices.add(draft_index)
                    for previous in recs[undone_index:index]:
                        if previous["game_id"] == game_id:
                            previous["active"] = False
                    if current_game == game_id:
                        current_game = None
            record["active"] = False
            continue

        history[_signature(record)].append(index)
        if record["type"] in {"team-picked-character", "team-banned-character"}:
            pending.append(index)
        elif record["type"] == "series-started-game":
            games_started += 1
            current_game = record["target_id"]
            start_drafts[index] = pending
            for draft_index in pending:
                recs[draft_index]["game_id"] = current_game
            pending = []
            record["game_id"] = current_game
        else:
            record["game_id"] = current_game

    return events_out


def prepare_session_proposed(records: list[dict[str, Any]]) -> Counter:
    """Proposed replacement for build_tables._prepare_session (NOT yet applied to build_tables.py).

    Fixes the two false-positive draft-undo patterns while keeping all other
    undo matching identical:
    1. Draft undos (team-!picked-character / team-!banned-character) match
       against active actions in the current ``pending`` draft first, so
       identical bans/picks in earlier started games of the series do not
       create false ambiguity.
    2. When ``series-!started-game`` rolls back a game and deactivates its
       attached draft actions, those deactivated actions are recorded in
       ``rolled_back_drafts``. Subsequent explicit draft-undo teardown events
       matching a rolled-back draft action consume that slot instead of
       incrementing ``unmatched_draft_undo_events``.
    """
    history: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    pending_history: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    rolled_back_drafts: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    pending: list[int] = []
    current_game: str | None = None
    start_drafts: dict[int, list[int]] = {}
    diagnostics: Counter = Counter()
    rolled_back: set[str] = set()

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

                # Check if this undo is tearing down a draft action already rolled back by series-!started-game
                rb_matches = rolled_back_drafts[sig]
                if rb_matches:
                    rb_matches.pop()
                    diagnostics["resolved_post_rollback_draft_undos"] += 1
                    record["active"] = False
                    continue

            # Standard session-wide matching for non-draft undos or fallback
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


def _extract_draft_actions_from_prepared(
    series_id: str,
    session: str,
    records: list[dict[str, Any]],
    team_side_lookup: dict[tuple[str, str, str, str], str],
) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    """Extract ordered active draft actions per game after session preparation."""
    actions: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if not rec["active"]:
            continue
        if rec["type"] not in {"team-picked-character", "team-banned-character"}:
            continue
        gid = rec["game_id"]
        if gid is None:
            continue
        key = (str(series_id), str(session), str(gid))
        team_id = str(rec["actor_id"])
        side = rec["actor_side"] or team_side_lookup.get((key[0], key[1], key[2], team_id))
        actions[key].append(
            {
                "order": len(actions[key]) + 1,
                "team_id": team_id,
                "side": side,
                "action_type": "pick" if rec["type"] == "team-picked-character" else "ban",
                "champion_id": str(rec["target_id"]),
                "champion_name": rec["target_name"],
            }
        )
    return actions


def analyze_draft_undos(
    data_dir: str | Path | None = None,
    derived_dir: str | Path = "derived",
    cache_dir: str | Path = "derived/research/F3",
    *,
    rebuild_cache: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inspect all draft_undo_unresolved sessions and test the proposed fix."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    events_file = cache_path / "draft_undo_events.parquet"
    games_file = cache_path / "draft_undo_games.parquet"

    if not rebuild_cache and events_file.is_file() and games_file.is_file():
        return pd.read_parquet(events_file), pd.read_parquet(games_file)

    data_root = _resolve_data_dir(data_dir)
    idx_map = _load_series_index(data_root)
    base = load_base_game_table(derived_dir)
    participants = pd.read_parquet(Path(derived_dir) / "participants.parquet")

    # Lookup (series_id, session, game_id, team_id) -> side and expected picked champions
    team_side_lookup: dict[tuple[str, str, str, str], str] = {}
    roster_champs_by_game: dict[tuple[str, str, str], set[tuple[str, str]]] = defaultdict(set)
    for r in participants.itertuples(index=False):
        team_side_lookup[(str(r.series_id), str(r.session), str(r.game_id), str(r.team_id))] = str(r.side)
        if r.champion_id is not None and str(r.champion_id).strip() != "":
            roster_champs_by_game[(str(r.series_id), str(r.session), str(r.game_id))].add(
                (str(r.team_id), str(r.champion_id))
            )

    flagged = base.loc[base["analysis_eligible"] & base["draft_undo_unresolved"]].copy()
    sessions_to_games: dict[tuple[str, str], dict[tuple[str, str, str], Any]] = defaultdict(dict)
    for row in flagged.itertuples(index=False):
        key = (str(row.series_id), str(row.session), str(row.game_id))
        sessions_to_games[(str(row.series_id), str(row.session))][key] = row

    event_rows: list[dict[str, Any]] = []
    game_rows: list[dict[str, Any]] = []

    by_series: dict[str, set[str]] = defaultdict(set)
    for sid, sess in sessions_to_games:
        by_series[sid].add(sess)

    for sid in sorted(by_series):
        rel = idx_map.get(sid, f"lol/events_{sid}_grid.jsonl.zst")
        fpath = data_root / rel
        for sess_num, records, _ in _sessions(fpath):
            sess_str = str(sess_num)
            if sess_str not in by_series[sid]:
                continue
            game_map = sessions_to_games[(sid, sess_str)]
            sample_row = next(iter(game_map.values()))

            # 1. Classify unresolved draft undo events under current rule
            classified = classify_unresolved_draft_undos(records)
            for ev in classified:
                event_rows.append(
                    {
                        "series_id": sid,
                        "session": sess_str,
                        "league_group": sample_row.league_group,
                        "season": sample_row.season,
                        **ev,
                    }
                )

            # 2. Test proposed rule on a fresh copy
            proposed_records = copy.deepcopy(records)
            proposed_diag = prepare_session_proposed(proposed_records)
            proposed_unresolved = any(
                proposed_diag.get(f"{kind}_{target}_undo_events", 0) > 0
                for kind in ("unmatched", "ambiguous")
                for target in ("draft", "game_start")
            )
            proposed_actions = _extract_draft_actions_from_prepared(
                sid, sess_str, proposed_records, team_side_lookup
            )

            for key, row in game_map.items():
                acts = proposed_actions.get(key, [])
                check = is_legal_draft_order(acts)
                picked_pairs = {(a["team_id"], a["champion_id"]) for a in acts if a["action_type"] == "pick"}
                expected_pairs = roster_champs_by_game.get(key, set())
                picks_match_roster = picked_pairs == expected_pairs if expected_pairs else False
                becomes_eligible = (
                    bool(row.analysis_eligible)
                    and check["n_picks"] == 10
                    and check["n_bans"] == 10
                    and not proposed_unresolved
                )
                game_rows.append(
                    {
                        "series_id": key[0],
                        "session": key[1],
                        "game_id": key[2],
                        "league_group": row.league_group,
                        "season": row.season,
                        "eval_split": row.eval_split,
                        "current_draft_eligible": bool(row.draft_eligible),
                        "proposed_draft_undo_unresolved": bool(proposed_unresolved),
                        "proposed_draft_eligible": bool(becomes_eligible),
                        "picks_match_roster": bool(picks_match_roster),
                        **check,
                    }
                )

    events_df = pd.DataFrame(event_rows)
    games_df = pd.DataFrame(game_rows)
    events_df.to_parquet(events_file, index=False)
    games_df.to_parquet(games_file, index=False)
    return events_df, games_df


def summarize_draft_undo_recovery(
    base_df: pd.DataFrame,
    undo_games_df: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize before/after Draft-universe counts by league group and eval split."""
    state = base_df.loc[base_df["analysis_eligible"]].copy()
    recovered_keys = set(
        zip(
            undo_games_df.loc[undo_games_df["proposed_draft_eligible"], "series_id"],
            undo_games_df.loc[undo_games_df["proposed_draft_eligible"], "session"],
            undo_games_df.loc[undo_games_df["proposed_draft_eligible"], "game_id"],
        )
    )
    state["recovered"] = [
        (str(r.series_id), str(r.session), str(r.game_id)) in recovered_keys
        for r in state.itertuples(index=False)
    ]
    state["draft_after"] = state["draft_eligible"] | state["recovered"]

    tbl = (
        state.groupby(["league_group", "eval_split"], dropna=False)
        .agg(
            state_games=("game_id", "count"),
            draft_before=("draft_eligible", "sum"),
            recovered_games=("recovered", "sum"),
            draft_after=("draft_after", "sum"),
        )
        .reset_index()
    )
    # Add pooled totals per split and overall
    totals = (
        state.groupby("eval_split", dropna=False)
        .agg(
            state_games=("game_id", "count"),
            draft_before=("draft_eligible", "sum"),
            recovered_games=("recovered", "sum"),
            draft_after=("draft_after", "sum"),
        )
        .reset_index()
    )
    totals.insert(0, "league_group", "ALL")
    grand = pd.DataFrame(
        [
            {
                "league_group": "ALL",
                "eval_split": "ALL",
                "state_games": int(len(state)),
                "draft_before": int(state["draft_eligible"].sum()),
                "recovered_games": int(state["recovered"].sum()),
                "draft_after": int(state["draft_after"].sum()),
            }
        ]
    )
    return pd.concat([tbl, totals, grand], ignore_index=True)
