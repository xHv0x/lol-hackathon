"""Shared data loading and aggregate summary helpers for Track A exploration notebooks.

Reuses ``src.research.splits.load_splits`` for vault/fold assignments and
``derived/quality_flags.parquet`` (``draft_eligible``) for the Draft universe.
Never modifies files under ``derived/`` and never exposes raw row-level dumps.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.research.splits import (
    DEFAULT_ASSIGNMENT_PATH,
    GAME_KEY_COLS,
    LEAGUE_GROUPS,
    get_vault_window_starts,
    load_splits,
)

DEFAULT_DERIVED_DIR = Path("derived")
DEFAULT_DATA_DIR_REL = Path("..") / "stl-hackathon-2026-grid-starter"

ROLE_ORDER: tuple[str, ...] = ("TOP", "JUNGLE", "MID", "BOT", "SUPPORT")
SPLIT_ORDER: tuple[str, ...] = ("train_only", "tuning", "confirmation", "vault")
VALID_UNIVERSES: tuple[str, ...] = ("state", "draft")

TABLE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "games",
        "filename": "games.parquet",
        "level": "game",
        "primary_key": list(GAME_KEY_COLS),
        "join_key": list(GAME_KEY_COLS),
    },
    {
        "name": "quality_flags",
        "filename": "quality_flags.parquet",
        "level": "game",
        "primary_key": list(GAME_KEY_COLS),
        "join_key": list(GAME_KEY_COLS),
    },
    {
        "name": "coverage_by_game",
        "filename": "coverage_by_game.parquet",
        "level": "game",
        "primary_key": list(GAME_KEY_COLS),
        "join_key": list(GAME_KEY_COLS),
    },
    {
        "name": "consistency_checks",
        "filename": "consistency_checks.parquet",
        "level": "team-game",
        "primary_key": [*GAME_KEY_COLS, "team_id"],
        "join_key": list(GAME_KEY_COLS),
    },
    {
        "name": "participants",
        "filename": "participants.parquet",
        "level": "player-game",
        "primary_key": [*GAME_KEY_COLS, "team_id", "player_id"],
        "join_key": list(GAME_KEY_COLS),
    },
    {
        "name": "draft_actions",
        "filename": "draft_actions.parquet",
        "level": "draft action (pick/ban)",
        "primary_key": [*GAME_KEY_COLS, "order"],
        "join_key": list(GAME_KEY_COLS),
    },
    {
        "name": "state_grid",
        "filename": "state_grid.parquet",
        "level": "team-minute",
        "primary_key": [*GAME_KEY_COLS, "team_id", "minute"],
        "join_key": list(GAME_KEY_COLS),
    },
    {
        "name": "objectives",
        "filename": "objectives.parquet",
        "level": "event",
        "primary_key": [*GAME_KEY_COLS, "event_id"],
        "join_key": list(GAME_KEY_COLS),
    },
)


def patch_sort_key(patch: Any) -> tuple[int, int, str]:
    """Sort key for LoL patch strings (e.g. '15.2' before '15.10')."""
    text = str(patch).strip()
    match = re.match(r"^(\d+)\.(\d+)$", text)
    if match:
        return (int(match.group(1)), int(match.group(2)), text)
    return (9999, 9999, text)


def resolve_data_dir(
    data_dir: Path | str | None = None,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Resolve the read-only GRID data directory from argument or STL_DATA_DIR."""
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("STL_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    base = repo_root if repo_root is not None else Path.cwd()
    return (base / DEFAULT_DATA_DIR_REL).resolve()


def _load_meta_name_map(
    meta_path: Path,
    id_col: str,
    name_col: str,
) -> dict[str, str]:
    """Load an ID -> stripped name map for LoL from a meta CSV if it exists."""
    if not meta_path.is_file():
        return {}
    df = pd.read_csv(meta_path, dtype=str, low_memory=False)
    if "title" in df.columns:
        df = df[df["title"].str.lower() == "lol"]
    if id_col not in df.columns or name_col not in df.columns:
        return {}
    pairs = df[[id_col, name_col]].dropna().drop_duplicates(subset=[id_col])
    return {
        str(row[id_col]).strip(): str(row[name_col]).strip()
        for _, row in pairs.iterrows()
    }


def _count_meta_lol_games(meta_games_path: Path) -> int | None:
    """Count total LoL games in meta/games.csv if present."""
    if not meta_games_path.is_file():
        return None
    df = pd.read_csv(meta_games_path, usecols=["title"], dtype=str, low_memory=False)
    return int((df["title"].str.lower() == "lol").sum())


@dataclass
class OverviewTables:
    """Container for all loaded Stage 0 tables, splits, and optional name maps."""

    games: pd.DataFrame
    draft_actions: pd.DataFrame
    participants: pd.DataFrame
    objectives: pd.DataFrame
    state_grid: pd.DataFrame
    quality_flags: pd.DataFrame
    consistency_checks: pd.DataFrame
    coverage_by_game: pd.DataFrame
    splits: pd.DataFrame
    exclusion_log: pd.DataFrame
    data_quality_report: dict[str, Any]
    meta_total_lol_games: int | None
    team_names: dict[str, str]
    player_names: dict[str, str]
    champion_names: dict[str, str]
    raw_games: pd.DataFrame

    def parquet_tables(self) -> dict[str, pd.DataFrame]:
        """Return the 8 Stage 0 Parquet tables keyed by canonical table name."""
        return {
            "games": self.raw_games,
            "quality_flags": self.quality_flags,
            "coverage_by_game": self.coverage_by_game,
            "consistency_checks": self.consistency_checks,
            "participants": self.participants,
            "draft_actions": self.draft_actions,
            "state_grid": self.state_grid,
            "objectives": self.objectives,
        }


@dataclass
class OverviewContext:
    """Parameter-filtered view of the Stage 0 tables for notebook sections."""

    games: pd.DataFrame
    draft_actions: pd.DataFrame
    participants: pd.DataFrame
    objectives: pd.DataFrame
    state_grid: pd.DataFrame
    quality_flags: pd.DataFrame
    universe: str
    include_vault: bool
    league_groups: tuple[str, ...]
    seasons: tuple[str, ...]
    include_flagged_clock: bool
    min_support: int
    horizon_min: int
    n_games: int
    n_universe_total: int
    n_vault_in_scope: int
    vault_window_starts: dict[str, str]

    def scope_note(self, level: str = "game", count: int | None = None, denominator: int | None = None) -> str:
        """Format a plain-text scope badge stating level, n/denom, universe, and vault status."""
        n_val = self.n_games if count is None else count
        d_val = self.n_games if denominator is None else denominator
        vault_str = "vault INCLUDED" if self.include_vault else "vault EXCLUDED"
        clock_str = "clock-flagged included" if self.include_flagged_clock else "clean-clock only"
        return (
            f"Level: {level} | n = {n_val:,} (denom = {d_val:,}) | "
            f"Universe: {self.universe.capitalize()} | {vault_str} | {clock_str}"
        )


def _normalize_key_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure game key columns are strings without mutating the input."""
    out = df.copy()
    for col in GAME_KEY_COLS:
        if col in out.columns:
            out[col] = out[col].astype(str)
    return out


def load_overview_tables(
    derived_dir: Path | str = DEFAULT_DERIVED_DIR,
    splits_path: Path | str | None = None,
    data_dir: Path | str | None = None,
) -> OverviewTables:
    """Load Stage 0 tables and join splits (via ``splits.load_splits``) and ``draft_eligible``.

    Column hygiene on ``OverviewTables.games``:
    - ``games.split`` (tournament split, e.g. 'Spring 2025') is renamed to
      ``tournament_split`` so it never collides with ``assignment.split``.
    - ``assignment.split`` ('train_only', 'tuning', 'confirmation', 'vault') is
      exposed as ``eval_split``, along with boolean ``is_vault``.
    - ``patch`` and ``season`` are kept explicitly as strings.
    - ``draft_eligible`` is joined directly from ``quality_flags.parquet``.
    """
    derived_path = Path(derived_dir)
    if splits_path is None:
        resolved_splits_path = derived_path / "research" / "splits" / "assignment.parquet"
        if not resolved_splits_path.is_file():
            resolved_splits_path = Path(DEFAULT_ASSIGNMENT_PATH)
    else:
        resolved_splits_path = Path(splits_path)

    raw_games = pd.read_parquet(derived_path / "games.parquet")
    quality_flags = pd.read_parquet(derived_path / "quality_flags.parquet")
    coverage_by_game = pd.read_parquet(derived_path / "coverage_by_game.parquet")
    consistency_checks = pd.read_parquet(derived_path / "consistency_checks.parquet")
    participants = pd.read_parquet(derived_path / "participants.parquet")
    draft_actions = pd.read_parquet(derived_path / "draft_actions.parquet")
    state_grid = pd.read_parquet(derived_path / "state_grid.parquet")
    objectives = pd.read_parquet(derived_path / "objectives.parquet")
    splits_df = load_splits(resolved_splits_path)

    ex_path = derived_path / "exclusion_log.csv"
    if ex_path.is_file():
        exclusion_log = pd.read_csv(ex_path, dtype=str)
    else:
        exclusion_log = pd.DataFrame(columns=[*GAME_KEY_COLS, "reason"])

    report_path = derived_path / "data_quality_report.json"
    if report_path.is_file():
        data_quality_report = json.loads(report_path.read_text(encoding="utf-8"))
    else:
        data_quality_report = {}

    games = _normalize_key_columns(raw_games)
    if "split" in games.columns:
        games = games.rename(columns={"split": "tournament_split"})
    if "patch" in games.columns:
        games["patch"] = games["patch"].astype(str)
    if "season" in games.columns:
        games["season"] = games["season"].astype(str)

    splits_norm = _normalize_key_columns(splits_df).rename(columns={"split": "eval_split"})
    qf_norm = _normalize_key_columns(quality_flags)

    games = games.merge(
        splits_norm[[*GAME_KEY_COLS, "league_group", "series_start_date", "eval_split", "block"]],
        on=list(GAME_KEY_COLS),
        how="left",
        validate="one_to_one",
    )
    games = games.merge(
        qf_norm[[*GAME_KEY_COLS, "draft_eligible"]],
        on=list(GAME_KEY_COLS),
        how="left",
        validate="one_to_one",
    )
    games["draft_eligible"] = games["draft_eligible"].fillna(False).astype(bool)
    games["is_vault"] = games["eval_split"].eq("vault")

    # Optional human-readable names from read-only GRID meta/ directory
    resolved_data = resolve_data_dir(data_dir, repo_root=derived_path.resolve().parent)
    meta_dir = resolved_data / "meta"
    team_names = _load_meta_name_map(meta_dir / "teams.csv", "team_id", "name")
    player_names = _load_meta_name_map(meta_dir / "players.csv", "player_id", "name")
    champion_names = _load_meta_name_map(meta_dir / "characters.csv", "character_id", "name")
    meta_total_lol_games = _count_meta_lol_games(meta_dir / "games.csv")

    # Fill any missing champion names directly from draft_actions.champion_name
    if {"champion_id", "champion_name"}.issubset(draft_actions.columns):
        da_names = (
            draft_actions[["champion_id", "champion_name"]]
            .dropna()
            .drop_duplicates(subset=["champion_id"])
        )
        for _, row in da_names.iterrows():
            cid = str(row["champion_id"]).strip()
            if cid not in champion_names:
                champion_names[cid] = str(row["champion_name"]).strip()

    return OverviewTables(
        games=games,
        draft_actions=draft_actions,
        participants=participants,
        objectives=objectives,
        state_grid=state_grid,
        quality_flags=quality_flags,
        consistency_checks=consistency_checks,
        coverage_by_game=coverage_by_game,
        splits=splits_df,
        exclusion_log=exclusion_log,
        data_quality_report=data_quality_report,
        meta_total_lol_games=meta_total_lol_games,
        team_names=team_names,
        player_names=player_names,
        champion_names=champion_names,
        raw_games=raw_games,
    )


def filter_games(
    tables: OverviewTables,
    *,
    universe: str = "state",
    include_vault: bool = False,
    league_groups: Sequence[str] = LEAGUE_GROUPS,
    seasons: Sequence[int | str] = (2025, 2026),
    include_flagged_clock: bool = True,
) -> pd.DataFrame:
    """Filter ``tables.games`` according to the notebook Parameters cell."""
    universe_norm = str(universe).strip().lower()
    if universe_norm not in VALID_UNIVERSES:
        raise ValueError(f"universe must be one of {VALID_UNIVERSES}, got {universe!r}")

    df = tables.games.copy()
    if universe_norm == "state":
        mask = df["analysis_eligible"].astype(bool)
    else:
        mask = df["draft_eligible"].astype(bool)

    if not include_vault:
        mask &= ~df["is_vault"].astype(bool)

    lg_set = {str(lg).strip() for lg in league_groups}
    mask &= df["league_group"].astype(str).isin(lg_set)

    season_set = {str(s).strip() for s in seasons}
    mask &= df["season"].astype(str).isin(season_set)

    if not include_flagged_clock:
        mask &= ~df["clock_regression"].fillna(False).astype(bool)

    return df.loc[mask].copy().reset_index(drop=True)


def build_overview_context(
    tables: OverviewTables,
    *,
    universe: str = "state",
    include_vault: bool = False,
    league_groups: Sequence[str] = LEAGUE_GROUPS,
    seasons: Sequence[int | str] = (2025, 2026),
    include_flagged_clock: bool = True,
    min_support: int = 20,
    horizon_min: int = 15,
) -> OverviewContext:
    """Build parameter-filtered subsets of all tables aligned on game keys."""
    universe_norm = str(universe).strip().lower()
    games_f = filter_games(
        tables,
        universe=universe_norm,
        include_vault=include_vault,
        league_groups=league_groups,
        seasons=seasons,
        include_flagged_clock=include_flagged_clock,
    )
    keys = games_f[list(GAME_KEY_COLS)].drop_duplicates()

    def _subset(df: pd.DataFrame) -> pd.DataFrame:
        if keys.empty or df.empty:
            return df.iloc[0:0].copy()
        norm = _normalize_key_columns(df)
        return norm.merge(keys, on=list(GAME_KEY_COLS), how="inner")

    univ_col = "analysis_eligible" if universe_norm == "state" else "draft_eligible"
    n_univ_total = int(tables.games[univ_col].astype(bool).sum())
    n_vault_in_scope = int(games_f["is_vault"].astype(bool).sum())

    return OverviewContext(
        games=games_f,
        draft_actions=_subset(tables.draft_actions),
        participants=_subset(tables.participants),
        objectives=_subset(tables.objectives),
        state_grid=_subset(tables.state_grid),
        quality_flags=_subset(tables.quality_flags),
        universe=universe_norm,
        include_vault=bool(include_vault),
        league_groups=tuple(str(lg) for lg in league_groups),
        seasons=tuple(str(s) for s in seasons),
        include_flagged_clock=bool(include_flagged_clock),
        min_support=int(min_support),
        horizon_min=int(horizon_min),
        n_games=len(games_f),
        n_universe_total=n_univ_total,
        n_vault_in_scope=n_vault_in_scope,
        vault_window_starts=get_vault_window_starts(tables.splits),
    )


# ---------------------------------------------------------------------------
# Section 1: Tables, schemas, joins, and key checks
# ---------------------------------------------------------------------------


def summarize_table_inventory(tables: OverviewTables) -> pd.DataFrame:
    """Return one summary row per Stage 0 Parquet table (rows, cols, level, keys)."""
    parquet_map = tables.parquet_tables()
    rows: list[dict[str, Any]] = []
    for spec in TABLE_SPECS:
        df = parquet_map[spec["name"]]
        distinct_games = int(df[list(GAME_KEY_COLS)].drop_duplicates().shape[0]) if not df.empty else 0
        rows.append(
            {
                "table": spec["filename"],
                "level": spec["level"],
                "rows": int(len(df)),
                "columns": int(df.shape[1]),
                "distinct_games": distinct_games,
                "primary_key": "(" + ", ".join(spec["primary_key"]) + ")",
                "join_to_games": "(" + ", ".join(spec["join_key"]) + ")",
            }
        )
    return pd.DataFrame(rows)


def summarize_table_dtypes(tables: OverviewTables) -> pd.DataFrame:
    """Return column dtype counts per table (compact structural overview, no raw rows)."""
    parquet_map = tables.parquet_tables()
    rows: list[dict[str, Any]] = []
    for spec in TABLE_SPECS:
        df = parquet_map[spec["name"]]
        dtype_counts = df.dtypes.astype(str).value_counts().to_dict()
        summary_str = ", ".join(f"{k}: {int(v)}" for k, v in sorted(dtype_counts.items()))
        rows.append(
            {
                "table": spec["filename"],
                "level": spec["level"],
                "n_columns": int(df.shape[1]),
                "dtype_breakdown": summary_str,
            }
        )
    return pd.DataFrame(rows)


def build_join_schema_table() -> pd.DataFrame:
    """Describe how the Stage 0 tables and split assignment connect."""
    return pd.DataFrame(
        [
            {
                "child_table": "quality_flags.parquet",
                "parent_table": "games.parquet",
                "join_keys": "(series_id, session, game_id)",
                "cardinality": "1 : 1",
                "notes": "Defines draft_eligible and quality/review flags per game.",
            },
            {
                "child_table": "coverage_by_game.parquet",
                "parent_table": "games.parquet",
                "join_keys": "(series_id, session, game_id)",
                "cardinality": "1 : 1",
                "notes": "Boolean field-presence indicators per game.",
            },
            {
                "child_table": "derived/research/splits/assignment.parquet",
                "parent_table": "games.parquet",
                "join_keys": "(series_id, session, game_id)",
                "cardinality": "1 : 1",
                "notes": "Vault and development folds from splits.load_splits(); rename split cols on join.",
            },
            {
                "child_table": "consistency_checks.parquet",
                "parent_table": "games.parquet",
                "join_keys": "(series_id, session, game_id) + team_id",
                "cardinality": "2 : 1",
                "notes": "2 team rows per game; checks final player sums against team totals.",
            },
            {
                "child_table": "participants.parquet",
                "parent_table": "games.parquet",
                "join_keys": "(series_id, session, game_id) + team_id, player_id",
                "cardinality": "10 : 1 (+15 extra sub rows)",
                "notes": "Roster rows with F2 realized_role & confidence; 15 extra rows have null role.",
            },
            {
                "child_table": "draft_actions.parquet",
                "parent_table": "games.parquet",
                "join_keys": "(series_id, session, game_id) + order",
                "cardinality": "20 : 1 (complete drafts)",
                "notes": "Ordered picks & bans; pick rows link to participants via (game key, team_id, player_id).",
            },
            {
                "child_table": "state_grid.parquet",
                "parent_table": "games.parquet",
                "join_keys": "(series_id, session, game_id) + team_id, minute",
                "cardinality": "2*M : 1",
                "notes": "Team-minute snapshots from minute 0 through final completed minute.",
            },
            {
                "child_table": "objectives.parquet",
                "parent_table": "games.parquet",
                "join_keys": "(series_id, session, game_id) + event_id",
                "cardinality": "N : 1",
                "notes": "Kills, towers, inhibitors, dragons, grubs, herald, baron, atakhan.",
            },
        ]
    )


def check_table_keys(tables: OverviewTables) -> pd.DataFrame:
    """Run F1-style key uniqueness, null-key, orphan-game, and missing-game checks."""
    parquet_map = tables.parquet_tables()
    games_df = _normalize_key_columns(parquet_map["games"])
    game_set = set(games_df[list(GAME_KEY_COLS)].itertuples(index=False, name=None))

    results: list[dict[str, Any]] = []
    for spec in TABLE_SPECS:
        df = _normalize_key_columns(parquet_map[spec["name"]])
        key_cols = spec["primary_key"]
        n_rows = int(len(df))
        n_null_key = int(df[key_cols].isna().any(axis=1).sum()) if n_rows else 0
        n_dup = int(df.duplicated(subset=key_cols).sum()) if n_rows else 0
        table_games = set(df[list(GAME_KEY_COLS)].itertuples(index=False, name=None)) if n_rows else set()
        n_orphans = len(table_games - game_set)
        n_missing = len(game_set - table_games)
        results.append(
            {
                "table": spec["filename"],
                "level": spec["level"],
                "rows": n_rows,
                "key": ", ".join(key_cols),
                "null_in_key": n_null_key,
                "duplicate_keys": n_dup,
                "distinct_games": len(table_games),
                "orphan_games": n_orphans,
                "missing_games": n_missing,
                "clean": (n_null_key == 0 and n_dup == 0 and n_orphans == 0 and n_missing == 0),
            }
        )
    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Section 2: Game counts and eligibility waterfall
# ---------------------------------------------------------------------------


def build_eligibility_waterfall(tables: OverviewTables) -> pd.DataFrame:
    """Build the game-level eligibility waterfall from all GRID LoL games down to Draft."""
    games = tables.games
    ex = tables.exclusion_log

    n_valid = int(len(games))
    n_excluded_distinct = (
        int(ex[list(GAME_KEY_COLS)].drop_duplicates().shape[0])
        if not ex.empty and set(GAME_KEY_COLS).issubset(ex.columns)
        else 0
    )
    total_all = tables.meta_total_lol_games if tables.meta_total_lol_games is not None else (n_valid + n_excluded_distinct)

    n_observed = int(games["feed_game_observed"].fillna(False).astype(bool).sum())
    n_state = int(games["analysis_eligible"].fillna(False).astype(bool).sum())
    n_draft_complete = int(
        (games["analysis_eligible"].astype(bool) & games["draft_complete"].fillna(False).astype(bool)).sum()
    )
    n_draft = int(games["draft_eligible"].fillna(False).astype(bool).sum())

    n_state_non_vault = int((games["analysis_eligible"].astype(bool) & ~games["is_vault"].astype(bool)).sum())
    n_state_vault = int((games["analysis_eligible"].astype(bool) & games["is_vault"].astype(bool)).sum())
    n_state_clean_clock = int(
        (games["analysis_eligible"].astype(bool) & ~games["clock_regression"].fillna(False).astype(bool)).sum()
    )

    # Describe exclusion reasons concisely
    if not ex.empty and "reason" in ex.columns:
        reason_counts = ex["reason"].value_counts().to_dict()
        excl_note = (
            f"{n_excluded_distinct} distinct games excluded "
            f"({len(ex)} log rows: "
            + ", ".join(f"{k}={int(v)}" for k, v in reason_counts.items())
            + ")"
        )
    else:
        excl_note = f"{total_all - n_valid} excluded before Stage 0"

    steps = [
        ("All GRID LoL games (meta/games.csv)", total_all, 0, False, "Starting metadata universe"),
        ("Valid sessions (session_valid=True)", n_valid, total_all - n_valid, False, excl_note),
        ("Observed in feed", n_observed, n_valid - n_observed, False, "0 lost (all valid sessions observed)"),
        ("State universe (analysis_eligible)", n_state, n_observed - n_state, True, "Winner matches metadata in all observed games"),
        ("Complete draft (10 picks + 10 bans)", n_draft_complete, n_state - n_draft_complete, True, "Incomplete drafts (<10 picks or <10 bans)"),
        ("Draft universe (draft_eligible)", n_draft, n_draft_complete - n_draft, True, "0 lost to draft_undo_unresolved after F3-fix"),
        ("State universe — non-vault dev games", n_state_non_vault, n_state_vault, True, f"{n_state_vault} games held out in per-league vault"),
        ("State universe — clean clock (sensitivity)", n_state_clean_clock, n_state - n_state_clean_clock, True, f"{n_state - n_state_clean_clock} games with clock_regression flag"),
    ]
    rows = []
    for label, rem, lost, show_state_share, reason in steps:
        share_of_state = (round(100.0 * rem / n_state, 2) if n_state else 0.0) if show_state_share else np.nan
        rows.append(
            {
                "step": label,
                "games_remaining": int(rem),
                "games_lost": int(lost),
                "share_of_all_pct": round(100.0 * rem / total_all, 2) if total_all else 0.0,
                "share_of_state_pct": share_of_state,
                "note": reason,
            }
        )
    return pd.DataFrame(rows)


def summarize_universe_and_splits(tables: OverviewTables) -> pd.DataFrame:
    """Summarize State and Draft game counts by evaluation split and key flags."""
    games = tables.games
    rows = []
    for label, col in (("State (analysis_eligible)", "analysis_eligible"), ("Draft (draft_eligible)", "draft_eligible")):
        sub = games[games[col].astype(bool)]
        counts = sub["eval_split"].value_counts().to_dict()
        rows.append(
            {
                "universe": label,
                "total_games": int(len(sub)),
                "train_only": int(counts.get("train_only", 0)),
                "tuning": int(counts.get("tuning", 0)),
                "confirmation": int(counts.get("confirmation", 0)),
                "non_vault_dev": int((~sub["is_vault"]).sum()),
                "vault": int(counts.get("vault", 0)),
                "clock_regression": int(sub["clock_regression"].fillna(False).astype(bool).sum()),
                "incomplete_draft": int((~sub["draft_complete"].fillna(False).astype(bool)).sum()),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Section 3: Missing values, role coverage, and duplicates
# ---------------------------------------------------------------------------


def summarize_missing_values(tables: OverviewTables) -> pd.DataFrame:
    """Return null count and null share for every column across all 8 Stage 0 tables."""
    parquet_map = tables.parquet_tables()
    rows: list[dict[str, Any]] = []
    for spec in TABLE_SPECS:
        df = parquet_map[spec["name"]]
        n_rows = int(len(df))
        for col in df.columns:
            null_count = int(df[col].isna().sum())
            null_pct = round(100.0 * null_count / n_rows, 2) if n_rows else 0.0
            if null_count == n_rows and n_rows > 0:
                status = "completely_empty"
            elif null_count > 0:
                status = "partially_null"
            else:
                status = "complete"
            rows.append(
                {
                    "table": spec["filename"],
                    "level": spec["level"],
                    "column": col,
                    "dtype": str(df[col].dtype),
                    "rows": n_rows,
                    "null_count": null_count,
                    "null_pct": null_pct,
                    "status": status,
                }
            )
    return pd.DataFrame(rows)


def summarize_role_null_breakdown(tables: OverviewTables) -> pd.DataFrame:
    """Break down filled vs. null realized_role in participants and draft_actions."""
    rows: list[dict[str, Any]] = []

    part = tables.participants
    if not part.empty:
        part_grp = (
            part.assign(role_filled=part["realized_role"].notna())
            .groupby(["participation_status", "role_filled"], dropna=False)
            .size()
            .reset_index(name="rows")
        )
        total_part = len(part)
        for _, r in part_grp.iterrows():
            rows.append(
                {
                    "table": "participants.parquet",
                    "subgroup": f"participation_status={r['participation_status']}",
                    "role_status": "filled" if r["role_filled"] else "null",
                    "rows": int(r["rows"]),
                    "share_of_table_pct": round(100.0 * int(r["rows"]) / total_part, 2),
                }
            )

    da = tables.draft_actions
    if not da.empty:
        da_grp = (
            da.assign(role_filled=da["realized_role"].notna())
            .groupby(["action_type", "role_filled"], dropna=False)
            .size()
            .reset_index(name="rows")
        )
        total_da = len(da)
        for _, r in da_grp.iterrows():
            rows.append(
                {
                    "table": "draft_actions.parquet",
                    "subgroup": f"action_type={r['action_type']}",
                    "role_status": "filled" if r["role_filled"] else "null",
                    "rows": int(r["rows"]),
                    "share_of_table_pct": round(100.0 * int(r["rows"]) / total_da, 2),
                }
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Section 4: Games across time, leagues, teams, and patches
# ---------------------------------------------------------------------------


def games_by_month_and_league(ctx: OverviewContext) -> pd.DataFrame:
    """Game counts by UTC calendar month (YYYY-MM) and league group."""
    if ctx.games.empty:
        return pd.DataFrame(columns=[*LEAGUE_GROUPS, "total"])
    df = ctx.games.copy()
    dt = pd.to_datetime(df["date"], utc=True)
    df["year_month"] = dt.dt.strftime("%Y-%m")
    piv = (
        df.pivot_table(
            index="year_month",
            columns="league_group",
            values="game_id",
            aggfunc="count",
            fill_value=0,
        )
        .sort_index()
    )
    cols = [lg for lg in LEAGUE_GROUPS if lg in piv.columns]
    piv = piv.reindex(columns=cols, fill_value=0)
    piv["total"] = piv.sum(axis=1)
    piv.index.name = "year_month"
    return piv


def games_by_league_season_split(ctx: OverviewContext) -> pd.DataFrame:
    """Game counts by league group, season, and evaluation split."""
    if ctx.games.empty:
        return pd.DataFrame(columns=["league_group", "season", *SPLIT_ORDER, "total"])
    piv = (
        ctx.games.pivot_table(
            index=["league_group", "season"],
            columns="eval_split",
            values="game_id",
            aggfunc="count",
            fill_value=0,
        )
        .reindex(columns=list(SPLIT_ORDER), fill_value=0)
    )
    piv["total"] = piv.sum(axis=1)
    totals = piv.sum(axis=0).to_frame().T
    totals.index = pd.MultiIndex.from_tuples([("ALL", "all")], names=["league_group", "season"])
    out = pd.concat([piv, totals]).reset_index()
    out.columns.name = None
    return out


def games_per_team_with_roster_changes(
    ctx: OverviewContext,
    tables: OverviewTables,
) -> pd.DataFrame:
    """Games per team with distinct active players and 5-player lineup counts (roster churn)."""
    if ctx.games.empty:
        return pd.DataFrame(
            {
                "team_id": pd.Series(dtype="object"),
                "team_name": pd.Series(dtype="object"),
                "league_group": pd.Series(dtype="object"),
                "seasons": pd.Series(dtype="object"),
                "games": pd.Series(dtype="int64"),
                "distinct_players": pd.Series(dtype="int64"),
                "distinct_lineups": pd.Series(dtype="int64"),
                "had_roster_change": pd.Series(dtype="bool"),
            }
        )

    blue = ctx.games[[*GAME_KEY_COLS, "blue_team_id", "league_group", "season"]].rename(
        columns={"blue_team_id": "team_id"}
    )
    red = ctx.games[[*GAME_KEY_COLS, "red_team_id", "league_group", "season"]].rename(
        columns={"red_team_id": "team_id"}
    )
    team_games = pd.concat([blue, red], ignore_index=True)
    team_games["team_id"] = team_games["team_id"].astype(str)

    # Use assigned (5-player) participants so inactive sub rows don't distort lineup counts
    part = ctx.participants.copy()
    if not part.empty:
        part["team_id"] = part["team_id"].astype(str)
        part["player_id"] = part["player_id"].astype(str)
        assigned = part[part["realized_role"].notna()] if "realized_role" in part.columns else part
        if assigned.empty:
            assigned = part
        players_per_team = assigned.groupby("team_id")["player_id"].nunique()
        lineups = (
            assigned.groupby([*GAME_KEY_COLS, "team_id"])["player_id"]
            .apply(lambda s: tuple(sorted(s.unique())))
            .reset_index(name="lineup")
        )
        lineups_per_team = lineups.groupby("team_id")["lineup"].nunique()
    else:
        players_per_team = pd.Series(dtype="int64")
        lineups_per_team = pd.Series(dtype="int64")

    agg = (
        team_games.groupby("team_id")
        .agg(
            games=("game_id", "count"),
            league_group=("league_group", lambda s: "/".join(sorted(set(s.astype(str))))),
            seasons=("season", lambda s: "/".join(sorted(set(s.astype(str))))),
        )
        .reset_index()
    )
    agg["team_name"] = agg["team_id"].map(lambda tid: tables.team_names.get(tid, tid))
    agg["distinct_players"] = agg["team_id"].map(players_per_team).fillna(0).astype(int)
    agg["distinct_lineups"] = agg["team_id"].map(lineups_per_team).fillna(0).astype(int)
    agg["had_roster_change"] = (agg["distinct_players"] > 5) | (agg["distinct_lineups"] > 1)

    cols = [
        "team_id",
        "team_name",
        "league_group",
        "seasons",
        "games",
        "distinct_players",
        "distinct_lineups",
        "had_roster_change",
    ]
    return agg[cols].sort_values(by=["games", "team_name"], ascending=[False, True]).reset_index(drop=True)


def games_per_patch(ctx: OverviewContext) -> pd.DataFrame:
    """Games per patch with patch strictly preserved as text and sorted naturally."""
    if ctx.games.empty:
        return pd.DataFrame(columns=["patch", "games", "share_pct", "seasons", "leagues"])
    df = ctx.games.copy()
    df["patch"] = df["patch"].astype(str)
    agg = (
        df.groupby("patch", dropna=False)
        .agg(
            games=("game_id", "count"),
            seasons=("season", lambda s: "/".join(sorted(set(s.astype(str))))),
            leagues=("league_group", lambda s: ", ".join(sorted(set(s.astype(str))))),
        )
        .reset_index()
    )
    agg["share_pct"] = (100.0 * agg["games"] / len(df)).round(2)
    agg["_sort"] = agg["patch"].map(patch_sort_key)
    agg = agg.sort_values("_sort").drop(columns=["_sort"]).reset_index(drop=True)
    return agg[["patch", "games", "share_pct", "seasons", "leagues"]]


# ---------------------------------------------------------------------------
# Section 5: Champion and player representation (including champion x role)
# ---------------------------------------------------------------------------


def champion_pick_ban_summary(
    ctx: OverviewContext,
    tables: OverviewTables,
) -> pd.DataFrame:
    """Picks, bans, and distinct-game presence per champion."""
    cols = [
        "champion_id",
        "champion_name",
        "picks",
        "bans",
        "total_actions",
        "distinct_games_picked",
        "distinct_games_present",
        "presence_pct",
        "below_min_support",
    ]
    if ctx.draft_actions.empty or ctx.n_games == 0:
        return pd.DataFrame(
            {
                "champion_id": pd.Series(dtype="object"),
                "champion_name": pd.Series(dtype="object"),
                "picks": pd.Series(dtype="int64"),
                "bans": pd.Series(dtype="int64"),
                "total_actions": pd.Series(dtype="int64"),
                "distinct_games_picked": pd.Series(dtype="int64"),
                "distinct_games_present": pd.Series(dtype="int64"),
                "presence_pct": pd.Series(dtype="float64"),
                "below_min_support": pd.Series(dtype="bool"),
            }
        )

    da = ctx.draft_actions.copy()
    da["champion_id"] = da["champion_id"].astype(str)
    da["game_key"] = da[list(GAME_KEY_COLS)].astype(str).agg("|".join, axis=1)

    picks_mask = da["action_type"] == "pick"
    bans_mask = da["action_type"] == "ban"

    pick_counts = da.loc[picks_mask].groupby("champion_id").size().rename("picks")
    ban_counts = da.loc[bans_mask].groupby("champion_id").size().rename("bans")
    games_picked = da.loc[picks_mask].groupby("champion_id")["game_key"].nunique().rename("distinct_games_picked")
    games_present = da.groupby("champion_id")["game_key"].nunique().rename("distinct_games_present")

    summary = pd.concat([pick_counts, ban_counts, games_picked, games_present], axis=1).fillna(0).astype(int)
    summary = summary.reset_index()
    summary["total_actions"] = summary["picks"] + summary["bans"]
    summary["presence_pct"] = (100.0 * summary["distinct_games_present"] / ctx.n_games).round(2)
    summary["below_min_support"] = summary["distinct_games_picked"] < ctx.min_support
    summary["champion_name"] = summary["champion_id"].map(lambda cid: tables.champion_names.get(cid, cid))

    return (
        summary[cols]
        .sort_values(by=["total_actions", "picks", "champion_name"], ascending=[False, False, True])
        .reset_index(drop=True)
    )


def champion_support_summary(champ_df: pd.DataFrame, min_support: int) -> dict[str, Any]:
    """Summarize champion sample support relative to ``min_support`` games."""
    if champ_df.empty:
        return {
            "champions_in_draft": 0,
            "champions_picked": 0,
            "picked_below_min_support": 0,
            "share_picked_below_min_support_pct": 0.0,
            "all_below_min_support": 0,
            "share_all_below_min_support_pct": 0.0,
            "median_games_picked": 0.0,
            "min_support": int(min_support),
        }
    picked = champ_df[champ_df["distinct_games_picked"] > 0]
    n_all = int(len(champ_df))
    n_picked = int(len(picked))
    picked_below = int((picked["distinct_games_picked"] < min_support).sum())
    all_below = int((champ_df["distinct_games_picked"] < min_support).sum())
    return {
        "champions_in_draft": n_all,
        "champions_picked": n_picked,
        "picked_below_min_support": picked_below,
        "share_picked_below_min_support_pct": round(100.0 * picked_below / n_picked, 2) if n_picked else 0.0,
        "all_below_min_support": all_below,
        "share_all_below_min_support_pct": round(100.0 * all_below / n_all, 2) if n_all else 0.0,
        "median_games_picked": float(picked["distinct_games_picked"].median()) if n_picked else 0.0,
        "min_support": int(min_support),
    }


def champion_picks_by_role(
    ctx: OverviewContext,
    tables: OverviewTables,
) -> pd.DataFrame:
    """Picks per champion broken down by inferred ``realized_role`` (multi-role / flex view).

    Counts pick rows with non-null ``realized_role`` in ``ctx.draft_actions``
    (or falls back to ``ctx.participants`` if ``draft_actions`` is empty).
    ``meaningful_flex`` follows F2 / D-004: >= 2 off-role picks and >= 10% off-role share.
    """
    cols = [
        "champion_id",
        "champion_name",
        *ROLE_ORDER,
        "total_picks",
        "distinct_games",
        "n_roles",
        "primary_role",
        "primary_role_pct",
        "off_role_picks",
        "off_role_pct",
        "meaningful_flex",
    ]
    def _empty_roles_df() -> pd.DataFrame:
        data: dict[str, pd.Series] = {
            "champion_id": pd.Series(dtype="object"),
            "champion_name": pd.Series(dtype="object"),
        }
        for role in ROLE_ORDER:
            data[role] = pd.Series(dtype="int64")
        data.update(
            {
                "total_picks": pd.Series(dtype="int64"),
                "distinct_games": pd.Series(dtype="int64"),
                "n_roles": pd.Series(dtype="int64"),
                "primary_role": pd.Series(dtype="object"),
                "primary_role_pct": pd.Series(dtype="float64"),
                "off_role_picks": pd.Series(dtype="int64"),
                "off_role_pct": pd.Series(dtype="float64"),
                "meaningful_flex": pd.Series(dtype="bool"),
            }
        )
        return pd.DataFrame(data)

    if ctx.draft_actions.empty:
        return _empty_roles_df()

    picks = ctx.draft_actions[
        (ctx.draft_actions["action_type"] == "pick") & ctx.draft_actions["realized_role"].notna()
    ].copy()
    if picks.empty:
        return _empty_roles_df()

    picks["champion_id"] = picks["champion_id"].astype(str)
    picks["game_key"] = picks[list(GAME_KEY_COLS)].astype(str).agg("|".join, axis=1)

    piv = (
        picks.pivot_table(
            index="champion_id",
            columns="realized_role",
            values="game_id",
            aggfunc="count",
            fill_value=0,
        )
        .reindex(columns=list(ROLE_ORDER), fill_value=0)
    )
    distinct_games = picks.groupby("champion_id")["game_key"].nunique()

    out = piv.copy()
    out["total_picks"] = out[list(ROLE_ORDER)].sum(axis=1).astype(int)
    out["distinct_games"] = distinct_games.reindex(out.index).fillna(0).astype(int)
    out["n_roles"] = (out[list(ROLE_ORDER)] > 0).sum(axis=1).astype(int)
    out["primary_role"] = out[list(ROLE_ORDER)].idxmax(axis=1)
    primary_counts = out[list(ROLE_ORDER)].max(axis=1)
    out["off_role_picks"] = (out["total_picks"] - primary_counts).astype(int)
    out["primary_role_pct"] = (100.0 * primary_counts / out["total_picks"]).round(1)
    out["off_role_pct"] = (100.0 * out["off_role_picks"] / out["total_picks"]).round(1)
    out["meaningful_flex"] = (out["off_role_picks"] >= 2) & (out["off_role_pct"] >= 10.0)

    out = out.reset_index()
    out["champion_name"] = out["champion_id"].map(lambda cid: tables.champion_names.get(cid, cid))
    return (
        out[cols]
        .sort_values(by=["meaningful_flex", "off_role_picks", "total_picks"], ascending=[False, False, False])
        .reset_index(drop=True)
    )


def player_representation_summary(
    ctx: OverviewContext,
    tables: OverviewTables,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Summarize games per active assigned player and overall player-support stats."""
    cols = ["player_id", "player_name", "games", "distinct_champions", "main_role", "below_min_support"]
    if ctx.participants.empty:
        return (
            pd.DataFrame(
                {
                    "player_id": pd.Series(dtype="object"),
                    "player_name": pd.Series(dtype="object"),
                    "games": pd.Series(dtype="int64"),
                    "distinct_champions": pd.Series(dtype="int64"),
                    "main_role": pd.Series(dtype="object"),
                    "below_min_support": pd.Series(dtype="bool"),
                }
            ),
            {
                "n_players": 0,
                "total_player_games": 0,
                "median_games": 0.0,
                "p25_games": 0.0,
                "p75_games": 0.0,
                "min_games": 0,
                "max_games": 0,
                "below_min_support": 0,
                "share_below_min_support_pct": 0.0,
            },
        )

    part = ctx.participants.copy()
    # Count active assigned rows (excluding extra inactive/unassigned 11th rows)
    assigned = part[part["realized_role"].notna()].copy()
    if assigned.empty:
        assigned = part.copy()
    assigned["player_id"] = assigned["player_id"].astype(str)
    assigned["game_key"] = assigned[list(GAME_KEY_COLS)].astype(str).agg("|".join, axis=1)

    agg = (
        assigned.groupby("player_id")
        .agg(
            games=("game_key", "nunique"),
            distinct_champions=("champion_id", "nunique"),
            main_role=("realized_role", lambda s: s.mode().iloc[0] if not s.dropna().empty else None),
        )
        .reset_index()
    )
    agg["player_name"] = agg["player_id"].map(lambda pid: tables.player_names.get(pid, pid))
    agg["below_min_support"] = agg["games"] < ctx.min_support
    agg = agg[cols].sort_values(by=["games", "player_name"], ascending=[False, True]).reset_index(drop=True)

    g = agg["games"]
    n_players = int(len(agg))
    below = int(agg["below_min_support"].sum())
    stats = {
        "n_players": n_players,
        "total_player_games": int(g.sum()),
        "median_games": float(g.median()) if n_players else 0.0,
        "p25_games": float(g.quantile(0.25)) if n_players else 0.0,
        "p75_games": float(g.quantile(0.75)) if n_players else 0.0,
        "min_games": int(g.min()) if n_players else 0,
        "max_games": int(g.max()) if n_players else 0,
        "below_min_support": below,
        "share_below_min_support_pct": round(100.0 * below / n_players, 2) if n_players else 0.0,
    }
    return agg, stats


def player_champion_pair_summary(
    ctx: OverviewContext,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Summarize games per (player, champion) pair as an aggregate bucket distribution.

    Returns ``(bucket_df, pair_counts_array, summary_stats)`` — never raw pair rows.
    """
    bucket_cols = ["games_bucket", "n_pairs", "share_of_pairs_pct", "total_picks", "share_of_picks_pct"]
    if ctx.participants.empty:
        return pd.DataFrame(columns=bucket_cols), np.array([], dtype=int), {
            "n_pairs": 0,
            "total_picks": 0,
            "median_games": 0.0,
            "p90_games": 0.0,
            "max_games": 0,
            "pairs_ge_10": 0,
            "share_ge_10_pct": 0.0,
            "pairs_eq_1": 0,
            "share_eq_1_pct": 0.0,
        }

    part = ctx.participants.copy()
    assigned = part[part["realized_role"].notna()].copy()
    if assigned.empty:
        assigned = part.copy()
    assigned["game_key"] = assigned[list(GAME_KEY_COLS)].astype(str).agg("|".join, axis=1)

    pair_counts = (
        assigned.groupby(["player_id", "champion_id"])["game_key"]
        .nunique()
        .to_numpy(dtype=int)
    )
    n_pairs = int(len(pair_counts))
    total_picks = int(pair_counts.sum())

    bins = [
        ("1", (pair_counts == 1)),
        ("2-3", (pair_counts >= 2) & (pair_counts <= 3)),
        ("4-5", (pair_counts >= 4) & (pair_counts <= 5)),
        ("6-9", (pair_counts >= 6) & (pair_counts <= 9)),
        ("10-19", (pair_counts >= 10) & (pair_counts <= 19)),
        ("20+", (pair_counts >= 20)),
    ]
    rows = []
    for label, mask in bins:
        cnt = int(mask.sum())
        picks = int(pair_counts[mask].sum())
        rows.append(
            {
                "games_bucket": label,
                "n_pairs": cnt,
                "share_of_pairs_pct": round(100.0 * cnt / n_pairs, 2) if n_pairs else 0.0,
                "total_picks": picks,
                "share_of_picks_pct": round(100.0 * picks / total_picks, 2) if total_picks else 0.0,
            }
        )

    ge_10 = int((pair_counts >= 10).sum())
    eq_1 = int((pair_counts == 1).sum())
    stats = {
        "n_pairs": n_pairs,
        "total_picks": total_picks,
        "median_games": float(np.median(pair_counts)) if n_pairs else 0.0,
        "p90_games": float(np.percentile(pair_counts, 90)) if n_pairs else 0.0,
        "max_games": int(pair_counts.max()) if n_pairs else 0,
        "pairs_ge_10": ge_10,
        "share_ge_10_pct": round(100.0 * ge_10 / n_pairs, 2) if n_pairs else 0.0,
        "pairs_eq_1": eq_1,
        "share_eq_1_pct": round(100.0 * eq_1 / n_pairs, 2) if n_pairs else 0.0,
    }
    return pd.DataFrame(rows), pair_counts, stats


# ---------------------------------------------------------------------------
# Section 6: Minute-level coverage, staleness, objectives, and lane swaps
# ---------------------------------------------------------------------------


def minute_gold_coverage_and_survival(ctx: OverviewContext) -> pd.DataFrame:
    """For each minute 0..max_minute, count games still running and games with both-team gold."""
    cols = [
        "minute",
        "games_still_running",
        "games_with_both_team_gold",
        "share_of_all_games_pct",
        "share_of_running_games_pct",
    ]
    if ctx.games.empty or ctx.state_grid.empty:
        return pd.DataFrame(columns=cols)

    durations = pd.to_numeric(ctx.games["duration_seconds"], errors="coerce")
    sg = ctx.state_grid.copy()
    valid_gold = sg[sg["gold"].notna()]
    both_teams_per_min = (
        valid_gold.groupby(["minute", *GAME_KEY_COLS])["team_id"]
        .nunique()
        .reset_index(name="n_teams")
    )
    both_counts = (
        both_teams_per_min[both_teams_per_min["n_teams"] == 2]
        .groupby("minute")
        .size()
        .to_dict()
    )

    max_min = int(max(sg["minute"].max(), int(durations.max() // 60) if durations.notna().any() else 0))
    n_games = ctx.n_games
    rows = []
    for minute in range(0, max_min + 1):
        running = int((durations >= minute * 60).sum())
        with_gold = int(both_counts.get(minute, 0))
        rows.append(
            {
                "minute": minute,
                "games_still_running": running,
                "games_with_both_team_gold": with_gold,
                "share_of_all_games_pct": round(100.0 * with_gold / n_games, 2) if n_games else 0.0,
                "share_of_running_games_pct": round(100.0 * with_gold / running, 2) if running else 0.0,
            }
        )
    return pd.DataFrame(rows)


def gold_staleness_at_horizons(
    ctx: OverviewContext,
    horizons: Sequence[int] = (10, 15, 20),
) -> pd.DataFrame:
    """Compute worse-team gold staleness summary at selected minute horizons.

    Matches ``src.build_tables._summary_staleness``: for each game with both
    teams having a non-null gold reading at ``minute == h``, take the larger
    (worse) of the two teams' ``gold_staleness_seconds``.
    """
    ordered_horizons = sorted({int(h) for h in horizons})
    cols = [
        "horizon_min",
        "games_in_scope",
        "games_ended_before_horizon",
        "games_with_reading",
        "coverage_pct",
        "median_seconds",
        "p90_seconds",
        "max_seconds",
    ]
    if ctx.games.empty:
        return pd.DataFrame(columns=cols)

    durations = pd.to_numeric(ctx.games["duration_seconds"], errors="coerce")
    sg = ctx.state_grid
    rows = []
    for h in ordered_horizons:
        ended_before = int((durations < h * 60).sum())
        sub = sg[(sg["minute"] == h) & sg["gold"].notna() & sg["gold_staleness_seconds"].notna()]
        if not sub.empty:
            per_game = sub.groupby(list(GAME_KEY_COLS)).agg(
                n_teams=("team_id", "nunique"),
                worse_staleness=("gold_staleness_seconds", "max"),
            )
            valid = per_game.loc[per_game["n_teams"] == 2, "worse_staleness"].astype(float)
        else:
            valid = pd.Series(dtype=float)

        n_read = int(len(valid))
        rows.append(
            {
                "horizon_min": h,
                "games_in_scope": ctx.n_games,
                "games_ended_before_horizon": ended_before,
                "games_with_reading": n_read,
                "coverage_pct": round(100.0 * n_read / ctx.n_games, 2) if ctx.n_games else 0.0,
                "median_seconds": round(float(valid.median()), 1) if n_read else np.nan,
                "p90_seconds": round(float(valid.quantile(0.90)), 1) if n_read else np.nan,
                "max_seconds": round(float(valid.max()), 1) if n_read else np.nan,
            }
        )
    return pd.DataFrame(rows)


def objectives_per_game_by_season(
    ctx: OverviewContext,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Compute objectives per game by type and season (2025 vs. 2026 rule regimes).

    Deduplicates generic ``subtype == 'Dragon'`` rows that mirror specific
    elemental/Elder drake events at the same game, team, and clock second, and
    returns the exact count of generic dragon rows excluded in ``diagnostics``.
    """
    cols = ["objective_type", "season", "games", "total_events", "events_per_game", "games_with_at_least_one_pct"]
    if ctx.games.empty or ctx.objectives.empty:
        return pd.DataFrame(columns=cols), {
            "generic_dragon_rows_excluded": 0,
            "raw_dragon_rows": 0,
            "specific_dragon_rows_kept": 0,
        }

    obj = ctx.objectives.copy()
    is_generic_dragon = (obj["type"] == "dragon") & (obj["subtype"] == "Dragon")
    raw_dragon_rows = int((obj["type"] == "dragon").sum())
    generic_dragon_rows = int(is_generic_dragon.sum())
    clean_obj = obj.loc[~is_generic_dragon].copy()

    game_season = ctx.games[[*GAME_KEY_COLS, "season"]].copy()
    game_season["season"] = game_season["season"].astype(str)
    games_per_season = game_season.groupby("season").size().to_dict()
    seasons_sorted = sorted(games_per_season)

    clean_obj = clean_obj.merge(game_season, on=list(GAME_KEY_COLS), how="inner")
    obj_types = sorted(clean_obj["type"].dropna().unique().tolist())

    rows = []
    for obj_type in obj_types:
        sub_type = clean_obj[clean_obj["type"] == obj_type]
        for season in seasons_sorted:
            n_g = int(games_per_season[season])
            s_sub = sub_type[sub_type["season"] == season]
            n_events = int(len(s_sub))
            games_any = int(s_sub[list(GAME_KEY_COLS)].drop_duplicates().shape[0]) if n_events else 0
            rows.append(
                {
                    "objective_type": obj_type,
                    "season": season,
                    "games": n_g,
                    "total_events": n_events,
                    "events_per_game": round(n_events / n_g, 2) if n_g else 0.0,
                    "games_with_at_least_one_pct": round(100.0 * games_any / n_g, 1) if n_g else 0.0,
                }
            )
    diagnostics = {
        "generic_dragon_rows_excluded": generic_dragon_rows,
        "raw_dragon_rows": raw_dragon_rows,
        "specific_dragon_rows_kept": raw_dragon_rows - generic_dragon_rows,
    }
    return pd.DataFrame(rows), diagnostics


def lane_swap_rate_by_league_season(ctx: OverviewContext) -> pd.DataFrame:
    """Share of team-games with a lane swap by league group and season (level: team-game)."""
    cols = ["league_group", "season", "games", "team_games", "lane_swap_team_games", "lane_swap_pct"]
    if ctx.games.empty:
        return pd.DataFrame(columns=cols)

    if not {"blue_lane_swap", "red_lane_swap"}.issubset(ctx.games.columns):
        raise ValueError("games table must contain 'blue_lane_swap' and 'red_lane_swap'")

    blue = ctx.games[["league_group", "season", "blue_lane_swap"]].rename(columns={"blue_lane_swap": "lane_swap"})
    red = ctx.games[["league_group", "season", "red_lane_swap"]].rename(columns={"red_lane_swap": "lane_swap"})
    tg = pd.concat([blue, red], ignore_index=True)
    tg["lane_swap"] = tg["lane_swap"].fillna(False).astype(bool)

    agg = (
        tg.groupby(["league_group", "season"], sort=True)
        .agg(
            team_games=("lane_swap", "size"),
            lane_swap_team_games=("lane_swap", "sum"),
        )
        .reset_index()
    )
    agg["games"] = (agg["team_games"] // 2).astype(int)
    agg["lane_swap_team_games"] = agg["lane_swap_team_games"].astype(int)
    agg["lane_swap_pct"] = (100.0 * agg["lane_swap_team_games"] / agg["team_games"]).round(2)

    total_tg = int(agg["team_games"].sum())
    total_swaps = int(agg["lane_swap_team_games"].sum())
    total_row = pd.DataFrame(
        [
            {
                "league_group": "ALL",
                "season": "all",
                "games": int(total_tg // 2),
                "team_games": total_tg,
                "lane_swap_team_games": total_swaps,
                "lane_swap_pct": round(100.0 * total_swaps / total_tg, 2) if total_tg else 0.0,
            }
        ]
    )
    return pd.concat([agg[cols], total_row], ignore_index=True)


# ---------------------------------------------------------------------------
# Section 7: Data quality flags prevalence and co-occurrence
# ---------------------------------------------------------------------------


ISSUE_FLAG_SPECS: tuple[tuple[str, str, bool], ...] = (
    # (display_name, column_in_quality_flags, True means flag==True is the issue; False means flag==False is the issue)
    ("clock_regression", "clock_regression", True),
    ("incomplete_draft", "draft_complete", False),
    ("draft_undo_unresolved", "draft_undo_unresolved", True),
    ("undo_unresolved", "undo_unresolved", True),
    ("player_kill_sum_mismatch", "player_kill_sum_matches_team", False),
    ("kill_events_mismatch", "kill_events_match_final_team_kills", False),
    ("gold_15_review_required", "gold_15_review_required", True),
    ("checkpoint_xp_disagreement", "checkpoint_xp_disagreement", True),
    ("checkpoint_vision_disagreement", "checkpoint_vision_disagreement", True),
)


def quality_flag_prevalence(ctx: OverviewContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute overall prevalence of every quality flag and by league_group x season."""
    qf = ctx.quality_flags
    if qf.empty or ctx.games.empty:
        return (
            pd.DataFrame(columns=["flag", "games_true", "games_false", "denominator_games", "true_pct"]),
            pd.DataFrame(),
        )

    flag_cols = [c for c in qf.columns if c not in GAME_KEY_COLS]
    n_games = int(len(qf))
    overall_rows = []
    for col in flag_cols:
        s = qf[col].fillna(False).astype(bool)
        n_true = int(s.sum())
        overall_rows.append(
            {
                "flag": col,
                "games_true": n_true,
                "games_false": n_games - n_true,
                "denominator_games": n_games,
                "true_pct": round(100.0 * n_true / n_games, 2) if n_games else 0.0,
            }
        )
    overall_df = pd.DataFrame(overall_rows)

    merged = qf.merge(
        ctx.games[[*GAME_KEY_COLS, "league_group", "season"]],
        on=list(GAME_KEY_COLS),
        how="inner",
    )
    key_issue_cols = [
        ("clock_regression", "clock_regression", True),
        ("incomplete_draft", "draft_complete", False),
        ("player_kill_sum_mismatch", "player_kill_sum_matches_team", False),
        ("kill_events_mismatch", "kill_events_match_final_team_kills", False),
        ("undo_unresolved", "undo_unresolved", True),
        ("gold_15_review_required", "gold_15_review_required", True),
    ]
    by_rows = []
    for (lg, season), grp in merged.groupby(["league_group", "season"], sort=True):
        n_grp = int(len(grp))
        row: dict[str, Any] = {"league_group": lg, "season": season, "games": n_grp}
        for label, col, issue_when_true in key_issue_cols:
            if col not in grp.columns:
                continue
            s = grp[col].fillna(False).astype(bool)
            issue_mask = s if issue_when_true else ~s
            row[f"{label}_pct"] = round(100.0 * int(issue_mask.sum()) / n_grp, 1) if n_grp else 0.0
        by_rows.append(row)
    by_lg_season_df = pd.DataFrame(by_rows)
    return overall_df, by_lg_season_df


def quality_flag_cooccurrence(ctx: OverviewContext) -> pd.DataFrame:
    """Compute pairwise co-occurrence counts across non-empty issue flags."""
    qf = ctx.quality_flags
    if qf.empty:
        return pd.DataFrame()

    indicators: dict[str, pd.Series] = {}
    for label, col, issue_when_true in ISSUE_FLAG_SPECS:
        if col not in qf.columns:
            continue
        s = qf[col].fillna(False).astype(bool)
        mask = s if issue_when_true else ~s
        if int(mask.sum()) > 0:
            indicators[label] = mask.astype(int)

    if not indicators:
        return pd.DataFrame()

    mat = pd.DataFrame(indicators)
    cooc = mat.T.dot(mat)
    cooc.index.name = "issue_flag"
    cooc.columns.name = "issue_flag"
    return cooc
