"""Vault and rolling-origin development fold assignment (PROTOCOL.md §2-4).

This module is the single source of truth for assigning State-universe games
to the per-league-group vault and to chronological development blocks
(train_only, tuning, confirmation).
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

GAME_KEY_COLS: tuple[str, str, str] = ("series_id", "session", "game_id")

LEAGUE_GROUP_MAP: dict[str, str] = {
    "LCK": "LCK",
    "LEC": "LEC",
    "LCS": "LCS",
    "LTA": "LTA",
    "LTA North": "LTA",
    "LTA South": "LTA",
    "LTA Cross-Conference": "LTA",
}

LEAGUE_GROUPS: tuple[str, ...] = ("LCK", "LEC", "LCS", "LTA")

DEFAULT_VAULT_FRACTION: float = 0.20
DEFAULT_TARGET_BLOCK_SIZE: int = 150
DEFAULT_TRAIN_ONLY_BLOCKS: int = 2
DEFAULT_GAMES_PATH: Path = Path("derived/games.parquet")
DEFAULT_ASSIGNMENT_PATH: Path = Path("derived/research/splits/assignment.parquet")

VALID_SPLITS: tuple[str, ...] = ("vault", "train_only", "tuning", "confirmation")
SCORED_SPLITS: tuple[str, ...] = ("tuning", "confirmation")


def map_league_group(league: str) -> str:
    """Map a raw league name to its protocol league group."""
    if not isinstance(league, str):
        raise ValueError(f"League name must be a string, got {league!r}")
    key = league.strip()
    if key not in LEAGUE_GROUP_MAP:
        raise ValueError(f"Unknown league {league!r}; expected one of {sorted(LEAGUE_GROUP_MAP)}")
    return LEAGUE_GROUP_MAP[key]


def _compute_series_start_dates(df: pd.DataFrame) -> pd.Series:
    """Return UTC calendar date (YYYY-MM-DD) of the earliest game in each series."""
    timestamps = pd.to_datetime(df["date"], utc=True)
    cal_dates = timestamps.dt.strftime("%Y-%m-%d")
    series_start = cal_dates.groupby(df["series_id"]).transform("min")
    return series_start


def _assign_vault_series(
    df: pd.DataFrame,
    vault_fraction: float,
) -> set:
    """Select vault series per league group per PROTOCOL.md §3.

    Per league group, iterate over distinct series_start_date values from
    latest to earliest, adding all series on each date until the vault holds
    at least `vault_fraction` of the group's games. Ties on the cut date all
    go into the vault.
    """
    vault_series: set = set()
    for _, grp in df.groupby("league_group", sort=True):
        total_games = len(grp)
        target_games = math.ceil(round(vault_fraction * total_games, 12))
        by_date = (
            grp.groupby("series_start_date", sort=True)
            .agg(
                n_games=("game_id", "count"),
                series_ids=("series_id", lambda s: set(s)),
            )
            .sort_index(ascending=False)
        )
        accumulated = 0
        for _, row in by_date.iterrows():
            vault_series.update(row["series_ids"])
            accumulated += int(row["n_games"])
            if accumulated >= target_games:
                break
    return vault_series


def _cut_development_blocks(
    dev_df: pd.DataFrame,
    target_block_size: int,
) -> dict[str, int]:
    """Partition non-vault series_start_date buckets into consecutive blocks.

    Cuts fall strictly between calendar dates so neither a series nor a date
    is ever split across blocks. Uses a greedy closest-to-target rule and
    merges a tiny trailing block (< target_block_size / 2) into the preceding
    block when more than one block exists.
    """
    if dev_df.empty:
        return {}

    date_counts = dev_df.groupby("series_start_date", sort=True).size()
    blocks: list[tuple[list[str], int]] = []
    cur_dates: list[str] = []
    cur_n = 0

    for dt, count_val in date_counts.items():
        count = int(count_val)
        if (
            cur_n > 0
            and cur_n + count > target_block_size
            and abs(cur_n - target_block_size) <= abs(cur_n + count - target_block_size)
        ):
            blocks.append((cur_dates, cur_n))
            cur_dates = [str(dt)]
            cur_n = count
        else:
            cur_dates.append(str(dt))
            cur_n += count

    if cur_dates:
        blocks.append((cur_dates, cur_n))

    if len(blocks) > 1 and blocks[-1][1] < target_block_size / 2:
        prev_dates, prev_n = blocks[-2]
        last_dates, last_n = blocks[-1]
        blocks[-2] = (prev_dates + last_dates, prev_n + last_n)
        blocks.pop()

    date_to_block: dict[str, int] = {}
    for block_num, (dates, _) in enumerate(blocks, start=1):
        for dt in dates:
            date_to_block[dt] = block_num
    return date_to_block


def assign_splits(
    games: pd.DataFrame,
    *,
    vault_fraction: float = DEFAULT_VAULT_FRACTION,
    target_block_size: int = DEFAULT_TARGET_BLOCK_SIZE,
    train_only_blocks: int = DEFAULT_TRAIN_ONLY_BLOCKS,
) -> pd.DataFrame:
    """Assign each State-universe game to the vault or a development block.

    Parameters
    ----------
    games:
        Game-level table containing at least `series_id`, `session`, `game_id`,
        `league`, and `date`. If `analysis_eligible` is present, only rows with
        `analysis_eligible == True` are assigned.
    vault_fraction:
        Minimum share of each league group's games held in the vault (default 0.20).
    target_block_size:
        Approximate number of games per development block (default 150).
    train_only_blocks:
        Number of initial development blocks reserved as training-only (default 2).

    Returns
    -------
    pd.DataFrame
        One row per State-universe game with columns:
        `series_id`, `session`, `game_id`, `league_group`, `series_start_date`,
        `split`, `block`.
    """
    if not (0 < vault_fraction < 1):
        raise ValueError(f"vault_fraction must be in (0, 1), got {vault_fraction}")
    if target_block_size < 1:
        raise ValueError(f"target_block_size must be >= 1, got {target_block_size}")
    if train_only_blocks < 0:
        raise ValueError(f"train_only_blocks must be >= 0, got {train_only_blocks}")

    required = set(GAME_KEY_COLS) | {"league", "date"}
    missing = required - set(games.columns)
    if missing:
        raise ValueError(f"games table missing required columns: {sorted(missing)}")

    df = games.copy()
    if "analysis_eligible" in df.columns:
        df = df[df["analysis_eligible"].astype(bool)].copy()

    if df.empty:
        raise ValueError("No eligible games to assign.")

    for col in (*GAME_KEY_COLS, "league", "date"):
        if df[col].isna().any():
            raise ValueError(f"Column {col!r} contains null values.")

    if df.duplicated(subset=list(GAME_KEY_COLS)).any():
        raise ValueError(f"Duplicate game keys found on {GAME_KEY_COLS}.")

    df["league_group"] = df["league"].map(map_league_group)

    series_group_counts = df.groupby("series_id")["league_group"].nunique()
    if (series_group_counts > 1).any():
        raise ValueError("A series_id belongs to multiple league groups.")

    df["series_start_date"] = _compute_series_start_dates(df)

    vault_series = _assign_vault_series(df, vault_fraction=vault_fraction)
    is_vault = df["series_id"].isin(vault_series)

    dev_df = df[~is_vault]
    date_to_block = _cut_development_blocks(dev_df, target_block_size=target_block_size)
    n_blocks = max(date_to_block.values(), default=0)

    scored_blocks = list(range(train_only_blocks + 1, n_blocks + 1))
    # Earlier half -> tuning; later half (including the odd one out) -> confirmation.
    n_tuning = len(scored_blocks) // 2
    tuning_blocks = set(scored_blocks[:n_tuning])
    confirmation_blocks = set(scored_blocks[n_tuning:])

    def _label_block(block_num: int | None) -> str:
        if block_num is None or pd.isna(block_num):
            return "vault"
        b = int(block_num)
        if b <= train_only_blocks:
            return "train_only"
        if b in tuning_blocks:
            return "tuning"
        if b in confirmation_blocks:
            return "confirmation"
        raise ValueError(f"Unexpected block number {b}")

    block_series = pd.Series(pd.NA, index=df.index, dtype="Int64")
    if not dev_df.empty:
        block_series.loc[~is_vault] = (
            df.loc[~is_vault, "series_start_date"].map(date_to_block).astype("Int64")
        )

    df["block"] = block_series
    df["split"] = [_label_block(b) for b in df["block"]]

    out_cols = [
        *GAME_KEY_COLS,
        "league_group",
        "series_start_date",
        "split",
        "block",
    ]
    result = (
        df[out_cols]
        .sort_values(
            by=["series_start_date", "series_id", "session", "game_id"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )
    return result


def get_vault_window_starts(assignment: pd.DataFrame) -> dict[str, str]:
    """Return each league group's vault window start date (YYYY-MM-DD)."""
    vault = assignment[assignment["split"] == "vault"]
    if vault.empty:
        return {}
    starts = vault.groupby("league_group", sort=True)["series_start_date"].min()
    return {str(lg): str(dt) for lg, dt in starts.items()}


def get_block_date_ranges(assignment: pd.DataFrame) -> pd.DataFrame:
    """Return one summary row per development block (dates, games, series)."""
    dev = assignment[assignment["split"] != "vault"]
    if dev.empty:
        return pd.DataFrame(
            columns=["block", "split", "start_date", "end_date", "n_games", "n_series"]
        )
    summary = (
        dev.groupby("block", sort=True)
        .agg(
            split=("split", "first"),
            start_date=("series_start_date", "min"),
            end_date=("series_start_date", "max"),
            n_games=("game_id", "count"),
            n_series=("series_id", "nunique"),
        )
        .reset_index()
    )
    return summary


def get_training_games_for_block(assignment: pd.DataFrame, block: int) -> pd.DataFrame:
    """Return non-vault games whose series started strictly before `block` starts."""
    block_rows = assignment[assignment["block"] == block]
    if block_rows.empty:
        raise ValueError(f"Block {block} not found in assignment.")
    block_split = str(block_rows["split"].iloc[0])
    if block_split not in SCORED_SPLITS:
        raise ValueError(
            f"Block {block} has split {block_split!r}; only scored blocks "
            f"{SCORED_SPLITS} have training sets."
        )
    block_start = str(block_rows["series_start_date"].min())
    mask = (assignment["split"] != "vault") & (assignment["series_start_date"] < block_start)
    return assignment.loc[mask].copy().reset_index(drop=True)


def get_training_games_for_vault_group(
    assignment: pd.DataFrame,
    league_group: str,
) -> pd.DataFrame:
    """Return non-vault games (any group) started strictly before `league_group`'s vault window."""
    window_starts = get_vault_window_starts(assignment)
    if league_group not in window_starts:
        raise ValueError(
            f"League group {league_group!r} has no vault games; "
            f"available groups: {sorted(window_starts)}"
        )
    window_start = window_starts[league_group]
    mask = (assignment["split"] != "vault") & (assignment["series_start_date"] < window_start)
    return assignment.loc[mask].copy().reset_index(drop=True)


def get_training_games(
    assignment: pd.DataFrame,
    *,
    block: int | None = None,
    vault_group: str | None = None,
) -> pd.DataFrame:
    """Return training games for either a scored development block or a vault group."""
    if (block is None) == (vault_group is None):
        raise ValueError("Provide exactly one of `block` or `vault_group`.")
    if block is not None:
        return get_training_games_for_block(assignment, block)
    assert vault_group is not None
    return get_training_games_for_vault_group(assignment, vault_group)


def build_and_save_splits(
    games_path: Path = DEFAULT_GAMES_PATH,
    output_path: Path = DEFAULT_ASSIGNMENT_PATH,
    *,
    vault_fraction: float = DEFAULT_VAULT_FRACTION,
    target_block_size: int = DEFAULT_TARGET_BLOCK_SIZE,
    train_only_blocks: int = DEFAULT_TRAIN_ONLY_BLOCKS,
) -> pd.DataFrame:
    """Load `games.parquet`, assign vault and folds, and save `assignment.parquet`."""
    games = pd.read_parquet(games_path)
    assignment = assign_splits(
        games,
        vault_fraction=vault_fraction,
        target_block_size=target_block_size,
        train_only_blocks=train_only_blocks,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    assignment.to_parquet(output_path, index=False)
    return assignment


def load_splits(path: Path = DEFAULT_ASSIGNMENT_PATH) -> pd.DataFrame:
    """Load the saved split assignment table."""
    return pd.read_parquet(path)
