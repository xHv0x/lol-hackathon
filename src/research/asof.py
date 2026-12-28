"""As-of pregame feature computation (PROTOCOL.md §5).

Every function in this module takes an explicit ``cutoff`` (a series start
date in YYYY-MM-DD UTC format) and uses ONLY games from series that started
strictly before that cutoff (``series_start_date < cutoff``).

Every new as-of feature added in later experiments must be registered in
``compute_all_asof_features`` so the future-shuffle leakage test covers it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.research.splits import GAME_KEY_COLS


def _normalize_cutoff(cutoff: str | pd.Timestamp) -> str:
    """Normalize a cutoff date to YYYY-MM-DD string."""
    if isinstance(cutoff, pd.Timestamp):
        return cutoff.strftime("%Y-%m-%d")
    if isinstance(cutoff, str):
        parsed = pd.Timestamp(cutoff)
        return parsed.strftime("%Y-%m-%d")
    raise ValueError(f"cutoff must be a YYYY-MM-DD string or Timestamp, got {cutoff!r}")


def filter_before_cutoff(
    df: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    *,
    date_col: str = "series_start_date",
) -> pd.DataFrame:
    """Return rows whose ``date_col`` is strictly before ``cutoff``."""
    if date_col not in df.columns:
        raise ValueError(f"Missing required date column {date_col!r}")
    if df[date_col].isna().any():
        raise ValueError(f"Date column {date_col!r} contains null values")

    cutoff_str = _normalize_cutoff(cutoff)
    dates = df[date_col].astype(str).str.slice(0, 10)
    return df.loc[dates < cutoff_str].copy()


def champion_history_asof(
    picks: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    *,
    date_col: str = "series_start_date",
    champion_col: str = "champion_name",
    won_col: str = "won",
) -> pd.DataFrame:
    """Champion pick count, distinct-game count, and win rate strictly before ``cutoff``.

    Parameters
    ----------
    picks:
        Pick-level table (one row per pick) containing ``date_col``,
        ``champion_col``, ``won_col``, and (recommended) game key columns
        ``(series_id, session, game_id)`` or ``game``.
    cutoff:
        Exclusive upper bound on ``date_col`` (YYYY-MM-DD UTC).

    Returns
    -------
    pd.DataFrame
        One row per champion observed before ``cutoff``, sorted by champion
        name, with columns: ``champion_name``, ``n_picks``, ``n_games``,
        ``n_wins``, ``win_rate``.
    """
    required = {date_col, champion_col, won_col}
    missing = required - set(picks.columns)
    if missing:
        raise ValueError(f"picks table missing required columns: {sorted(missing)}")

    hist = filter_before_cutoff(picks, cutoff, date_col=date_col)
    empty_cols = ["champion_name", "n_picks", "n_games", "n_wins", "win_rate"]
    if hist.empty:
        return pd.DataFrame(
            {
                "champion_name": pd.Series(dtype="object"),
                "n_picks": pd.Series(dtype="int64"),
                "n_games": pd.Series(dtype="int64"),
                "n_wins": pd.Series(dtype="float64"),
                "win_rate": pd.Series(dtype="float64"),
            }
        )[empty_cols]

    if all(col in hist.columns for col in GAME_KEY_COLS):
        hist["_game_key"] = hist[list(GAME_KEY_COLS)].astype(str).agg("|".join, axis=1)
    elif "game" in hist.columns:
        hist["_game_key"] = hist["game"].astype(str)
    else:
        hist["_game_key"] = np.arange(len(hist), dtype=int).astype(str)

    hist["_won_float"] = hist[won_col].astype(float)

    agg = (
        hist.groupby(champion_col, sort=True)
        .agg(
            n_picks=(won_col, "count"),
            n_games=("_game_key", "nunique"),
            n_wins=("_won_float", "sum"),
        )
        .reset_index()
        .rename(columns={champion_col: "champion_name"})
    )
    agg["n_picks"] = agg["n_picks"].astype("int64")
    agg["n_games"] = agg["n_games"].astype("int64")
    agg["win_rate"] = agg["n_wins"] / agg["n_picks"]
    return agg[empty_cols].reset_index(drop=True)


def compute_all_asof_features(
    picks: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    *,
    date_col: str = "series_start_date",
    champion_col: str = "champion_name",
    won_col: str = "won",
    games: pd.DataFrame | None = None,
    participants: pd.DataFrame | None = None,
    team_elo_k: float = 32.0,
    team_elo_r: float = 0.25,
    lineup_elo_k: float = 32.0,
    lineup_elo_r: float = 0.25,
) -> dict[str, pd.DataFrame]:
    """Compute all registered as-of features at ``cutoff``.

    Every new pregame feature added to ``src/research/asof.py`` (or
    ``src/research/ratings.py``) is included here so the future-shuffle
    leakage test automatically verifies it.
    """
    features: dict[str, pd.DataFrame] = {
        "champion_history": champion_history_asof(
            picks,
            cutoff,
            date_col=date_col,
            champion_col=champion_col,
            won_col=won_col,
        ),
    }
    if games is not None:
        from src.research.ratings import lineup_elo_asof, team_elo_asof

        features["team_elo"] = team_elo_asof(
            games,
            cutoff,
            k=team_elo_k,
            r=team_elo_r,
            date_col=date_col,
        )
        if participants is not None:
            features["lineup_elo"] = lineup_elo_asof(
                games,
                participants,
                cutoff,
                k=lineup_elo_k,
                r=lineup_elo_r,
                date_col=date_col,
            )
    return features


def future_shuffle_df(
    df: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    *,
    date_col: str = "series_start_date",
    columns: Sequence[str] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Permute non-date columns on all rows with ``date_col >= cutoff``.

    Used by the PROTOCOL.md §5 future-shuffle test: mutating every row on or
    after ``cutoff`` (outcomes, drafts, states) must not change any as-of
    feature computed at ``cutoff``.
    """
    if date_col not in df.columns:
        raise ValueError(f"Missing required date column {date_col!r}")

    cutoff_str = _normalize_cutoff(cutoff)
    out = df.copy()
    dates = out[date_col].astype(str).str.slice(0, 10)
    future_mask = dates >= cutoff_str
    n_future = int(future_mask.sum())
    if n_future == 0:
        return out

    cols_to_shuffle = (
        list(columns)
        if columns is not None
        else [c for c in out.columns if c != date_col]
    )
    rng = np.random.default_rng(seed)
    future_idx = out.index[future_mask]
    for col in cols_to_shuffle:
        if col not in out.columns:
            raise ValueError(f"Column {col!r} not in DataFrame")
        vals = out.loc[future_idx, col].to_numpy(copy=True)
        if n_future > 1:
            perm = rng.permutation(n_future)
            # Guarantee a non-trivial change if values vary and perm happens to be identity
            if np.array_equal(perm, np.arange(n_future)):
                perm = np.roll(perm, 1)
            out.loc[future_idx, col] = vals[perm]
        elif pd.api.types.is_numeric_dtype(out[col]):
            out.loc[future_idx, col] = 1.0 - vals
    return out
