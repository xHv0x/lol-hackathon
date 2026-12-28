"""As-of pregame Elo ratings (Team & Lineup) and A5 context models.

Strict as-of discipline (PROTOCOL.md §5):
- Ratings update once per calendar date after all series starting on that date
  have been assigned their pre-series ratings.
- Game 2+ of a series always receives the exact same pre-series ratings as
  Game 1 (never sees earlier games of the same series).
- Vault outcomes are never read or used to update ratings. For vault target
  games, ratings are computed strictly from non-vault history before each
  league group's vault window start (PROTOCOL.md §3).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize

from src.research.asof import _normalize_cutoff, filter_before_cutoff
from src.research.splits import (
    GAME_KEY_COLS,
    get_vault_window_starts,
    map_league_group,
)

BASE_RATING: float = 1500.0
ELO_SCALE: float = 400.0
PROB_CLIP_EPS: float = 1e-12

DEFAULT_K_GRID: tuple[float, ...] = (8.0, 16.0, 24.0, 32.0, 48.0, 64.0)
DEFAULT_R_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75)
DEFAULT_M2_SHRINKAGE_GRID: tuple[float, ...] = (
    10.0,
    25.0,
    50.0,
    100.0,
    200.0,
    500.0,
    1000.0,
    math.inf,
)


def elo_expected_score(
    rating_a: float,
    rating_b: float,
    *,
    scale: float = ELO_SCALE,
) -> float:
    """Standard logistic Elo expected win probability for side A."""
    diff = (float(rating_a) - float(rating_b)) / float(scale)
    diff_clipped = float(np.clip(diff, -50.0, 50.0))
    return float(1.0 / (1.0 + 10.0 ** (-diff_clipped)))


def _sigmoid(eta: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -500.0, 500.0)))


def _logit(p: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(p, dtype=float)
    clipped = np.clip(arr, PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)
    return np.log(clipped / (1.0 - clipped))


def _prepare_games_frame(
    games: pd.DataFrame,
    *,
    require_outcome: bool,
    date_col: str = "series_start_date",
    split_col: str = "tournament_split",
) -> pd.DataFrame:
    """Validate and standardize a games DataFrame for Elo computation."""
    required = {*GAME_KEY_COLS, date_col, "blue_team_id", "red_team_id"}
    missing = required - set(games.columns)
    if missing:
        raise ValueError(f"games table missing required columns: {sorted(missing)}")

    df = games.copy()
    if "league_group" not in df.columns:
        if "league" not in df.columns:
            raise ValueError("games table must contain 'league_group' or 'league'")
        df["league_group"] = df["league"].map(map_league_group)

    if split_col not in df.columns:
        if "split" in df.columns and not df["split"].isin(
            ("vault", "train_only", "tuning", "confirmation")
        ).all():
            df[split_col] = df["split"]
        else:
            df[split_col] = "default_split"

    df[date_col] = df[date_col].astype(str).str.slice(0, 10)
    df[split_col] = df[split_col].astype(str)
    df["league_group"] = df["league_group"].astype(str)
    df["blue_team_id"] = df["blue_team_id"].astype(str)
    df["red_team_id"] = df["red_team_id"].astype(str)
    for col in GAME_KEY_COLS:
        df[col] = df[col].astype(str)

    if require_outcome:
        if "blue_won" not in df.columns:
            if "winner_team_id" not in df.columns:
                raise ValueError(
                    "history games must contain 'blue_won' or 'winner_team_id'"
                )
            df["blue_won"] = (
                df["winner_team_id"].astype(str) == df["blue_team_id"]
            ).astype(float)
        else:
            df["blue_won"] = df["blue_won"].astype(float)
        if df["blue_won"].isna().any():
            raise ValueError("history games contain null outcomes in 'blue_won'")

    return df


def _exclude_vault_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop any vault rows if an evaluation split column is present."""
    for col in ("eval_split", "split"):
        if col in df.columns and df[col].isin(("vault",)).any():
            return df.loc[df[col] != "vault"].copy()
    return df


def extract_active_lineups(
    participants: pd.DataFrame,
    *,
    require_five: bool = False,
) -> dict[tuple[str, str, str, str], tuple[str, ...]]:
    """Map ``(series_id, session, game_id, team_id)`` to active starting player IDs.

    Uses ``realized_role.notna()`` when available and populated to exclude
    unused 6th-player roster rows (without using any role label). Falls back
    to ``participation_status == "active"`` when ``realized_role`` is absent
    or entirely null.
    """
    required = {*GAME_KEY_COLS, "team_id", "player_id"}
    missing = required - set(participants.columns)
    if missing:
        raise ValueError(
            f"participants table missing required columns: {sorted(missing)}"
        )

    df = participants.copy()
    if "realized_role" in df.columns and df["realized_role"].notna().any():
        df = df.loc[df["realized_role"].notna()].copy()
    elif "participation_status" in df.columns:
        df = df.loc[df["participation_status"].astype(str) == "active"].copy()

    for col in (*GAME_KEY_COLS, "team_id", "player_id"):
        df[col] = df[col].astype(str)

    lineups: dict[tuple[str, str, str, str], tuple[str, ...]] = {}
    group_cols = [*GAME_KEY_COLS, "team_id"]
    for key, grp in df.groupby(group_cols, sort=False):
        players = tuple(sorted(grp["player_id"].unique().tolist()))
        if require_five and len(players) != 5:
            raise ValueError(
                f"Expected 5 active players for {key}, found {len(players)}"
            )
        lineups[(str(key[0]), str(key[1]), str(key[2]), str(key[3]))] = players
    return lineups


class _TeamEloState:
    """Mutable chronological state for Team Elo (M3)."""

    def __init__(self, *, k: float, r: float, base_rating: float = BASE_RATING) -> None:
        if k < 0.0:
            raise ValueError(f"k must be >= 0, got {k}")
        if not (0.0 <= r <= 1.0):
            raise ValueError(f"r must be in [0, 1], got {r}")
        self.k = float(k)
        self.r = float(r)
        self.base_rating = float(base_rating)
        self.ratings: dict[str, float] = {}
        self.last_split: dict[str, tuple[str, str]] = {}

    def league_mean(self, league_group: str) -> float:
        vals = [
            self.ratings[t]
            for t, (lg, _) in self.last_split.items()
            if lg == league_group
        ]
        return float(np.mean(vals)) if vals else self.base_rating

    def query_team(
        self,
        team_id: str,
        league_group: str,
        tournament_split: str,
        *,
        league_mean_val: float,
    ) -> float:
        """Return pre-series rating without mutating state."""
        if team_id not in self.ratings:
            return league_mean_val
        cur = self.ratings[team_id]
        if self.last_split[team_id] != (league_group, tournament_split):
            return (1.0 - self.r) * cur + self.r * league_mean_val
        return cur

    def step_date(
        self,
        date_games: pd.DataFrame,
        *,
        split_col: str = "tournament_split",
    ) -> dict[tuple[str, str, str], tuple[float, float]]:
        """Score all games on one calendar date pre-series, then apply series updates."""
        leagues = date_games["league_group"].unique().tolist()
        mu_snapshot = {lg: self.league_mean(lg) for lg in leagues}

        # 1. Determine pre-series rating for every team playing on this date
        #    using strictly the start-of-date snapshot (so two series on the
        #    same date never leak into each other).
        pre_team_rating: dict[str, float] = {}
        team_split_today: dict[str, tuple[str, str]] = {}
        for _, row in date_games.iterrows():
            lg = row["league_group"]
            ts = row[split_col]
            mu = mu_snapshot[lg]
            for tid in (row["blue_team_id"], row["red_team_id"]):
                if tid not in pre_team_rating:
                    pre_team_rating[tid] = self.query_team(
                        tid, lg, ts, league_mean_val=mu
                    )
                    team_split_today[tid] = (lg, ts)

        # 2. Record per-game pre-series ratings and accumulate series updates.
        game_ratings: dict[tuple[str, str, str], tuple[float, float]] = {}
        deltas: dict[str, float] = {tid: 0.0 for tid in pre_team_rating}

        for _, series_df in date_games.groupby("series_id", sort=True):
            # Track teams A and B symmetrically regardless of side swaps in the series.
            first_row = series_df.iloc[0]
            team_a = first_row["blue_team_id"]
            team_b = first_row["red_team_id"]
            r_a = pre_team_rating[team_a]
            r_b = pre_team_rating[team_b]
            e_a = elo_expected_score(r_a, r_b)

            wins_a = 0.0
            n_games = 0
            for _, row in series_df.iterrows():
                bt = row["blue_team_id"]
                rt = row["red_team_id"]
                gkey = (row["series_id"], row["session"], row["game_id"])
                game_ratings[gkey] = (pre_team_rating[bt], pre_team_rating[rt])
                blue_won = float(row["blue_won"])
                if bt == team_a:
                    wins_a += blue_won
                else:
                    wins_a += 1.0 - blue_won
                n_games += 1

            # K scaled by number of games in the series: (K * G) * (S_A - E_A)
            delta_a = self.k * (wins_a - n_games * e_a)
            deltas[team_a] += delta_a
            deltas[team_b] -= delta_a

        # 3. Commit regressed/initialized ratings + date updates.
        for tid, pre_r in pre_team_rating.items():
            self.ratings[tid] = pre_r + deltas[tid]
            self.last_split[tid] = team_split_today[tid]

        return game_ratings

    def snapshot_df(self) -> pd.DataFrame:
        cols = ["team_id", "league_group", "last_tournament_split", "rating"]
        if not self.ratings:
            return pd.DataFrame(
                {
                    "team_id": pd.Series(dtype="object"),
                    "league_group": pd.Series(dtype="object"),
                    "last_tournament_split": pd.Series(dtype="object"),
                    "rating": pd.Series(dtype="float64"),
                }
            )[cols]
        rows = [
            {
                "team_id": tid,
                "league_group": self.last_split[tid][0],
                "last_tournament_split": self.last_split[tid][1],
                "rating": self.ratings[tid],
            }
            for tid in sorted(self.ratings)
        ]
        return pd.DataFrame(rows)[cols]


class _LineupEloState:
    """Mutable chronological state for Lineup Elo (M4)."""

    def __init__(self, *, k: float, r: float, base_rating: float = BASE_RATING) -> None:
        if k < 0.0:
            raise ValueError(f"k must be >= 0, got {k}")
        if not (0.0 <= r <= 1.0):
            raise ValueError(f"r must be in [0, 1], got {r}")
        self.k = float(k)
        self.r = float(r)
        self.base_rating = float(base_rating)
        self.player_ratings: dict[str, float] = {}
        self.player_last_split: dict[str, tuple[str, str]] = {}
        self.team_last_mean: dict[str, float] = {}
        self.team_last_split: dict[str, tuple[str, str]] = {}

    def league_mean(self, league_group: str) -> float:
        vals = [
            self.player_ratings[p]
            for p, (lg, _) in self.player_last_split.items()
            if lg == league_group
        ]
        return float(np.mean(vals)) if vals else self.base_rating

    def query_lineup(
        self,
        team_id: str,
        players: Sequence[str],
        league_group: str,
        tournament_split: str,
        *,
        league_mean_val: float,
    ) -> tuple[float, dict[str, float]]:
        """Return (lineup_mean, {player_id: pre_series_rating}) without mutating state."""
        if not players:
            raise ValueError(f"Empty lineup for team {team_id!r}")

        known_vals: dict[str, float] = {}
        unknown_players: list[str] = []
        for pid in players:
            if pid in self.player_ratings:
                cur = self.player_ratings[pid]
                if self.player_last_split[pid] != (league_group, tournament_split):
                    known_vals[pid] = (1.0 - self.r) * cur + self.r * league_mean_val
                else:
                    known_vals[pid] = cur
            else:
                unknown_players.append(pid)

        if unknown_players:
            if known_vals:
                new_player_init = float(np.mean(list(known_vals.values())))
            elif team_id in self.team_last_mean:
                prev_mean = self.team_last_mean[team_id]
                if self.team_last_split[team_id] != (league_group, tournament_split):
                    new_player_init = (
                        (1.0 - self.r) * prev_mean + self.r * league_mean_val
                    )
                else:
                    new_player_init = prev_mean
            else:
                new_player_init = league_mean_val
            for pid in unknown_players:
                known_vals[pid] = new_player_init

        lineup_mean = float(np.mean([known_vals[pid] for pid in players]))
        return lineup_mean, known_vals

    def step_date(
        self,
        date_games: pd.DataFrame,
        lineups: Mapping[tuple[str, str, str, str], tuple[str, ...]],
        *,
        split_col: str = "tournament_split",
    ) -> dict[tuple[str, str, str], tuple[float, float]]:
        """Score all games on one calendar date pre-series, then apply series updates."""
        leagues = date_games["league_group"].unique().tolist()
        mu_snapshot = {lg: self.league_mean(lg) for lg in leagues}

        game_ratings: dict[tuple[str, str, str], tuple[float, float]] = {}
        pre_player_rating: dict[str, float] = {}
        player_split_today: dict[str, tuple[str, str]] = {}
        player_deltas: dict[str, float] = {}
        teams_last_players: dict[str, tuple[str, str, tuple[str, ...]]] = {}

        for _, row in date_games.iterrows():
            lg = row["league_group"]
            ts = row[split_col]
            mu = mu_snapshot[lg]
            bt = row["blue_team_id"]
            rt = row["red_team_id"]
            gkey = (row["series_id"], row["session"], row["game_id"])
            bkey = (*gkey, bt)
            rkey = (*gkey, rt)
            if bkey not in lineups:
                raise KeyError(f"Missing active lineup for blue team-game {bkey}")
            if rkey not in lineups:
                raise KeyError(f"Missing active lineup for red team-game {rkey}")
            b_players = lineups[bkey]
            r_players = lineups[rkey]

            r_blue, b_map = self.query_lineup(
                bt, b_players, lg, ts, league_mean_val=mu
            )
            r_red, r_map = self.query_lineup(
                rt, r_players, lg, ts, league_mean_val=mu
            )
            game_ratings[gkey] = (r_blue, r_red)

            for pid, val in b_map.items():
                if pid not in pre_player_rating:
                    pre_player_rating[pid] = val
                    player_split_today[pid] = (lg, ts)
                    player_deltas[pid] = 0.0
            for pid, val in r_map.items():
                if pid not in pre_player_rating:
                    pre_player_rating[pid] = val
                    player_split_today[pid] = (lg, ts)
                    player_deltas[pid] = 0.0

            e_blue = elo_expected_score(r_blue, r_red)
            delta_blue = self.k * (float(row["blue_won"]) - e_blue)
            for pid in b_players:
                player_deltas[pid] += delta_blue
            for pid in r_players:
                player_deltas[pid] -= delta_blue

            teams_last_players[bt] = (lg, ts, b_players)
            teams_last_players[rt] = (lg, ts, r_players)

        for pid, pre_r in pre_player_rating.items():
            self.player_ratings[pid] = pre_r + player_deltas[pid]
            self.player_last_split[pid] = player_split_today[pid]

        for tid, (lg, ts, plist) in teams_last_players.items():
            self.team_last_mean[tid] = float(
                np.mean([self.player_ratings[p] for p in plist])
            )
            self.team_last_split[tid] = (lg, ts)

        return game_ratings

    def snapshot_df(self) -> pd.DataFrame:
        cols = ["player_id", "league_group", "last_tournament_split", "rating"]
        if not self.player_ratings:
            return pd.DataFrame(
                {
                    "player_id": pd.Series(dtype="object"),
                    "league_group": pd.Series(dtype="object"),
                    "last_tournament_split": pd.Series(dtype="object"),
                    "rating": pd.Series(dtype="float64"),
                }
            )[cols]
        rows = [
            {
                "player_id": pid,
                "league_group": self.player_last_split[pid][0],
                "last_tournament_split": self.player_last_split[pid][1],
                "rating": self.player_ratings[pid],
            }
            for pid in sorted(self.player_ratings)
        ]
        return pd.DataFrame(rows)[cols]


def team_elo_asof(
    games: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    *,
    k: float = 32.0,
    r: float = 0.25,
    date_col: str = "series_start_date",
    split_col: str = "tournament_split",
) -> pd.DataFrame:
    """Compute Team Elo ratings strictly from non-vault series with ``date_col < cutoff``."""
    hist = filter_before_cutoff(_exclude_vault_rows(games), cutoff, date_col=date_col)
    state = _TeamEloState(k=k, r=r)
    if hist.empty:
        return state.snapshot_df()
    df = _prepare_games_frame(
        hist, require_outcome=True, date_col=date_col, split_col=split_col
    )
    df = df.sort_values(
        by=[date_col, "series_id", "session", "game_id"], kind="mergesort"
    )
    for _, date_df in df.groupby(date_col, sort=True):
        state.step_date(date_df, split_col=split_col)
    return state.snapshot_df()


def lineup_elo_asof(
    games: pd.DataFrame,
    participants: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    *,
    k: float = 32.0,
    r: float = 0.25,
    date_col: str = "series_start_date",
    split_col: str = "tournament_split",
) -> pd.DataFrame:
    """Compute Lineup (player) Elo ratings strictly from non-vault series with ``date_col < cutoff``."""
    hist = filter_before_cutoff(_exclude_vault_rows(games), cutoff, date_col=date_col)
    state = _LineupEloState(k=k, r=r)
    if hist.empty:
        return state.snapshot_df()
    df = _prepare_games_frame(
        hist, require_outcome=True, date_col=date_col, split_col=split_col
    )
    df = df.sort_values(
        by=[date_col, "series_id", "session", "game_id"], kind="mergesort"
    )
    lineups = extract_active_lineups(participants)
    for _, date_df in df.groupby(date_col, sort=True):
        state.step_date(date_df, lineups, split_col=split_col)
    return state.snapshot_df()


def compute_per_game_team_elo(
    history_games: pd.DataFrame,
    target_games: pd.DataFrame | None = None,
    *,
    k: float,
    r: float,
    date_col: str = "series_start_date",
    split_col: str = "tournament_split",
    target_cutoffs: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Compute per-game pre-series Team Elo ratings (blue, red, diff).

    Parameters
    ----------
    history_games:
        Non-vault games with outcomes used to update ratings chronologically.
        Any row marked ``vault`` in ``eval_split`` or ``split`` is excluded.
    target_games:
        Optional games to score (may omit outcome columns, e.g., vault games).
        If omitted, returns ratings for all ``history_games``.
    target_cutoffs:
        Optional mapping ``{league_group: cutoff_date}`` capping the history
        used for target games (e.g., per-league vault window start dates per
        PROTOCOL.md §3). For each target game, history is restricted strictly
        before ``min(game_date, target_cutoffs[league_group])``.
    """
    hist = _prepare_games_frame(
        _exclude_vault_rows(history_games),
        require_outcome=True,
        date_col=date_col,
        split_col=split_col,
    ).sort_values(by=[date_col, "series_id", "session", "game_id"], kind="mergesort")

    if target_games is None:
        targets = hist[
            [*GAME_KEY_COLS, date_col, "league_group", split_col, "blue_team_id", "red_team_id"]
        ].copy()
    else:
        targets = _prepare_games_frame(
            target_games,
            require_outcome=False,
            date_col=date_col,
            split_col=split_col,
        )

    eff_cutoffs: list[str] = []
    for _, row in targets.iterrows():
        dt = row[date_col]
        if target_cutoffs is not None and row["league_group"] in target_cutoffs:
            cap = _normalize_cutoff(target_cutoffs[row["league_group"]])
            eff_cutoffs.append(min(dt, cap))
        else:
            eff_cutoffs.append(dt)
    targets = targets.copy()
    targets["_eff_cutoff"] = eff_cutoffs

    hist_dates = sorted(hist[date_col].unique().tolist())
    hist_by_date = {dt: grp for dt, grp in hist.groupby(date_col, sort=True)}
    target_cutoffs_sorted = sorted(targets["_eff_cutoff"].unique().tolist())
    targets_by_cutoff = {
        c: grp for c, grp in targets.groupby("_eff_cutoff", sort=True)
    }

    state = _TeamEloState(k=k, r=r)
    h_idx = 0
    results: dict[tuple[str, str, str], tuple[float, float]] = {}

    for cutoff in target_cutoffs_sorted:
        while h_idx < len(hist_dates) and hist_dates[h_idx] < cutoff:
            state.step_date(hist_by_date[hist_dates[h_idx]], split_col=split_col)
            h_idx += 1

        t_grp = targets_by_cutoff[cutoff]
        mu_snapshot = {
            lg: state.league_mean(lg) for lg in t_grp["league_group"].unique()
        }
        for _, row in t_grp.iterrows():
            lg = row["league_group"]
            ts = row[split_col]
            mu = mu_snapshot[lg]
            rb = state.query_team(row["blue_team_id"], lg, ts, league_mean_val=mu)
            rr = state.query_team(row["red_team_id"], lg, ts, league_mean_val=mu)
            gkey = (row["series_id"], row["session"], row["game_id"])
            results[gkey] = (rb, rr)

    out_rows = []
    for _, row in targets.iterrows():
        gkey = (row["series_id"], row["session"], row["game_id"])
        rb, rr = results[gkey]
        out_rows.append(
            {
                "series_id": gkey[0],
                "session": gkey[1],
                "game_id": gkey[2],
                "team_elo_blue": rb,
                "team_elo_red": rr,
                "team_elo_diff": rb - rr,
            }
        )
    return pd.DataFrame(out_rows)


def compute_per_game_lineup_elo(
    history_games: pd.DataFrame,
    participants: pd.DataFrame,
    target_games: pd.DataFrame | None = None,
    *,
    k: float,
    r: float,
    date_col: str = "series_start_date",
    split_col: str = "tournament_split",
    target_cutoffs: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Compute per-game pre-series Lineup Elo ratings (blue, red, diff)."""
    hist = _prepare_games_frame(
        _exclude_vault_rows(history_games),
        require_outcome=True,
        date_col=date_col,
        split_col=split_col,
    ).sort_values(by=[date_col, "series_id", "session", "game_id"], kind="mergesort")

    if target_games is None:
        targets = hist[
            [*GAME_KEY_COLS, date_col, "league_group", split_col, "blue_team_id", "red_team_id"]
        ].copy()
    else:
        targets = _prepare_games_frame(
            target_games,
            require_outcome=False,
            date_col=date_col,
            split_col=split_col,
        )

    lineups = extract_active_lineups(participants)

    eff_cutoffs: list[str] = []
    for _, row in targets.iterrows():
        dt = row[date_col]
        if target_cutoffs is not None and row["league_group"] in target_cutoffs:
            cap = _normalize_cutoff(target_cutoffs[row["league_group"]])
            eff_cutoffs.append(min(dt, cap))
        else:
            eff_cutoffs.append(dt)
    targets = targets.copy()
    targets["_eff_cutoff"] = eff_cutoffs

    hist_dates = sorted(hist[date_col].unique().tolist())
    hist_by_date = {dt: grp for dt, grp in hist.groupby(date_col, sort=True)}
    target_cutoffs_sorted = sorted(targets["_eff_cutoff"].unique().tolist())
    targets_by_cutoff = {
        c: grp for c, grp in targets.groupby("_eff_cutoff", sort=True)
    }

    state = _LineupEloState(k=k, r=r)
    h_idx = 0
    results: dict[tuple[str, str, str], tuple[float, float]] = {}

    for cutoff in target_cutoffs_sorted:
        while h_idx < len(hist_dates) and hist_dates[h_idx] < cutoff:
            state.step_date(
                hist_by_date[hist_dates[h_idx]], lineups, split_col=split_col
            )
            h_idx += 1

        t_grp = targets_by_cutoff[cutoff]
        mu_snapshot = {
            lg: state.league_mean(lg) for lg in t_grp["league_group"].unique()
        }
        for _, row in t_grp.iterrows():
            lg = row["league_group"]
            ts = row[split_col]
            mu = mu_snapshot[lg]
            gkey = (row["series_id"], row["session"], row["game_id"])
            bkey = (*gkey, row["blue_team_id"])
            rkey = (*gkey, row["red_team_id"])
            if bkey not in lineups:
                raise KeyError(f"Missing active lineup for blue team-game {bkey}")
            if rkey not in lineups:
                raise KeyError(f"Missing active lineup for red team-game {rkey}")
            rb, _ = state.query_lineup(
                row["blue_team_id"], lineups[bkey], lg, ts, league_mean_val=mu
            )
            rr, _ = state.query_lineup(
                row["red_team_id"], lineups[rkey], lg, ts, league_mean_val=mu
            )
            results[gkey] = (rb, rr)

    out_rows = []
    for _, row in targets.iterrows():
        gkey = (row["series_id"], row["session"], row["game_id"])
        rb, rr = results[gkey]
        out_rows.append(
            {
                "series_id": gkey[0],
                "session": gkey[1],
                "game_id": gkey[2],
                "lineup_elo_blue": rb,
                "lineup_elo_red": rr,
                "lineup_elo_diff": rb - rr,
            }
        )
    return pd.DataFrame(out_rows)


def build_ratings_asof_table(
    games: pd.DataFrame,
    participants: pd.DataFrame,
    assignment: pd.DataFrame,
    *,
    team_k: float,
    team_r: float,
    lineup_k: float,
    lineup_r: float,
    quality_flags: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the full per-game as-of ratings table for dev and vault games.

    Vault outcomes are explicitly stripped before computing vault features and
    are never read. Vault games only see non-vault history strictly before
    their league group's vault window start (PROTOCOL.md §3).
    """
    assign = assignment.rename(columns={"split": "eval_split"}).copy()
    g = games.copy()
    if "tournament_split" in g.columns and "split" in g.columns:
        g = g.drop(columns=["split"])
    elif "split" in g.columns:
        g = g.rename(columns={"split": "tournament_split"})
    overlap_cols = [
        c
        for c in ("league_group", "series_start_date", "eval_split", "block")
        if c in g.columns and c in assign.columns
    ]
    if overlap_cols:
        g = g.drop(columns=overlap_cols)
    merged = assign.merge(g, on=list(GAME_KEY_COLS), how="inner")
    if quality_flags is not None and "draft_eligible" in quality_flags.columns:
        merged = merged.merge(
            quality_flags[[*GAME_KEY_COLS, "draft_eligible"]],
            on=list(GAME_KEY_COLS),
            how="left",
        )

    non_vault = merged.loc[merged["eval_split"] != "vault"].copy()
    vault_meta_cols = [
        *GAME_KEY_COLS,
        "league_group",
        "series_start_date",
        "eval_split",
        "block",
        "tournament_split",
        "blue_team_id",
        "red_team_id",
    ]
    vault_no_outcomes = merged.loc[
        merged["eval_split"] == "vault", vault_meta_cols
    ].copy()

    vault_starts = get_vault_window_starts(assignment)

    dev_team = compute_per_game_team_elo(
        non_vault, non_vault[vault_meta_cols], k=team_k, r=team_r
    )
    dev_lineup = compute_per_game_lineup_elo(
        non_vault, participants, non_vault[vault_meta_cols], k=lineup_k, r=lineup_r
    )

    if not vault_no_outcomes.empty:
        vault_team = compute_per_game_team_elo(
            non_vault,
            vault_no_outcomes,
            k=team_k,
            r=team_r,
            target_cutoffs=vault_starts,
        )
        vault_lineup = compute_per_game_lineup_elo(
            non_vault,
            participants,
            vault_no_outcomes,
            k=lineup_k,
            r=lineup_r,
            target_cutoffs=vault_starts,
        )
        all_team = pd.concat([dev_team, vault_team], ignore_index=True)
        all_lineup = pd.concat([dev_lineup, vault_lineup], ignore_index=True)
    else:
        all_team = dev_team
        all_lineup = dev_lineup

    keep_cols = [
        *GAME_KEY_COLS,
        "league_group",
        "series_start_date",
        "eval_split",
        "block",
        "tournament_split",
        "season",
        "game_number",
        "blue_team_id",
        "red_team_id",
    ]
    if "draft_eligible" in merged.columns:
        keep_cols.append("draft_eligible")
    keep_cols = [c for c in keep_cols if c in merged.columns]

    out = (
        merged[keep_cols]
        .merge(all_team, on=list(GAME_KEY_COLS), how="inner")
        .merge(all_lineup, on=list(GAME_KEY_COLS), how="inner")
        .sort_values(
            by=["series_start_date", "series_id", "session", "game_id"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )
    return out


# ---------------------------------------------------------------------------
# A5 Context Models (compatible with benchmarks.evaluate_model_on_folds)
# ---------------------------------------------------------------------------


def categorize_game_number(game_numbers: pd.Series) -> np.ndarray:
    """Bucket game_number into categorical '1', '2', or '3+'."""
    out = np.empty(len(game_numbers), dtype=object)
    for i, val in enumerate(game_numbers):
        num = int(str(val).strip())
        if num <= 1:
            out[i] = "1"
        elif num == 2:
            out[i] = "2"
        else:
            out[i] = "3+"
    return out


class ShrunkSideModel:
    """M2: Empirical-Bayes blue-side win rate shrunk toward 50% by (league_group, season).

    Global shrunk rate: ``p0 = (W + 0.5 * m) / (N + m)``.
    Cell rate for ``g = (league_group, season)``: ``p_g = (w_g + m * p0) / (n_g + m)``.
    Unseen cells at test time receive ``p0``. ``m = math.inf`` gives constant 0.5.
    """

    def __init__(self, shrinkage: float = 100.0) -> None:
        if shrinkage < 0.0 or math.isnan(shrinkage):
            raise ValueError(f"shrinkage must be >= 0 (or inf), got {shrinkage}")
        self.shrinkage = float(shrinkage)
        self.name = f"shrunk_side_m{shrinkage:g}"
        self.global_rate_: float | None = None
        self.cell_rates_: dict[tuple[str, str], float] = {}

    def fit(self, train_games: pd.DataFrame) -> ShrunkSideModel:
        if train_games.empty:
            raise ValueError("train_games must not be empty")
        required = {"blue_won", "league_group", "season"}
        missing = required - set(train_games.columns)
        if missing:
            raise ValueError(f"train_games missing required columns: {sorted(missing)}")

        if math.isinf(self.shrinkage):
            self.global_rate_ = 0.5
            self.cell_rates_ = {}
            return self

        y = train_games["blue_won"].astype(float)
        n_total = float(len(y))
        w_total = float(y.sum())
        m = self.shrinkage
        p0 = (w_total + 0.5 * m) / (n_total + m)
        self.global_rate_ = float(p0)

        self.cell_rates_ = {}
        lg_s = train_games["league_group"].astype(str)
        se_s = train_games["season"].astype(str)
        for (lg, se), grp_y in y.groupby([lg_s, se_s], sort=True):
            n_g = float(len(grp_y))
            w_g = float(grp_y.sum())
            self.cell_rates_[(str(lg), str(se))] = float(
                (w_g + m * p0) / (n_g + m)
            )
        return self

    def predict(self, test_games: pd.DataFrame) -> np.ndarray:
        if self.global_rate_ is None:
            raise RuntimeError("Model must be fitted before calling predict()")
        if math.isinf(self.shrinkage):
            return np.full(len(test_games), 0.5, dtype=float)
        lgs = test_games["league_group"].astype(str).tolist()
        seasons = test_games["season"].astype(str).tolist()
        return np.array(
            [
                self.cell_rates_.get((lg, se), self.global_rate_)
                for lg, se in zip(lgs, seasons)
            ],
            dtype=float,
        )

    def predict_logit(self, test_games: pd.DataFrame) -> np.ndarray:
        return _logit(self.predict(test_games))


class EloRecalibratedModel:
    """M3 / M4: Logistic recalibration ``P(blue) = sigmoid(alpha + beta * diff)``."""

    def __init__(
        self,
        diff_col: str,
        *,
        scale: float = ELO_SCALE,
        name: str = "elo_recalibrated",
    ) -> None:
        self.diff_col = diff_col
        self.scale = float(scale)
        self.name = name
        self.intercept_: float | None = None
        self.slope_: float | None = None

    def fit(self, train_games: pd.DataFrame) -> EloRecalibratedModel:
        if train_games.empty:
            raise ValueError("train_games must not be empty")
        required = {"blue_won", self.diff_col}
        missing = required - set(train_games.columns)
        if missing:
            raise ValueError(f"train_games missing required columns: {sorted(missing)}")

        y = train_games["blue_won"].to_numpy(dtype=float)
        x = train_games[self.diff_col].to_numpy(dtype=float) / self.scale

        if np.unique(y).size < 2 or float(np.std(x)) < 1e-12:
            p = float(np.clip(np.mean(y), PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS))
            self.intercept_ = float(math.log(p / (1.0 - p)))
            self.slope_ = 0.0
            return self

        def nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            a, b = params[0], params[1]
            eta = a + b * x
            nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
            prob = _sigmoid(eta)
            diff = prob - y
            grad = np.array(
                [float(np.sum(diff)), float(np.sum(diff * x))], dtype=float
            )
            return nll, grad

        res = optimize.minimize(
            nll_and_grad,
            x0=np.array([0.0, math.log(10.0)], dtype=float),
            jac=True,
            method="BFGS",
            options={"gtol": 1e-10, "maxiter": 500},
        )
        self.intercept_ = float(res.x[0])
        self.slope_ = float(res.x[1]) / self.scale
        return self

    def predict(self, test_games: pd.DataFrame) -> np.ndarray:
        if self.intercept_ is None or self.slope_ is None:
            raise RuntimeError("Model must be fitted before calling predict()")
        x_raw = test_games[self.diff_col].to_numpy(dtype=float)
        return _sigmoid(self.intercept_ + self.slope_ * x_raw)


class CombinedContextModel:
    """M5: Best Elo + M2 shrunk side term (offset) + game number (1 / 2 / 3+).

    Fits ``logit(P(blue)) = logit(p_M2) + beta * diff + theta_2 * (I(g=2) - mean_2)
    + theta_3 * (I(g>=3) - mean_3)`` on each block's training games so the
    mean side logit stays anchored at M2's shrunk baseline.
    """

    def __init__(
        self,
        diff_col: str,
        *,
        side_shrinkage: float,
        scale: float = ELO_SCALE,
        game_num_col: str = "game_number",
        name: str = "combined_context",
    ) -> None:
        self.diff_col = diff_col
        self.side_shrinkage = float(side_shrinkage)
        self.scale = float(scale)
        self.game_num_col = game_num_col
        self.name = name

        self.side_model_: ShrunkSideModel | None = None
        self.z2_mean_: float = 0.0
        self.z3_mean_: float = 0.0
        self.slope_: float | None = None
        self.theta_game2_: float | None = None
        self.theta_game3plus_: float | None = None

    def fit(self, train_games: pd.DataFrame) -> CombinedContextModel:
        if train_games.empty:
            raise ValueError("train_games must not be empty")
        required = {"blue_won", self.diff_col, self.game_num_col, "league_group", "season"}
        missing = required - set(train_games.columns)
        if missing:
            raise ValueError(f"train_games missing required columns: {sorted(missing)}")

        side_model = ShrunkSideModel(shrinkage=self.side_shrinkage).fit(train_games)
        offset = side_model.predict_logit(train_games)

        y = train_games["blue_won"].to_numpy(dtype=float)
        x_elo = train_games[self.diff_col].to_numpy(dtype=float) / self.scale
        cats = categorize_game_number(train_games[self.game_num_col])
        z2_raw = (cats == "2").astype(float)
        z3_raw = (cats == "3+").astype(float)
        z2_mean = float(z2_raw.mean())
        z3_mean = float(z3_raw.mean())
        X = np.column_stack([x_elo, z2_raw - z2_mean, z3_raw - z3_mean])

        # Tiny L2 ridge (1e-6) solely for numerical stability when a category is absent
        ridge = 1e-6

        def nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            eta = offset + X @ params
            nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta)) + 0.5 * ridge * float(
                np.dot(params, params)
            )
            prob = _sigmoid(eta)
            grad = X.T @ (prob - y) + ridge * params
            return nll, grad

        res = optimize.minimize(
            nll_and_grad,
            x0=np.array([math.log(10.0), 0.0, 0.0], dtype=float),
            jac=True,
            method="BFGS",
            options={"gtol": 1e-10, "maxiter": 500},
        )
        self.side_model_ = side_model
        self.z2_mean_ = z2_mean
        self.z3_mean_ = z3_mean
        self.slope_ = float(res.x[0]) / self.scale
        self.theta_game2_ = float(res.x[1])
        self.theta_game3plus_ = float(res.x[2])
        return self

    def predict(self, test_games: pd.DataFrame) -> np.ndarray:
        if self.side_model_ is None or self.slope_ is None:
            raise RuntimeError("Model must be fitted before calling predict()")
        offset = self.side_model_.predict_logit(test_games)
        x_raw = test_games[self.diff_col].to_numpy(dtype=float)
        cats = categorize_game_number(test_games[self.game_num_col])
        z2 = (cats == "2").astype(float) - self.z2_mean_
        z3 = (cats == "3+").astype(float) - self.z3_mean_
        eta = (
            offset
            + self.slope_ * x_raw
            + float(self.theta_game2_) * z2
            + float(self.theta_game3plus_) * z3
        )
        return _sigmoid(eta)
