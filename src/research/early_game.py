"""Early-game dynamics analysis and plotting helpers for experiment A2a.

Descriptive only — no predictive model selection and no verdicts.

Scope rules enforced by this module (``docs/research/BRIEF_A2A_EARLY_GAME.md``):
1. Vault games are **never** used in any view (blocks 1–9 only).
2. Win-related views (Section 4) use ``OUTCOME_BLOCKS`` only (default blocks 1–5,
   all 2025). If any confirmation block (6–9) is included, every affected output
   carries a prominent warning.
3. Non-outcome views (Sections 2, 3, 5, 6) use all development blocks 1–9 so
   2025 and 2026 can be compared.
4. No breakdowns by champion, composition, or draft.
5. In-game states (G15 and other checkpoints) are conditional variables, never
   pregame features, and are labeled that way.
6. No raw row dumps — aggregates only, with level, count/denominator, blocks,
   and vault status on every output.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.research.metrics import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    paired_series_bootstrap,
    per_game_brier_score,
    per_game_log_loss,
)
from src.research.plotting import (
    LEAGUE_COLORS,
    _apply_titles,
    _empty_figure,
    format_scope_subtitle,
)
from src.research.splits import (
    DEFAULT_ASSIGNMENT_PATH,
    GAME_KEY_COLS,
    LEAGUE_GROUPS,
    load_splits,
)

DEFAULT_DERIVED_DIR = Path("derived")
DEFAULT_A5_RATINGS_REL = Path("research") / "A5" / "ratings_asof.parquet"

EMPTY_SELECTION_MESSAGE: str = "No games match the current parameters"

DEV_BLOCKS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9)
DEFAULT_OUTCOME_BLOCKS: tuple[int, ...] = (1, 2, 3, 4, 5)
CONFIRMATION_BLOCKS: frozenset[int] = frozenset({6, 7, 8, 9})
VALID_GOLD_MEASURES: tuple[str, ...] = ("raw", "relative")

DEFAULT_CHECKPOINTS: tuple[int, ...] = (5, 10, 15, 20)
DEFAULT_DEFICIT_BANDS: tuple[float, ...] = (
    -4000.0,
    -2500.0,
    -1500.0,
    -500.0,
    500.0,
    1500.0,
    2500.0,
    4000.0,
)
DEFAULT_RELATIVE_BINS: tuple[float, ...] = (
    -0.12,
    -0.09,
    -0.06,
    -0.03,
    -0.01,
    0.01,
    0.03,
    0.06,
    0.09,
    0.12,
)

SEASON_COLORS: dict[str, str] = {
    "2025": "#1f77b4",
    "2026": "#d95f02",
    "All": "#333333",
}

KILL_DISAGREEMENT_NOTE: str = (
    "FLAG: kill totals disagree in 69/1,697 games (53/1,346 dev) — FINDINGS.md"
)

STATE_CORR_COLUMNS: tuple[tuple[str, str], ...] = (
    ("gold_diff", "Gold diff (raw)"),
    ("rel_gold_diff", "Gold diff (rel)"),
    ("xp_diff", "XP diff"),
    ("towers_diff", "Towers diff"),
    ("kills_diff", "Kills diff [FLAG*]"),
    ("structures_diff", "Structures diff"),
)


# ---------------------------------------------------------------------------
# Scope helpers and dataclasses
# ---------------------------------------------------------------------------


def _normalize_key_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in GAME_KEY_COLS:
        if col in out.columns:
            out[col] = out[col].astype(str)
    return out


def confirmation_blocks_in(outcome_blocks: Sequence[int]) -> tuple[int, ...]:
    """Return sorted confirmation blocks (6–9) present in ``outcome_blocks``."""
    return tuple(sorted({int(b) for b in outcome_blocks if int(b) in CONFIRMATION_BLOCKS}))


def format_outcome_block_warning(outcome_blocks: Sequence[int]) -> str:
    """Return a prominent warning string if any confirmation block (6–9) is included."""
    conf = confirmation_blocks_in(outcome_blocks)
    if not conf:
        return ""
    blocks_str = ", ".join(str(b) for b in conf)
    return (
        f"WARNING: OUTCOME_BLOCKS includes confirmation block(s) [{blocks_str}] (blocks 6-9). "
        "Confirmation outcomes are being viewed — record this in RESULT.md (BRIEF_A2A Rule 2)."
    )


def format_blocks_label(blocks: Sequence[int]) -> str:
    """Format a sequence of block integers concisely (e.g. 'Blocks 1-5')."""
    uniq = sorted({int(b) for b in blocks})
    if not uniq:
        return "Blocks: none"
    if len(uniq) == 1:
        return f"Block {uniq[0]}"
    if uniq == list(range(uniq[0], uniq[-1] + 1)):
        return f"Blocks {uniq[0]}-{uniq[-1]}"
    return "Blocks " + ", ".join(str(b) for b in uniq)


def empty_selection_message(n_games: int) -> str | None:
    """Return the standard empty-selection message when ``n_games == 0``."""
    return EMPTY_SELECTION_MESSAGE if int(n_games) == 0 else None


@dataclass
class EarlyGameTables:
    """Container for Stage 0 tables, F1 splits, and A5 lineup ratings."""

    games: pd.DataFrame
    state_grid: pd.DataFrame
    quality_flags: pd.DataFrame
    splits: pd.DataFrame
    ratings_asof: pd.DataFrame


@dataclass
class EarlyGameContext:
    """Parameter-filtered A2a context enforcing vault exclusion and block rules."""

    dev_games: pd.DataFrame
    outcome_games: pd.DataFrame
    dev_state_grid: pd.DataFrame
    outcome_state_grid: pd.DataFrame
    dev_checkpoints: pd.DataFrame
    outcome_checkpoints: pd.DataFrame
    checkpoints: tuple[int, ...]
    gold_measure: str
    league_groups: tuple[str, ...]
    seasons: tuple[str, ...]
    outcome_blocks: tuple[int, ...]
    include_flagged_clock: bool
    deficit_bands: tuple[float, ...]
    min_bin_games: int
    n_dev_games: int
    n_dev_series: int
    n_outcome_games: int
    n_outcome_series: int
    n_dev_universe_total: int
    n_outcome_universe_total: int
    confirmation_blocks_used: tuple[int, ...]
    outcome_warning: str

    def check_ready(self, view: str = "dev") -> bool:
        """Print empty-selection message or confirmation warning; return True if non-empty."""
        if view == "outcome":
            if self.outcome_warning:
                print(self.outcome_warning)
            msg = empty_selection_message(self.n_outcome_games)
            if msg is not None:
                print(msg)
                return False
            return True
        msg = empty_selection_message(self.n_dev_games)
        if msg is not None:
            print(msg)
            return False
        return True

    def blocks_label(self, view: str = "dev") -> str:
        if view == "outcome":
            return format_blocks_label(self.outcome_blocks)
        return format_blocks_label(DEV_BLOCKS)

    def scope_subtitle(
        self,
        *,
        level: str,
        count: int,
        denominator: int,
        view: str = "dev",
        extra: str | None = None,
    ) -> str:
        parts = [self.blocks_label(view), "Conditional on in-game state (not pregame)"]
        if view == "outcome" and self.confirmation_blocks_used:
            parts.append(
                "WARNING: CONFIRMATION BLOCKS "
                + ",".join(str(b) for b in self.confirmation_blocks_used)
            )
        if extra:
            parts.append(extra)
        return format_scope_subtitle(
            level=level,
            count=count,
            denominator=denominator,
            include_vault=False,
            universe="state",
            extra=" | ".join(parts),
        )


def load_early_game_tables(
    derived_dir: Path | str = DEFAULT_DERIVED_DIR,
    splits_path: Path | str | None = None,
    ratings_path: Path | str | None = None,
) -> EarlyGameTables:
    """Load Stage 0 tables, F1 split assignments, and A5 M4 lineup ratings.

    Resolves the ``split`` column collision identically to ``data_overview.py``
    (``tournament_split`` vs. ``eval_split`` + ``is_vault``).
    """
    d_path = Path(derived_dir)
    if splits_path is None:
        s_path = d_path / "research" / "splits" / "assignment.parquet"
        if not s_path.is_file():
            s_path = Path(DEFAULT_ASSIGNMENT_PATH)
    else:
        s_path = Path(splits_path)

    r_path = Path(ratings_path) if ratings_path is not None else d_path / DEFAULT_A5_RATINGS_REL

    raw_games = _normalize_key_cols(pd.read_parquet(d_path / "games.parquet"))
    quality_flags = _normalize_key_cols(pd.read_parquet(d_path / "quality_flags.parquet"))
    state_grid = _normalize_key_cols(pd.read_parquet(d_path / "state_grid.parquet"))
    splits_df = _normalize_key_cols(load_splits(s_path))
    ratings_df = _normalize_key_cols(pd.read_parquet(r_path))

    games = raw_games.copy()
    if "split" in games.columns:
        games = games.rename(columns={"split": "tournament_split"})
    for col in ("patch", "season", "blue_team_id", "red_team_id", "winner_team_id"):
        if col in games.columns:
            games[col] = games[col].astype(str)

    split_cols = [
        *GAME_KEY_COLS,
        "league_group",
        "series_start_date",
        "split",
        "block",
    ]
    split_sub = splits_df[split_cols].rename(columns={"split": "eval_split"})
    games = games.merge(split_sub, on=list(GAME_KEY_COLS), how="left", validate="one_to_one")
    games["is_vault"] = games["eval_split"].eq("vault")

    qf_cols = [
        *GAME_KEY_COLS,
        "draft_eligible",
        "player_kill_sum_matches_team",
        "kill_events_match_final_team_kills",
    ]
    qf_cols = [c for c in qf_cols if c in quality_flags.columns]
    games = games.merge(quality_flags[qf_cols], on=list(GAME_KEY_COLS), how="left", validate="one_to_one")
    if (
        "player_kill_sum_matches_team" in games.columns
        and "kill_events_match_final_team_kills" in games.columns
    ):
        games["kill_totals_disagree"] = ~(
            games["player_kill_sum_matches_team"].fillna(True).astype(bool)
            & games["kill_events_match_final_team_kills"].fillna(True).astype(bool)
        )
    else:
        games["kill_totals_disagree"] = False

    rating_cols = [
        *GAME_KEY_COLS,
        "lineup_elo_blue",
        "lineup_elo_red",
        "lineup_elo_diff",
        "team_elo_diff",
    ]
    rating_cols = [c for c in rating_cols if c in ratings_df.columns]
    games = games.merge(ratings_df[rating_cols], on=list(GAME_KEY_COLS), how="left", validate="one_to_one")

    games["blue_won"] = (games["winner_team_id"] == games["blue_team_id"]).astype(float)

    return EarlyGameTables(
        games=games,
        state_grid=state_grid,
        quality_flags=quality_flags,
        splits=splits_df,
        ratings_asof=ratings_df,
    )


def filter_early_game_universe(
    games: pd.DataFrame,
    *,
    league_groups: Sequence[str] = LEAGUE_GROUPS,
    seasons: Sequence[int | str] = (2025, 2026),
    include_flagged_clock: bool = True,
    allowed_blocks: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Filter games to non-vault State-universe rows matching parameters.

    Vault games are **always** excluded (Rule 1).
    """
    df = games.copy()
    mask = pd.Series(True, index=df.index)
    if "analysis_eligible" in df.columns:
        mask &= df["analysis_eligible"].fillna(False).astype(bool)
    if "is_vault" in df.columns:
        mask &= ~df["is_vault"].fillna(False).astype(bool)
    if "eval_split" in df.columns:
        mask &= df["eval_split"].astype(str) != "vault"
    if "block" in df.columns:
        mask &= df["block"].notna()
        block_int = pd.to_numeric(df["block"], errors="coerce")
        mask &= block_int.isin(DEV_BLOCKS)
        if allowed_blocks is not None:
            allowed_set = {int(b) for b in allowed_blocks}
            mask &= block_int.isin(allowed_set)

    lg_set = {str(lg).strip() for lg in league_groups}
    mask &= df["league_group"].astype(str).isin(lg_set)

    season_set = {str(s).strip() for s in seasons}
    mask &= df["season"].astype(str).isin(season_set)

    if not include_flagged_clock and "clock_regression" in df.columns:
        mask &= ~df["clock_regression"].fillna(False).astype(bool)

    return df.loc[mask].copy().reset_index(drop=True)


# ---------------------------------------------------------------------------
# Checkpoint extraction and team-game perspective
# ---------------------------------------------------------------------------


def extract_checkpoint_state(
    games: pd.DataFrame,
    state_grid: pd.DataFrame,
    checkpoints: Sequence[int],
) -> pd.DataFrame:
    """Extract blue-minus-red state differences at requested minute checkpoints.

    Only games with both a ``blue`` and a ``red`` team row at ``minute`` are
    retained (conditioning automatically on games still running at ``minute``).
    """
    cp_list = sorted({int(c) for c in checkpoints})
    if games.empty or state_grid.empty or not cp_list:
        return pd.DataFrame(
            columns=[
                *GAME_KEY_COLS,
                "minute",
                "gold_blue",
                "gold_red",
                "total_gold",
                "gold_diff",
                "rel_gold_diff",
            ]
        )

    g_norm = _normalize_key_cols(games)
    sg_norm = _normalize_key_cols(state_grid)
    sg_sub = sg_norm[sg_norm["minute"].isin(cp_list)].copy()
    if sg_sub.empty:
        return pd.DataFrame(
            columns=[
                *GAME_KEY_COLS,
                "minute",
                "gold_blue",
                "gold_red",
                "total_gold",
                "gold_diff",
                "rel_gold_diff",
            ]
        )

    keys = g_norm[list(GAME_KEY_COLS)].drop_duplicates()
    sg_sub = sg_sub.merge(keys, on=list(GAME_KEY_COLS), how="inner")

    value_cols = [
        c
        for c in ("gold", "xp", "towers", "kills", "structures_destroyed", "vision_score")
        if c in sg_sub.columns
    ]
    if "gold" not in value_cols:
        raise ValueError("state_grid must contain a 'gold' column")

    join_cols = [*GAME_KEY_COLS, "minute"]
    blue = sg_sub[sg_sub["side"].astype(str).str.lower() == "blue"][
        [*join_cols, *value_cols]
    ].rename(columns={c: f"{c}_blue" for c in value_cols})
    red = sg_sub[sg_sub["side"].astype(str).str.lower() == "red"][
        [*join_cols, *value_cols]
    ].rename(columns={c: f"{c}_red" for c in value_cols})

    paired = blue.merge(red, on=join_cols, how="inner", validate="one_to_one")
    paired["gold_blue"] = paired["gold_blue"].astype(float)
    paired["gold_red"] = paired["gold_red"].astype(float)
    paired["total_gold"] = paired["gold_blue"] + paired["gold_red"]
    paired["gold_diff"] = paired["gold_blue"] - paired["gold_red"]
    paired["rel_gold_diff"] = np.where(
        paired["total_gold"] > 0.0,
        paired["gold_diff"] / paired["total_gold"],
        np.nan,
    )

    diff_map = {
        "xp": "xp_diff",
        "towers": "towers_diff",
        "kills": "kills_diff",
        "structures_destroyed": "structures_diff",
        "vision_score": "vision_diff",
    }
    for src, dst in diff_map.items():
        if src in value_cols:
            paired[dst] = paired[f"{src}_blue"].astype(float) - paired[f"{src}_red"].astype(float)

    meta_candidates = [
        "league_group",
        "season",
        "block",
        "eval_split",
        "duration_seconds",
        "clock_regression",
        "kill_totals_disagree",
        "lineup_elo_diff",
        "blue_won",
    ]
    meta_cols = [c for c in meta_candidates if c in g_norm.columns]
    out = paired.merge(
        g_norm[[*GAME_KEY_COLS, *meta_cols]],
        on=list(GAME_KEY_COLS),
        how="inner",
        validate="many_to_one",
    )
    return out.sort_values(by=["minute", *GAME_KEY_COLS], kind="mergesort").reset_index(drop=True)


def to_team_game_perspective(
    checkpoint_df: pd.DataFrame,
    *,
    include_outcome: bool = True,
) -> pd.DataFrame:
    """Expand game-level checkpoint rows into two team-game rows per game.

    Each game appears once from blue's perspective (``+diff``, ``blue_won``) and
    once from red's perspective (``-diff``, ``1 - blue_won``).
    """
    if checkpoint_df.empty:
        cols = list(checkpoint_df.columns) + ["side", "team_strength_diff"]
        if include_outcome and "won" not in cols:
            cols.append("won")
        return pd.DataFrame(columns=cols)

    sign_flip_cols = [
        c
        for c in (
            "gold_diff",
            "rel_gold_diff",
            "xp_diff",
            "towers_diff",
            "kills_diff",
            "structures_diff",
            "vision_diff",
        )
        if c in checkpoint_df.columns
    ]

    blue = checkpoint_df.copy()
    blue["side"] = "blue"
    if "lineup_elo_diff" in blue.columns:
        blue["team_strength_diff"] = blue["lineup_elo_diff"].astype(float)
    else:
        blue["team_strength_diff"] = np.nan

    red = checkpoint_df.copy()
    red["side"] = "red"
    for col in sign_flip_cols:
        red[col] = -red[col].astype(float)
    if "lineup_elo_diff" in red.columns:
        red["team_strength_diff"] = -red["lineup_elo_diff"].astype(float)
    else:
        red["team_strength_diff"] = np.nan

    if include_outcome and "blue_won" in checkpoint_df.columns:
        blue["won"] = blue["blue_won"].astype(float)
        red["won"] = 1.0 - red["blue_won"].astype(float)

    drop_cols = [c for c in ("blue_won", "lineup_elo_diff") if c in blue.columns]
    if drop_cols:
        blue = blue.drop(columns=drop_cols)
        red = red.drop(columns=drop_cols)

    combined = pd.concat([blue, red], ignore_index=True)
    sort_cols = [c for c in ("minute", *GAME_KEY_COLS, "side") if c in combined.columns]
    return combined.sort_values(by=sort_cols, kind="mergesort").reset_index(drop=True)


def build_early_game_context(
    tables: EarlyGameTables,
    *,
    checkpoints: Sequence[int] = DEFAULT_CHECKPOINTS,
    gold_measure: str = "raw",
    league_groups: Sequence[str] = LEAGUE_GROUPS,
    seasons: Sequence[int | str] = (2025, 2026),
    outcome_blocks: Sequence[int] = DEFAULT_OUTCOME_BLOCKS,
    include_flagged_clock: bool = True,
    deficit_bands: Sequence[float] = DEFAULT_DEFICIT_BANDS,
    min_bin_games: int = 30,
) -> EarlyGameContext:
    """Build parameter-filtered non-outcome (blocks 1–9) and outcome views."""
    measure = str(gold_measure).strip().lower()
    if measure not in VALID_GOLD_MEASURES:
        raise ValueError(f"gold_measure must be one of {VALID_GOLD_MEASURES}, got {gold_measure!r}")

    cp_tuple = tuple(sorted({int(c) for c in checkpoints}))
    if not cp_tuple or any(c <= 0 for c in cp_tuple):
        raise ValueError(f"checkpoints must contain positive integers, got {checkpoints!r}")

    bands_tuple = tuple(float(b) for b in deficit_bands)
    if len(bands_tuple) < 2 or any(
        bands_tuple[i] >= bands_tuple[i + 1] for i in range(len(bands_tuple) - 1)
    ):
        raise ValueError(f"deficit_bands must be strictly increasing, got {deficit_bands!r}")

    if int(min_bin_games) < 1:
        raise ValueError(f"min_bin_games must be >= 1, got {min_bin_games!r}")

    ob_tuple = tuple(sorted({int(b) for b in outcome_blocks}))
    conf_used = confirmation_blocks_in(ob_tuple)
    warning = format_outcome_block_warning(ob_tuple)

    all_dev = filter_early_game_universe(
        tables.games,
        league_groups=LEAGUE_GROUPS,
        seasons=("2025", "2026"),
        include_flagged_clock=True,
        allowed_blocks=DEV_BLOCKS,
    )
    all_outcome = filter_early_game_universe(
        tables.games,
        league_groups=LEAGUE_GROUPS,
        seasons=("2025", "2026"),
        include_flagged_clock=True,
        allowed_blocks=ob_tuple,
    )

    dev_games = filter_early_game_universe(
        tables.games,
        league_groups=league_groups,
        seasons=seasons,
        include_flagged_clock=include_flagged_clock,
        allowed_blocks=DEV_BLOCKS,
    )
    outcome_games = filter_early_game_universe(
        tables.games,
        league_groups=league_groups,
        seasons=seasons,
        include_flagged_clock=include_flagged_clock,
        allowed_blocks=ob_tuple,
    )

    def _subset_sg(g_df: pd.DataFrame) -> pd.DataFrame:
        if g_df.empty or tables.state_grid.empty:
            return tables.state_grid.iloc[0:0].copy()
        keys = g_df[list(GAME_KEY_COLS)].drop_duplicates()
        return tables.state_grid.merge(keys, on=list(GAME_KEY_COLS), how="inner")

    dev_sg = _subset_sg(dev_games)
    outcome_sg = _subset_sg(outcome_games)

    # Strip outcome column from dev_checkpoints so Sections 2/3/5/6 never touch it
    dev_games_no_outcome = dev_games.drop(
        columns=[c for c in ("blue_won", "winner_team_id", "feed_winner_team_id") if c in dev_games.columns]
    )
    dev_cp = extract_checkpoint_state(dev_games_no_outcome, dev_sg, cp_tuple)
    outcome_cp = extract_checkpoint_state(outcome_games, outcome_sg, cp_tuple)

    return EarlyGameContext(
        dev_games=dev_games_no_outcome,
        outcome_games=outcome_games,
        dev_state_grid=dev_sg,
        outcome_state_grid=outcome_sg,
        dev_checkpoints=dev_cp,
        outcome_checkpoints=outcome_cp,
        checkpoints=cp_tuple,
        gold_measure=measure,
        league_groups=tuple(str(lg) for lg in league_groups),
        seasons=tuple(str(s) for s in seasons),
        outcome_blocks=ob_tuple,
        include_flagged_clock=bool(include_flagged_clock),
        deficit_bands=bands_tuple,
        min_bin_games=int(min_bin_games),
        n_dev_games=int(len(dev_games)),
        n_dev_series=int(dev_games["series_id"].nunique()) if not dev_games.empty else 0,
        n_outcome_games=int(len(outcome_games)),
        n_outcome_series=int(outcome_games["series_id"].nunique()) if not outcome_games.empty else 0,
        n_dev_universe_total=int(len(all_dev)),
        n_outcome_universe_total=int(len(all_outcome)),
        confirmation_blocks_used=conf_used,
        outcome_warning=warning,
    )


def summarize_scope(ctx: EarlyGameContext) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (overview_df, by_league_season_df, checkpoint_running_df) for Section 1."""
    def _summary_row(label: str, g_df: pd.DataFrame, blocks_lbl: str, denom: int) -> dict[str, Any]:
        seasons_present = (
            ", ".join(sorted(g_df["season"].astype(str).unique())) if not g_df.empty else "none"
        )
        min_dur = (
            float(g_df["duration_seconds"].min()) / 60.0
            if (not g_df.empty and "duration_seconds" in g_df.columns)
            else float("nan")
        )
        kill_mis = (
            int(g_df["kill_totals_disagree"].sum())
            if (not g_df.empty and "kill_totals_disagree" in g_df.columns)
            else 0
        )
        return {
            "view": label,
            "blocks": blocks_lbl,
            "n_games": int(len(g_df)),
            "denominator": int(denom),
            "n_series": int(g_df["series_id"].nunique()) if not g_df.empty else 0,
            "seasons_present": seasons_present,
            "vault_games": 0,
            "min_duration_min": round(min_dur, 2) if not math.isnan(min_dur) else float("nan"),
            "kill_disagreement_games": kill_mis,
        }

    overview = pd.DataFrame(
        [
            _summary_row(
                "Non-outcome views (Sections 2, 3, 5, 6)",
                ctx.dev_games,
                ctx.blocks_label("dev"),
                ctx.n_dev_universe_total,
            ),
            _summary_row(
                "Outcome views (Section 4)",
                ctx.outcome_games,
                ctx.blocks_label("outcome"),
                ctx.n_outcome_universe_total,
            ),
        ]
    )

    ls_rows = []
    if not ctx.dev_games.empty:
        dev_grp = (
            ctx.dev_games.groupby(["league_group", "season"], sort=True)
            .agg(dev_games=("game_id", "count"), dev_series=("series_id", "nunique"))
            .reset_index()
        )
        if not ctx.outcome_games.empty:
            out_grp = (
                ctx.outcome_games.groupby(["league_group", "season"], sort=True)
                .agg(outcome_games=("game_id", "count"), outcome_series=("series_id", "nunique"))
                .reset_index()
            )
            merged = dev_grp.merge(out_grp, on=["league_group", "season"], how="left")
        else:
            merged = dev_grp.copy()
            merged["outcome_games"] = 0
            merged["outcome_series"] = 0
        merged["outcome_games"] = merged["outcome_games"].fillna(0).astype(int)
        merged["outcome_series"] = merged["outcome_series"].fillna(0).astype(int)
        ls_rows = merged.to_dict("records")
    by_ls = pd.DataFrame(
        ls_rows,
        columns=["league_group", "season", "dev_games", "dev_series", "outcome_games", "outcome_series"],
    )

    cp_rows = []
    for cp in ctx.checkpoints:
        n_dev_cp = (
            int((ctx.dev_checkpoints["minute"] == cp).sum())
            if not ctx.dev_checkpoints.empty
            else 0
        )
        n_out_cp = (
            int((ctx.outcome_checkpoints["minute"] == cp).sum())
            if not ctx.outcome_checkpoints.empty
            else 0
        )
        note = (
            "All games still running"
            if (n_dev_cp == ctx.n_dev_games and cp <= 20)
            else "Conditioned on games still running at minute t"
        )
        cp_rows.append(
            {
                "checkpoint_min": cp,
                "dev_games_running": n_dev_cp,
                "dev_denominator": ctx.n_dev_games,
                "outcome_games_running": n_out_cp,
                "outcome_denominator": ctx.n_outcome_games,
                "note": note,
            }
        )
    cp_df = pd.DataFrame(cp_rows)
    return overview, by_ls, cp_df


# ---------------------------------------------------------------------------
# Section 2: Distributions, QQ (Normal vs Student-t), and game tempo
# ---------------------------------------------------------------------------


def _fit_student_t_safe(values: np.ndarray) -> dict[str, float]:
    """Fit MLE Student-t and compare AIC against Normal."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n < 5 or float(np.std(arr)) < 1e-12:
        return {
            "df": float("nan"),
            "loc": float("nan"),
            "scale": float("nan"),
            "aic_normal": float("nan"),
            "aic_t": float("nan"),
            "delta_aic_normal_minus_t": float("nan"),
        }
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=0))
    ll_norm = float(np.sum(stats.norm.logpdf(arr, loc=mu, scale=sd)))
    aic_norm = 2.0 * 2.0 - 2.0 * ll_norm
    try:
        z = (arr - mu) / sd
        df, z_loc, z_scale = stats.t.fit(z)
        df = float(min(max(df, 1.01), 200.0))
        loc = float(mu + sd * z_loc)
        scale = float(sd * z_scale)
        ll_t = float(np.sum(stats.t.logpdf(arr, df=df, loc=loc, scale=scale)))
        aic_t = 2.0 * 3.0 - 2.0 * ll_t
        return {
            "df": df,
            "loc": loc,
            "scale": scale,
            "aic_normal": aic_norm,
            "aic_t": aic_t,
            "delta_aic_normal_minus_t": aic_norm - aic_t,
        }
    except Exception:
        return {
            "df": float("nan"),
            "loc": float("nan"),
            "scale": float("nan"),
            "aic_normal": aic_norm,
            "aic_t": float("nan"),
            "delta_aic_normal_minus_t": float("nan"),
        }


def qq_normal_vs_student_t(values: Any) -> dict[str, Any]:
    """Compute empirical quantiles vs Normal and fitted Student-t theoretical quantiles."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n < 5:
        return {
            "n": n,
            "norm_q": np.array([], dtype=float),
            "emp_q": np.array([], dtype=float),
            "norm_line": np.array([], dtype=float),
            "t_line": np.array([], dtype=float),
            "mean": float("nan"),
            "std": float("nan"),
            "excess_kurtosis": float("nan"),
            "t_df": float("nan"),
            "delta_aic_normal_minus_t": float("nan"),
        }
    emp_q = np.sort(arr)
    probs = (np.arange(1, n + 1, dtype=float) - 0.375) / (n + 0.25)
    norm_q = stats.norm.ppf(probs)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    norm_line = mu + sd * norm_q
    ek = float(stats.kurtosis(arr, fisher=True, bias=False)) if n >= 4 else float("nan")
    t_fit = _fit_student_t_safe(arr)
    if np.isfinite(t_fit["df"]) and np.isfinite(t_fit["scale"]):
        t_line = stats.t.ppf(probs, df=t_fit["df"], loc=t_fit["loc"], scale=t_fit["scale"])
    else:
        t_line = np.full_like(norm_q, np.nan)
    return {
        "n": int(n),
        "norm_q": norm_q,
        "emp_q": emp_q,
        "norm_line": norm_line,
        "t_line": t_line,
        "mean": mu,
        "std": sd,
        "excess_kurtosis": ek,
        "t_df": t_fit["df"],
        "delta_aic_normal_minus_t": t_fit["delta_aic_normal_minus_t"],
    }


def gold_diff_distribution_summary(
    checkpoint_df: pd.DataFrame,
    *,
    include_season_pooled: bool = True,
) -> pd.DataFrame:
    """Summarize raw and relative gold differences by (minute, league_group, season)."""
    if checkpoint_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []

    def _agg_block(sub: pd.DataFrame, minute: int, lg: str, season: str) -> None:
        n_games = int(len(sub))
        n_series = int(sub["series_id"].nunique()) if "series_id" in sub.columns else n_games
        raw = sub["gold_diff"].dropna().to_numpy(dtype=float)
        rel = sub["rel_gold_diff"].dropna().to_numpy(dtype=float)
        t_raw = _fit_student_t_safe(raw)
        t_rel = _fit_student_t_safe(rel)
        rows.append(
            {
                "minute": int(minute),
                "league_group": lg,
                "season": season,
                "n_games": n_games,
                "n_series": n_series,
                "raw_mean": float(np.mean(raw)) if raw.size else float("nan"),
                "raw_std": float(np.std(raw, ddof=1)) if raw.size > 1 else float("nan"),
                "raw_q10": float(np.quantile(raw, 0.10)) if raw.size else float("nan"),
                "raw_q25": float(np.quantile(raw, 0.25)) if raw.size else float("nan"),
                "raw_median": float(np.median(raw)) if raw.size else float("nan"),
                "raw_q75": float(np.quantile(raw, 0.75)) if raw.size else float("nan"),
                "raw_q90": float(np.quantile(raw, 0.90)) if raw.size else float("nan"),
                "raw_kurtosis": float(stats.kurtosis(raw, fisher=True, bias=False))
                if raw.size >= 4
                else float("nan"),
                "raw_t_df": t_raw["df"],
                "raw_delta_aic": t_raw["delta_aic_normal_minus_t"],
                "rel_mean_pct": 100.0 * float(np.mean(rel)) if rel.size else float("nan"),
                "rel_std_pct": 100.0 * float(np.std(rel, ddof=1)) if rel.size > 1 else float("nan"),
                "rel_q10_pct": 100.0 * float(np.quantile(rel, 0.10)) if rel.size else float("nan"),
                "rel_median_pct": 100.0 * float(np.median(rel)) if rel.size else float("nan"),
                "rel_q90_pct": 100.0 * float(np.quantile(rel, 0.90)) if rel.size else float("nan"),
                "rel_kurtosis": float(stats.kurtosis(rel, fisher=True, bias=False))
                if rel.size >= 4
                else float("nan"),
                "rel_t_df": t_rel["df"],
                "rel_delta_aic": t_rel["delta_aic_normal_minus_t"],
            }
        )

    for (minute, lg, season), grp in checkpoint_df.groupby(
        ["minute", "league_group", "season"], sort=True
    ):
        _agg_block(grp, int(minute), str(lg), str(season))

    if include_season_pooled:
        for (minute, season), grp in checkpoint_df.groupby(["minute", "season"], sort=True):
            _agg_block(grp, int(minute), "ALL", str(season))

    return pd.DataFrame(rows).sort_values(
        by=["minute", "season", "league_group"], kind="mergesort"
    ).reset_index(drop=True)


def total_gold_per_minute_by_season(
    games: pd.DataFrame,
    state_grid: pd.DataFrame,
    *,
    max_minute: int = 20,
    checkpoints: Sequence[int] = DEFAULT_CHECKPOINTS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute game tempo (combined team total gold per minute) by season."""
    minutes = list(range(1, max(int(max_minute), max(checkpoints)) + 1))
    cp_all = extract_checkpoint_state(games, state_grid, minutes)
    if cp_all.empty:
        return pd.DataFrame(), pd.DataFrame()

    cp_all = cp_all.sort_values(by=[*GAME_KEY_COLS, "minute"], kind="mergesort").copy()
    cp_all["gold_per_min"] = cp_all["total_gold"] / cp_all["minute"].astype(float)
    cp_all["prev_total_gold"] = cp_all.groupby(list(GAME_KEY_COLS))["total_gold"].shift(1)
    cp_all["incremental_gold"] = cp_all["total_gold"] - cp_all["prev_total_gold"]

    by_min = (
        cp_all[cp_all["minute"] <= int(max_minute)]
        .groupby(["season", "minute"], sort=True)
        .agg(
            n_games=("game_id", "count"),
            n_series=("series_id", "nunique"),
            mean_total_gold=("total_gold", "mean"),
            mean_gold_per_min=("gold_per_min", "mean"),
            q25_gold_per_min=("gold_per_min", lambda s: float(np.quantile(s, 0.25))),
            q75_gold_per_min=("gold_per_min", lambda s: float(np.quantile(s, 0.75))),
            mean_incremental_gpm=("incremental_gold", "mean"),
        )
        .reset_index()
    )

    by_cp = (
        cp_all[cp_all["minute"].isin([int(c) for c in checkpoints])]
        .groupby(["minute", "season", "league_group"], sort=True)
        .agg(
            n_games=("game_id", "count"),
            n_series=("series_id", "nunique"),
            mean_total_gold=("total_gold", "mean"),
            std_total_gold=("total_gold", "std"),
            mean_gold_per_min=("gold_per_min", "mean"),
        )
        .reset_index()
    )
    return by_min, by_cp


# ---------------------------------------------------------------------------
# Section 3: Persistence, fan chart, band transitions, reversals, correlations
# ---------------------------------------------------------------------------


def leader_trajectory_fan_data(
    games: pd.DataFrame,
    state_grid: pd.DataFrame,
    *,
    anchor_minute: int = 15,
    max_minute: int = 20,
    measure: str = "raw",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Compute minute 1..max_minute quantiles from the minute-15 leader's perspective."""
    val_col = "gold_diff" if measure == "raw" else "rel_gold_diff"
    minutes = list(range(1, max(int(max_minute), int(anchor_minute)) + 1))
    grid = extract_checkpoint_state(games, state_grid, minutes)
    if grid.empty:
        return pd.DataFrame(), {"n_games_total": 0, "n_ties_excluded": 0, "n_games_included": 0}

    anchor = grid[grid["minute"] == int(anchor_minute)][
        [*GAME_KEY_COLS, "gold_diff"]
    ].rename(columns={"gold_diff": "_anchor_diff"})
    n_total = int(len(anchor))
    n_ties = int((anchor["_anchor_diff"] == 0.0).sum())
    anchor_non_tie = anchor[anchor["_anchor_diff"] != 0.0].copy()
    anchor_non_tie["_leader_sign"] = np.where(anchor_non_tie["_anchor_diff"] > 0.0, 1.0, -1.0)

    oriented = grid[grid["minute"] <= int(max_minute)].merge(
        anchor_non_tie[[*GAME_KEY_COLS, "_leader_sign"]],
        on=list(GAME_KEY_COLS),
        how="inner",
    )
    oriented["oriented_diff"] = oriented["_leader_sign"] * oriented[val_col].astype(float)

    rows: list[dict[str, Any]] = []

    def _collect(df_sub: pd.DataFrame, season_label: str) -> None:
        for minute, grp in df_sub.groupby("minute", sort=True):
            vals = grp["oriented_diff"].dropna().to_numpy(dtype=float)
            if vals.size == 0:
                continue
            rows.append(
                {
                    "season": season_label,
                    "minute": int(minute),
                    "n_games": int(vals.size),
                    "q10": float(np.quantile(vals, 0.10)),
                    "q25": float(np.quantile(vals, 0.25)),
                    "q50": float(np.quantile(vals, 0.50)),
                    "q75": float(np.quantile(vals, 0.75)),
                    "q90": float(np.quantile(vals, 0.90)),
                    "mean": float(np.mean(vals)),
                }
            )

    _collect(oriented, "All")
    for season, s_grp in oriented.groupby("season", sort=True):
        _collect(s_grp, str(season))

    meta = {
        "n_games_total": n_total,
        "n_ties_excluded": n_ties,
        "n_games_included": int(len(anchor_non_tie)),
    }
    return pd.DataFrame(rows), meta


def classify_gold_band(values: Any, *, threshold: float = 1500.0) -> pd.Categorical:
    """Classify gold differences into Behind / Even / Ahead bands at ±threshold."""
    arr = np.asarray(values, dtype=float)
    lbl_behind = f"Behind > {threshold:,.0f}"
    lbl_even = f"Even [-{threshold:,.0f}, +{threshold:,.0f}]"
    lbl_ahead = f"Ahead > {threshold:,.0f}"
    categories = [lbl_behind, lbl_even, lbl_ahead]
    labels = np.where(
        arr < -threshold,
        lbl_behind,
        np.where(arr > threshold, lbl_ahead, lbl_even),
    )
    return pd.Categorical(labels, categories=categories, ordered=True)


def band_transition_table(
    checkpoint_df: pd.DataFrame,
    from_minute: int,
    to_minute: int,
    *,
    threshold: float = 1500.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Compute 3×3 team-game transition counts and row-% between two checkpoints."""
    tg = to_team_game_perspective(checkpoint_df, include_outcome=False)
    t1 = tg[tg["minute"] == int(from_minute)][[*GAME_KEY_COLS, "side", "gold_diff"]].rename(
        columns={"gold_diff": "diff_from"}
    )
    t2 = tg[tg["minute"] == int(to_minute)][[*GAME_KEY_COLS, "side", "gold_diff"]].rename(
        columns={"gold_diff": "diff_to"}
    )
    paired = t1.merge(t2, on=[*GAME_KEY_COLS, "side"], how="inner", validate="one_to_one")
    n_tg = int(len(paired))
    n_games = int(paired[list(GAME_KEY_COLS)].drop_duplicates().shape[0]) if n_tg else 0
    n_series = int(paired["series_id"].nunique()) if n_tg else 0

    b_from = classify_gold_band(paired["diff_from"], threshold=threshold)
    b_to = classify_gold_band(paired["diff_to"], threshold=threshold)
    counts = pd.crosstab(b_from, b_to, dropna=False)
    counts.index.name = f"Min {from_minute} band"
    counts.columns.name = f"Min {to_minute} band"

    row_totals = counts.sum(axis=1)
    pct = counts.div(row_totals.replace(0, np.nan), axis=0) * 100.0
    counts_with_total = counts.copy()
    counts_with_total["Total"] = row_totals.astype(int)
    pct_with_n = pct.copy()
    pct_with_n["n_team_games"] = row_totals.astype(int)

    meta = {
        "from_minute": int(from_minute),
        "to_minute": int(to_minute),
        "n_team_games": n_tg,
        "n_games": n_games,
        "n_series": n_series,
    }
    return counts_with_total, pct_with_n, meta


def lead_reversal_rates(
    checkpoint_df: pd.DataFrame,
    checkpoints: Sequence[int],
    *,
    min_lead_thresholds: Sequence[float] = (0.0, 1500.0),
) -> pd.DataFrame:
    """Compute share of game leads reversed between checkpoint pairs, by season."""
    cp_sorted = sorted({int(c) for c in checkpoints})
    if checkpoint_df.empty or len(cp_sorted) < 2:
        return pd.DataFrame()

    wide = checkpoint_df.pivot(
        index=[*GAME_KEY_COLS, "season"],
        columns="minute",
        values="gold_diff",
    ).reset_index()

    pairs = [
        (t1, t2)
        for i, t1 in enumerate(cp_sorted)
        for t2 in cp_sorted[i + 1 :]
        if t1 in wide.columns and t2 in wide.columns
    ]
    rows: list[dict[str, Any]] = []
    seasons_list = sorted(wide["season"].astype(str).unique().tolist()) + ["All"]

    for min_lead in min_lead_thresholds:
        lead_lbl = "Any lead (> 0g)" if min_lead == 0.0 else f"Lead > {min_lead:,.0f}g"
        for t1, t2 in pairs:
            for season in seasons_list:
                sub = wide if season == "All" else wide[wide["season"].astype(str) == season]
                valid = sub[[t1, t2, "series_id"]].dropna()
                eligible = valid[valid[t1].abs() > float(min_lead)]
                n_g = int(len(eligible))
                n_s = int(eligible["series_id"].nunique()) if n_g else 0
                n_rev = int(((eligible[t1] * eligible[t2]) < 0.0).sum()) if n_g else 0
                n_tie_t2 = int((eligible[t2] == 0.0).sum()) if n_g else 0
                pct_rev = (100.0 * n_rev / n_g) if n_g else float("nan")
                rows.append(
                    {
                        "lead_filter": lead_lbl,
                        "transition": f"{t1} -> {t2} min",
                        "from_min": t1,
                        "to_min": t2,
                        "season": season,
                        "n_games": n_g,
                        "n_series": n_s,
                        "n_reversed": n_rev,
                        "n_tied_at_target": n_tie_t2,
                        "pct_reversed": pct_rev,
                    }
                )
    return pd.DataFrame(rows)


def checkpoint_gold_correlations(
    checkpoint_df: pd.DataFrame,
    checkpoints: Sequence[int],
    *,
    measure: str = "raw",
) -> dict[str, tuple[pd.DataFrame, int]]:
    """Compute game-level Pearson correlation matrix of gold diff across checkpoints."""
    val_col = "gold_diff" if measure == "raw" else "rel_gold_diff"
    cp_sorted = sorted({int(c) for c in checkpoints})
    if checkpoint_df.empty or len(cp_sorted) < 2:
        return {}

    wide = checkpoint_df.pivot(
        index=[*GAME_KEY_COLS, "season"],
        columns="minute",
        values=val_col,
    ).reset_index()
    present = [c for c in cp_sorted if c in wide.columns]
    if len(present) < 2:
        return {}

    out: dict[str, tuple[pd.DataFrame, int]] = {}
    groups = [("All", wide)] + [
        (str(s), grp) for s, grp in wide.groupby("season", sort=True)
    ]
    for label, sub in groups:
        mat = sub[present].dropna()
        n_g = int(len(mat))
        corr = mat.corr(method="pearson") if n_g >= 2 else pd.DataFrame(np.nan, index=present, columns=present)
        corr.index = [f"Min {c}" for c in present]
        corr.columns = [f"Min {c}" for c in present]
        out[label] = (corr, n_g)
    return out


# ---------------------------------------------------------------------------
# Section 4: Series bootstrap & logistic regression (OUTCOME_BLOCKS only)
# ---------------------------------------------------------------------------


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def fit_logistic_irls(
    X: np.ndarray,
    y: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    ridge: float = 1e-8,
    max_iter: int = 35,
    tol: float = 1e-9,
) -> np.ndarray:
    """Fast weighted logistic regression via damped Newton-IRLS.

    ``X`` is expected to include an intercept column if desired. Tiny L2 ridge
    on non-intercept coefficients guarantees numerical convergence under
    quasi-separation in small bootstrap draws.
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n, p = X_arr.shape
    w_obs = np.ones(n, dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)

    beta = np.zeros(p, dtype=float)
    reg = np.full(p, float(ridge), dtype=float)
    reg[0] = 0.0  # Do not shrink intercept

    for _ in range(max_iter):
        eta = X_arr @ beta
        prob = _sigmoid(eta)
        w = w_obs * np.maximum(prob * (1.0 - prob), 1e-12)
        grad = X_arr.T @ (w_obs * (prob - y_arr)) + reg * beta
        H = (X_arr.T * w) @ X_arr + np.diag(reg + 1e-12)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        beta_new = beta - step
        if float(np.max(np.abs(step))) < tol:
            beta = beta_new
            break
        beta = beta_new
    return beta


def series_bootstrap_groups(
    series_ids: Sequence[Any],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Group row indices by distinct ``series_id`` and draw whole-series resamples.

    Returns ``(unique_series, series_row_indices, multiplicity_matrix)`` where
    ``multiplicity_matrix`` has shape ``(n_resamples, n_series)`` giving how many
    times each series was drawn in each bootstrap replicate.
    """
    s_arr = np.asarray([str(s) for s in series_ids], dtype=object)
    if s_arr.size == 0:
        raise ValueError("series_ids must not be empty")
    uniq = np.array(sorted(set(s_arr.tolist())), dtype=object)
    s_to_idx = {s: i for i, s in enumerate(uniq.tolist())}
    row_s_idx = np.fromiter((s_to_idx[s] for s in s_arr.tolist()), dtype=np.int64, count=s_arr.size)

    n_series = len(uniq)
    groups: list[np.ndarray] = [np.flatnonzero(row_s_idx == i) for i in range(n_series)]

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_series, size=(int(n_resamples), n_series))
    # Build (n_resamples, n_series) multiplicity counts
    mult = np.zeros((int(n_resamples), n_series), dtype=np.int32)
    row_grid = np.broadcast_to(np.arange(int(n_resamples))[:, None], draws.shape)
    np.add.at(mult, (row_grid, draws), 1)
    return uniq, groups, mult


def series_bootstrap_ci(
    series_ids: Sequence[Any],
    stat_fn: Callable[[np.ndarray], float],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Whole-series percentile bootstrap CI for an arbitrary row-index statistic."""
    s_arr = np.asarray([str(s) for s in series_ids], dtype=object)
    n_obs = int(s_arr.size)
    if n_obs == 0:
        return {
            "point_estimate": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_series": 0,
            "n_obs": 0,
        }

    all_idx = np.arange(n_obs, dtype=np.int64)
    point = float(stat_fn(all_idx))
    uniq, groups, mult = series_bootstrap_groups(s_arr, n_resamples=n_resamples, seed=seed)
    n_series = len(uniq)
    if n_series < 2:
        return {
            "point_estimate": point,
            "ci_low": point,
            "ci_high": point,
            "n_series": n_series,
            "n_obs": n_obs,
        }

    reps = np.empty(int(n_resamples), dtype=float)
    for r in range(int(n_resamples)):
        parts = [
            np.tile(groups[s], int(mult[r, s]))
            for s in np.flatnonzero(mult[r] > 0)
        ]
        idx_r = np.concatenate(parts)
        reps[r] = float(stat_fn(idx_r))

    finite = reps[np.isfinite(reps)]
    if finite.size == 0:
        lo, hi = float("nan"), float("nan")
    else:
        lo = float(np.quantile(finite, alpha / 2.0))
        hi = float(np.quantile(finite, 1.0 - alpha / 2.0))
    return {
        "point_estimate": point,
        "ci_low": lo,
        "ci_high": hi,
        "n_series": n_series,
        "n_obs": n_obs,
    }


def _format_band_labels(edges: Sequence[float], *, measure: str) -> list[str]:
    labels: list[str] = []
    if measure == "raw":
        labels.append(f"< {edges[0]:,.0f}")
        for lo, hi in zip(edges[:-1], edges[1:]):
            labels.append(f"[{lo:,.0f}, {hi:,.0f}]")
        labels.append(f"> {edges[-1]:,.0f}")
    else:
        labels.append(f"< {100.0 * edges[0]:.1f}%")
        for lo, hi in zip(edges[:-1], edges[1:]):
            labels.append(f"[{100.0 * lo:.1f}%, {100.0 * hi:.1f}%]")
        labels.append(f"> {100.0 * edges[-1]:.1f}%")
    return labels


def binned_win_rate_by_gold(
    outcome_checkpoint_df: pd.DataFrame,
    minute: int,
    *,
    measure: str = "raw",
    bin_edges: Sequence[float] | None = None,
    min_bin_games: int = 30,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Compute team-game binned win rates with 95% whole-series bootstrap CIs."""
    sub_g = outcome_checkpoint_df[outcome_checkpoint_df["minute"] == int(minute)]
    if sub_g.empty:
        return pd.DataFrame()

    tg = to_team_game_perspective(sub_g, include_outcome=True)
    x_col = "gold_diff" if measure == "raw" else "rel_gold_diff"
    tg = tg.dropna(subset=[x_col, "won"]).reset_index(drop=True)
    if tg.empty:
        return pd.DataFrame()

    edges = (
        tuple(float(e) for e in bin_edges)
        if bin_edges is not None
        else (DEFAULT_DEFICIT_BANDS if measure == "raw" else DEFAULT_RELATIVE_BINS)
    )
    full_edges = [-np.inf, *edges, np.inf]
    labels = _format_band_labels(edges, measure=measure)
    n_bins = len(labels)

    x_vals = tg[x_col].to_numpy(dtype=float)
    y_vals = tg["won"].to_numpy(dtype=float)
    # Assign each observation to a bin index 0 .. n_bins-1
    bin_idx = np.digitize(x_vals, edges, right=False)
    # Make symmetric boundary inclusion clean: negative edges open on right, positive closed on right
    # so [-500, +500] includes both -500 and +500 cleanly!
    bin_idx = np.where(x_vals == edges[0], 1, bin_idx)
    for k, edge in enumerate(edges):
        if edge > 0.0:
            bin_idx = np.where(x_vals == edge, k, bin_idx)

    uniq, groups, mult = series_bootstrap_groups(
        tg["series_id"].to_numpy(), n_resamples=n_resamples, seed=seed
    )
    n_series_total = len(uniq)
    # Series-by-bin win sums and team-game counts for exact vectorized cluster bootstrap
    W_sb = np.zeros((n_series_total, n_bins), dtype=float)
    N_sb = np.zeros((n_series_total, n_bins), dtype=float)
    for s_i, idx in enumerate(groups):
        b_s = bin_idx[idx]
        y_s = y_vals[idx]
        for b in range(n_bins):
            m = b_s == b
            if np.any(m):
                N_sb[s_i, b] = float(np.sum(m))
                W_sb[s_i, b] = float(np.sum(y_s[m]))

    boot_W = mult @ W_sb  # (n_resamples, n_bins)
    boot_N = mult @ N_sb
    with np.errstate(divide="ignore", invalid="ignore"):
        boot_rates = np.where(boot_N > 0.0, boot_W / boot_N, np.nan)

    rows: list[dict[str, Any]] = []
    for b in range(n_bins):
        m = bin_idx == b
        n_tg = int(np.sum(m))
        sub_b = tg.loc[m]
        n_games = int(sub_b[list(GAME_KEY_COLS)].drop_duplicates().shape[0]) if n_tg else 0
        n_ser = int(sub_b["series_id"].nunique()) if n_tg else 0
        mean_x = float(np.mean(x_vals[m])) if n_tg else float("nan")
        rate = float(np.mean(y_vals[m])) if n_tg else float("nan")
        if n_tg > 0 and n_series_total >= 2:
            valid_r = boot_rates[:, b]
            valid_r = valid_r[np.isfinite(valid_r)]
            ci_lo = float(np.quantile(valid_r, 0.025)) if valid_r.size else float("nan")
            ci_hi = float(np.quantile(valid_r, 0.975)) if valid_r.size else float("nan")
        else:
            ci_lo, ci_hi = rate, rate

        rows.append(
            {
                "minute": int(minute),
                "bin_index": b,
                "band": labels[b],
                "band_lower": full_edges[b],
                "band_upper": full_edges[b + 1],
                "is_deficit": bool(full_edges[b + 1] <= 0.0),
                "n_team_games": n_tg,
                "n_games": n_games,
                "n_series": n_ser,
                "mean_x": mean_x,
                "win_rate": rate,
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "hidden": bool(n_tg < int(min_bin_games)),
            }
        )
    return pd.DataFrame(rows)


def _scale_gold_feature(values: np.ndarray, measure: str) -> tuple[np.ndarray, str]:
    if measure == "raw":
        return values / 1000.0, "per +1,000 gold"
    return values * 100.0, "per +1% of total gold"


def fit_conditional_win_slopes(
    outcome_checkpoint_df: pd.DataFrame,
    checkpoints: Sequence[int],
    *,
    measure: str = "raw",
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, dict[int, dict[str, Any]]]:
    """Fit team-game logistic win curves with and without A5 M4 team-strength control.

    Uses exact whole-series bootstrap (weighted IRLS per replicate) for 95% CIs.
    """
    x_col = "gold_diff" if measure == "raw" else "rel_gold_diff"
    rows: list[dict[str, Any]] = []
    curve_fits: dict[int, dict[str, Any]] = {}

    for cp in sorted({int(c) for c in checkpoints}):
        sub_g = outcome_checkpoint_df[outcome_checkpoint_df["minute"] == cp]
        if sub_g.empty:
            continue
        tg = to_team_game_perspective(sub_g, include_outcome=True)
        tg = tg.dropna(subset=[x_col, "won"]).reset_index(drop=True)
        if tg.empty or tg["won"].nunique() < 2:
            continue

        x_raw = tg[x_col].to_numpy(dtype=float)
        x_scaled, unit_lbl = _scale_gold_feature(x_raw, measure)
        y = tg["won"].to_numpy(dtype=float)

        has_elo = (
            "team_strength_diff" in tg.columns
            and tg["team_strength_diff"].notna().all()
            and float(np.std(tg["team_strength_diff"].to_numpy(dtype=float))) > 1e-12
        )
        elo_scaled = (
            tg["team_strength_diff"].to_numpy(dtype=float) / 100.0
            if has_elo
            else np.zeros_like(x_scaled)
        )

        X_unctrl = np.column_stack([np.ones_like(x_scaled), x_scaled])
        beta_u = fit_logistic_irls(X_unctrl, y)
        p_u = _sigmoid(X_unctrl @ beta_u)
        ll_u = float(np.mean(per_game_log_loss(y, p_u)))

        if has_elo:
            X_ctrl = np.column_stack([np.ones_like(x_scaled), x_scaled, elo_scaled])
            beta_c = fit_logistic_irls(X_ctrl, y)
            p_c = _sigmoid(X_ctrl @ beta_c)
            ll_c = float(np.mean(per_game_log_loss(y, p_c)))
        else:
            beta_c = np.array([float("nan"), float("nan"), float("nan")])
            ll_c = float("nan")

        uniq, groups, mult = series_bootstrap_groups(
            tg["series_id"].to_numpy(), n_resamples=n_resamples, seed=seed
        )
        n_series = len(uniq)
        n_tg = int(len(tg))
        n_games = int(tg[list(GAME_KEY_COLS)].drop_duplicates().shape[0])

        # Pre-map row -> series index so per-draw row weights are a fast index lookup
        row_s_idx = np.empty(n_tg, dtype=np.int64)
        for s_i, idx in enumerate(groups):
            row_s_idx[idx] = s_i

        if n_series >= 2:
            b_u_reps = np.empty(int(n_resamples), dtype=float)
            b_c_reps = np.full(int(n_resamples), np.nan, dtype=float)
            b_elo_reps = np.full(int(n_resamples), np.nan, dtype=float)
            att_reps = np.full(int(n_resamples), np.nan, dtype=float)

            for r in range(int(n_resamples)):
                w_r = mult[r, row_s_idx].astype(float)
                bu_r = fit_logistic_irls(X_unctrl, y, sample_weight=w_r)
                b_u_reps[r] = bu_r[1]
                if has_elo:
                    bc_r = fit_logistic_irls(X_ctrl, y, sample_weight=w_r)
                    b_c_reps[r] = bc_r[1]
                    b_elo_reps[r] = bc_r[2]
                    att_reps[r] = bc_r[1] - bu_r[1]

            u_lo, u_hi = float(np.quantile(b_u_reps, 0.025)), float(np.quantile(b_u_reps, 0.975))
            if has_elo:
                c_lo, c_hi = float(np.quantile(b_c_reps, 0.025)), float(np.quantile(b_c_reps, 0.975))
                elo_lo, elo_hi = float(np.quantile(b_elo_reps, 0.025)), float(np.quantile(b_elo_reps, 0.975))
                att_lo, att_hi = float(np.quantile(att_reps, 0.025)), float(np.quantile(att_reps, 0.975))
            else:
                c_lo = c_hi = elo_lo = elo_hi = att_lo = att_hi = float("nan")
        else:
            u_lo = u_hi = float(beta_u[1])
            c_lo = c_hi = float(beta_c[1])
            elo_lo = elo_hi = float(beta_c[2])
            att_lo = att_hi = float(beta_c[1] - beta_u[1]) if has_elo else float("nan")

        attenuation = float(beta_c[1] - beta_u[1]) if has_elo else float("nan")
        attenuation_pct = (
            100.0 * attenuation / float(beta_u[1])
            if (has_elo and abs(float(beta_u[1])) > 1e-12)
            else float("nan")
        )

        rows.append(
            {
                "minute": cp,
                "measure": measure,
                "slope_unit": unit_lbl,
                "n_games": n_games,
                "n_team_games": n_tg,
                "n_series": n_series,
                "slope_uncontrolled": float(beta_u[1]),
                "uncontrolled_ci_low": u_lo,
                "uncontrolled_ci_high": u_hi,
                "slope_controlled": float(beta_c[1]),
                "controlled_ci_low": c_lo,
                "controlled_ci_high": c_hi,
                "slope_change": attenuation,
                "slope_change_ci_low": att_lo,
                "slope_change_ci_high": att_hi,
                "slope_change_pct": attenuation_pct,
                "elo_slope_per_100": float(beta_c[2]),
                "elo_ci_low": elo_lo,
                "elo_ci_high": elo_hi,
                "logloss_uncontrolled": ll_u,
                "logloss_controlled": ll_c,
            }
        )
        curve_fits[cp] = {
            "intercept": float(beta_u[0]),
            "slope_scaled": float(beta_u[1]),
            "slope_ci_low": u_lo,
            "slope_ci_high": u_hi,
            "measure": measure,
            "slope_unit": unit_lbl,
            "x_min": float(np.quantile(x_raw, 0.01)),
            "x_max": float(np.quantile(x_raw, 0.99)),
        }

    return pd.DataFrame(rows), curve_fits


def comeback_rates_by_deficit_band(
    outcome_checkpoint_df: pd.DataFrame,
    checkpoints: Sequence[int],
    *,
    deficit_bands: Sequence[float] = DEFAULT_DEFICIT_BANDS,
    min_bin_games: int = 30,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Compute comeback win rates across ``deficit_bands`` (gold) per checkpoint."""
    frames = [
        binned_win_rate_by_gold(
            outcome_checkpoint_df,
            cp,
            measure="raw",
            bin_edges=deficit_bands,
            min_bin_games=min_bin_games,
            n_resamples=n_resamples,
            seed=seed,
        )
        for cp in sorted({int(c) for c in checkpoints})
    ]
    non_empty = [f for f in frames if not f.empty]
    return pd.concat(non_empty, ignore_index=True) if non_empty else pd.DataFrame()


def compare_raw_vs_relative_logloss(
    outcome_checkpoint_df: pd.DataFrame,
    checkpoints: Sequence[int],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Descriptive in-sample logistic log-loss comparison: raw vs relative gold diff.

    No model selection is performed here (that belongs to A2b out-of-fold).
    """
    rows: list[dict[str, Any]] = []
    for cp in sorted({int(c) for c in checkpoints}):
        sub_g = outcome_checkpoint_df[outcome_checkpoint_df["minute"] == cp].dropna(
            subset=["gold_diff", "rel_gold_diff", "blue_won"]
        )
        if sub_g.empty:
            continue
        tg = to_team_game_perspective(sub_g, include_outcome=True)
        y_tg = tg["won"].to_numpy(dtype=float)
        x_raw = tg["gold_diff"].to_numpy(dtype=float) / 1000.0
        x_rel = tg["rel_gold_diff"].to_numpy(dtype=float) * 100.0
        has_elo = (
            "team_strength_diff" in tg.columns
            and tg["team_strength_diff"].notna().all()
            and float(np.std(tg["team_strength_diff"].to_numpy(dtype=float))) > 1e-12
        )
        elo = tg["team_strength_diff"].to_numpy(dtype=float) / 100.0 if has_elo else np.zeros_like(x_raw)

        for spec_name, use_elo in (("State only", False), ("State + M4 team strength", True)):
            if use_elo and not has_elo:
                continue
            X_r = np.column_stack([np.ones_like(x_raw), x_raw, elo]) if use_elo else np.column_stack([np.ones_like(x_raw), x_raw])
            X_l = np.column_stack([np.ones_like(x_rel), x_rel, elo]) if use_elo else np.column_stack([np.ones_like(x_rel), x_rel])
            p_raw = _sigmoid(X_r @ fit_logistic_irls(X_r, y_tg))
            p_rel = _sigmoid(X_l @ fit_logistic_irls(X_l, y_tg))

            # Average the two symmetric team-game rows per game to get exact game-level loss
            tg_eval = tg[list(GAME_KEY_COLS)].copy()
            tg_eval["ll_raw"] = per_game_log_loss(y_tg, p_raw)
            tg_eval["ll_rel"] = per_game_log_loss(y_tg, p_rel)
            tg_eval["brier_raw"] = per_game_brier_score(y_tg, p_raw)
            tg_eval["brier_rel"] = per_game_brier_score(y_tg, p_rel)
            game_eval = tg_eval.groupby(list(GAME_KEY_COLS), as_index=False).agg(
                ll_raw=("ll_raw", "mean"),
                ll_rel=("ll_rel", "mean"),
                brier_raw=("brier_raw", "mean"),
                brier_rel=("brier_rel", "mean"),
            )
            boot = paired_series_bootstrap(
                game_eval["series_id"],
                game_eval["ll_rel"],
                game_eval["ll_raw"],
                n_resamples=n_resamples,
                seed=seed,
            )
            rows.append(
                {
                    "minute": cp,
                    "specification": spec_name,
                    "n_games": int(len(game_eval)),
                    "n_series": int(game_eval["series_id"].nunique()),
                    "logloss_raw": float(game_eval["ll_raw"].mean()),
                    "logloss_relative": float(game_eval["ll_rel"].mean()),
                    "diff_rel_minus_raw": float(boot["point_estimate"]),
                    "diff_ci_low": float(boot["ci_low"]),
                    "diff_ci_high": float(boot["ci_high"]),
                    "brier_raw": float(game_eval["brier_raw"].mean()),
                    "brier_relative": float(game_eval["brier_rel"].mean()),
                }
            )
    return pd.DataFrame(rows)


def slopes_by_subgroup(
    outcome_checkpoint_df: pd.DataFrame,
    checkpoints: Sequence[int],
    *,
    group_col: str = "league_group",
    measure: str = "raw",
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Estimate conditional win slopes separately by ``group_col`` (league or season)."""
    if outcome_checkpoint_df.empty or group_col not in outcome_checkpoint_df.columns:
        return pd.DataFrame()
    frames = []
    for grp_val, sub in outcome_checkpoint_df.groupby(group_col, sort=True):
        s_df, _ = fit_conditional_win_slopes(
            sub, checkpoints, measure=measure, n_resamples=n_resamples, seed=seed
        )
        if not s_df.empty:
            s_df.insert(0, group_col, str(grp_val))
            frames.append(s_df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# Section 5: Other early-state variables without outcomes (blocks 1–9)
# ---------------------------------------------------------------------------


def state_variable_correlations(
    checkpoint_df: pd.DataFrame,
    *,
    checkpoints: Sequence[int] = (10, 15, 20),
) -> tuple[dict[int, pd.DataFrame], dict[int, int], pd.DataFrame, pd.DataFrame]:
    """Compute correlations among early-state diffs (no outcomes) at 10, 15, 20 min."""
    avail_cols = [(col, lbl) for col, lbl in STATE_CORR_COLUMNS if col in checkpoint_df.columns]
    col_names = [c for c, _ in avail_cols]
    col_labels = {c: lbl for c, lbl in avail_cols}

    corr_matrices: dict[int, pd.DataFrame] = {}
    n_by_cp: dict[int, int] = {}
    season_rows: list[dict[str, Any]] = []
    kill_sens_rows: list[dict[str, Any]] = []

    for cp in sorted({int(c) for c in checkpoints}):
        sub = checkpoint_df[checkpoint_df["minute"] == cp]
        if sub.empty:
            continue
        mat = sub[col_names].dropna()
        n_by_cp[cp] = int(len(mat))
        corr = mat.corr(method="pearson").rename(index=col_labels, columns=col_labels)
        corr_matrices[cp] = corr

        # Correlation with gold_diff and rel_gold_diff by season and pooled
        for season_lbl, s_df in [("All", sub)] + [
            (str(s), g) for s, g in sub.groupby("season", sort=True)
        ]:
            s_mat = s_df[col_names].dropna()
            n_g = int(len(s_mat))
            if n_g < 3:
                continue
            s_corr = s_mat.corr(method="pearson")
            for col, lbl in avail_cols:
                if col == "gold_diff":
                    continue
                season_rows.append(
                    {
                        "minute": cp,
                        "season": season_lbl,
                        "variable": lbl,
                        "n_games": n_g,
                        "corr_with_raw_gold": float(s_corr.loc["gold_diff", col]),
                        "corr_with_rel_gold": float(s_corr.loc["rel_gold_diff", col])
                        if "rel_gold_diff" in s_corr.index
                        else float("nan"),
                        "caveat": KILL_DISAGREEMENT_NOTE if col == "kills_diff" else "",
                    }
                )

        # Sensitivity check for kill-disagreement games
        if "kills_diff" in sub.columns and "kill_totals_disagree" in sub.columns:
            all_valid = sub[["gold_diff", "kills_diff", "kill_totals_disagree"]].dropna()
            clean = all_valid[~all_valid["kill_totals_disagree"].astype(bool)]
            n_mis = int(all_valid["kill_totals_disagree"].astype(bool).sum())
            r_all = (
                float(all_valid["gold_diff"].corr(all_valid["kills_diff"]))
                if len(all_valid) >= 3
                else float("nan")
            )
            r_clean = (
                float(clean["gold_diff"].corr(clean["kills_diff"]))
                if len(clean) >= 3
                else float("nan")
            )
            kill_sens_rows.append(
                {
                    "minute": cp,
                    "n_all_games": int(len(all_valid)),
                    "n_kill_disagreement": n_mis,
                    "n_clean_games": int(len(clean)),
                    "corr_gold_kills_all": r_all,
                    "corr_gold_kills_clean": r_clean,
                    "diff_clean_minus_all": r_clean - r_all,
                }
            )

    return corr_matrices, n_by_cp, pd.DataFrame(season_rows), pd.DataFrame(kill_sens_rows)


# ---------------------------------------------------------------------------
# Section 6: Where the data has support (blocks 1–9, no outcomes)
# ---------------------------------------------------------------------------


def support_by_deficit_bands(
    checkpoint_df: pd.DataFrame,
    *,
    deficit_bands: Sequence[float] = DEFAULT_DEFICIT_BANDS,
    min_bin_games: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Count team-games per gold band and identify the supported gold range by season."""
    if checkpoint_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    edges = tuple(float(e) for e in deficit_bands)
    full_edges = [-np.inf, *edges, np.inf]
    labels = _format_band_labels(edges, measure="raw")
    n_bins = len(labels)

    tg = to_team_game_perspective(checkpoint_df, include_outcome=False)
    band_rows: list[dict[str, Any]] = []
    range_rows: list[dict[str, Any]] = []

    for minute, m_grp in tg.groupby("minute", sort=True):
        groups = [(str(s), g) for s, g in m_grp.groupby("season", sort=True)] + [("All", m_grp)]
        for season_lbl, sub in groups:
            x_vals = sub["gold_diff"].dropna().to_numpy(dtype=float)
            n_tg_total = int(x_vals.size)
            n_games_total = int(sub[list(GAME_KEY_COLS)].drop_duplicates().shape[0])
            bin_idx = np.digitize(x_vals, edges, right=False)
            bin_idx = np.where(x_vals == edges[0], 1, bin_idx)
            for k, edge in enumerate(edges):
                if edge > 0.0:
                    bin_idx = np.where(x_vals == edge, k, bin_idx)

            supported_indices: list[int] = []
            for b in range(n_bins):
                m = bin_idx == b
                n_tg = int(np.sum(m))
                sub_b = sub.loc[m]
                n_g = int(sub_b[list(GAME_KEY_COLS)].drop_duplicates().shape[0]) if n_tg else 0
                n_ser = int(sub_b["series_id"].nunique()) if n_tg else 0
                is_sup = n_tg >= int(min_bin_games)
                if is_sup:
                    supported_indices.append(b)
                band_rows.append(
                    {
                        "minute": int(minute),
                        "season": season_lbl,
                        "bin_index": b,
                        "band": labels[b],
                        "band_lower": full_edges[b],
                        "band_upper": full_edges[b + 1],
                        "n_team_games": n_tg,
                        "n_games": n_g,
                        "n_series": n_ser,
                        "pct_team_games": (100.0 * n_tg / n_tg_total) if n_tg_total else float("nan"),
                        "supported": is_sup,
                    }
                )

            if supported_indices:
                lo_idx = min(supported_indices)
                hi_idx = max(supported_indices)
                # Finite supported band range (or -inf/+inf if outer tail bin meets threshold)
                sup_lo = full_edges[lo_idx]
                sup_hi = full_edges[hi_idx + 1]
                sup_mask = np.isin(bin_idx, supported_indices)
                emp_min = float(np.min(x_vals[sup_mask]))
                emp_max = float(np.max(x_vals[sup_mask]))
                deepest_deficit_band = labels[lo_idx]
            else:
                sup_lo = sup_hi = emp_min = emp_max = float("nan")
                deepest_deficit_band = "none"

            range_rows.append(
                {
                    "minute": int(minute),
                    "season": season_lbl,
                    "n_games": n_games_total,
                    "n_team_games": n_tg_total,
                    "min_bin_games": int(min_bin_games),
                    "n_supported_bands": len(supported_indices),
                    "n_total_bands": n_bins,
                    "supported_band_lower": sup_lo,
                    "supported_band_upper": sup_hi,
                    "deepest_supported_deficit_band": deepest_deficit_band,
                    "empirical_min_in_supported": emp_min,
                    "empirical_max_in_supported": emp_max,
                    "q05_gold": float(np.quantile(x_vals, 0.05)) if n_tg_total else float("nan"),
                    "q95_gold": float(np.quantile(x_vals, 0.95)) if n_tg_total else float("nan"),
                }
            )

    return pd.DataFrame(band_rows), pd.DataFrame(range_rows)


def tail_support_at_thresholds(
    checkpoint_df: pd.DataFrame,
    *,
    thresholds: Sequence[float] = (-500, -1000, -1500, -2000, -2500, -3000, -3500, -4000, -5000),
    min_bin_games: int = 30,
) -> pd.DataFrame:
    """Count team-games at or below candidate deficit thresholds ``k`` by season."""
    if checkpoint_df.empty:
        return pd.DataFrame()
    tg = to_team_game_perspective(checkpoint_df, include_outcome=False)
    rows: list[dict[str, Any]] = []
    for minute, m_grp in tg.groupby("minute", sort=True):
        groups = [(str(s), g) for s, g in m_grp.groupby("season", sort=True)] + [("All", m_grp)]
        for season_lbl, sub in groups:
            x = sub["gold_diff"].dropna().to_numpy(dtype=float)
            n_tot = int(x.size)
            for k in thresholds:
                n_le = int(np.sum(x <= float(k)))
                rows.append(
                    {
                        "minute": int(minute),
                        "season": season_lbl,
                        "threshold_k_gold": float(k),
                        "n_team_games_le_k": n_le,
                        "n_team_games_total": n_tot,
                        "pct_team_games": (100.0 * n_le / n_tot) if n_tot else float("nan"),
                        "meets_min_bin_games": bool(n_le >= int(min_bin_games)),
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting helpers (return (fig, axes); never call plt.show())
# ---------------------------------------------------------------------------


def plot_gold_distributions_raw_vs_relative(
    checkpoint_df: pd.DataFrame,
    checkpoints: Sequence[int],
    *,
    subtitle: str,
    title: str = "Early-game gold difference distributions: raw vs. relative",
) -> tuple[plt.Figure, Any]:
    """Side-by-side histograms of raw and relative gold differences per checkpoint."""
    cps = [int(c) for c in checkpoints if int(c) in set(checkpoint_df["minute"].unique())]
    if checkpoint_df.empty or not cps:
        return _empty_figure(title, subtitle, EMPTY_SELECTION_MESSAGE)

    n_rows = len(cps)
    fig, axes = plt.subplots(n_rows, 2, figsize=(12.2, 3.0 * n_rows), squeeze=False)
    seasons = sorted(checkpoint_df["season"].astype(str).unique())

    for r_idx, cp in enumerate(cps):
        sub = checkpoint_df[checkpoint_df["minute"] == cp]
        for c_idx, (col, scale, xlabel) in enumerate(
            [
                ("gold_diff", 1.0, "Blue minus Red gold (gold)"),
                ("rel_gold_diff", 100.0, "Relative gold difference (% of total gold)"),
            ]
        ):
            ax = axes[r_idx, c_idx]
            all_vals = sub[col].dropna().to_numpy(dtype=float) * scale
            lo, hi = np.quantile(all_vals, [0.005, 0.995])
            lim = max(abs(lo), abs(hi), 1.0)
            bins = np.linspace(-lim, lim, 31)

            ann_lines = []
            for s in seasons:
                sv = sub.loc[sub["season"].astype(str) == s, col].dropna().to_numpy(dtype=float) * scale
                if sv.size == 0:
                    continue
                color = SEASON_COLORS.get(s, "#444444")
                ax.hist(
                    sv,
                    bins=bins,
                    density=True,
                    alpha=0.38,
                    color=color,
                    edgecolor=color,
                    linewidth=0.8,
                    label=f"{s} (n={sv.size:,})",
                )
                sd = float(np.std(sv, ddof=1)) if sv.size > 1 else float("nan")
                ek = float(stats.kurtosis(sv, fisher=True, bias=False)) if sv.size >= 4 else float("nan")
                unit = "g" if col == "gold_diff" else "%"
                fmt = f"{sd:,.0f}{unit}" if col == "gold_diff" else f"{sd:.2f}{unit}"
                ann_lines.append(f"{s}: SD={fmt}, kurt={ek:+.2f}")

            ax.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9, alpha=0.7)
            ax.set_title(
                f"Minute {cp} — {'Raw gold diff' if c_idx == 0 else 'Relative gold diff'}",
                loc="left",
                fontsize=10,
            )
            ax.set_xlabel(xlabel, fontsize=9)
            ax.set_ylabel("Density", fontsize=9)
            ax.grid(alpha=0.25, linestyle="--")
            ax.legend(fontsize=8, loc="upper left")
            ax.text(
                0.98,
                0.95,
                "\n".join(ann_lines),
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
            )

    fig.suptitle(f"{title}\n{subtitle}", x=0.02, ha="left", fontsize=11.5, y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return fig, axes


def plot_qq_normal_vs_student_t(
    checkpoint_df: pd.DataFrame,
    checkpoints: Sequence[int],
    *,
    subtitle: str,
    title: str = "Tail shape: QQ plots against Normal vs. fitted Student-t (raw and relative)",
) -> tuple[plt.Figure, Any]:
    """QQ plots (empirical vs Normal, with MLE Student-t curve) for raw and relative."""
    cps = [int(c) for c in checkpoints if int(c) in set(checkpoint_df["minute"].unique())]
    if checkpoint_df.empty or not cps:
        return _empty_figure(title, subtitle, EMPTY_SELECTION_MESSAGE)

    n_rows = len(cps)
    fig, axes = plt.subplots(n_rows, 2, figsize=(11.8, 3.1 * n_rows), squeeze=False)

    for r_idx, cp in enumerate(cps):
        sub = checkpoint_df[checkpoint_df["minute"] == cp]
        for c_idx, (col, scale, ylabel) in enumerate(
            [
                ("gold_diff", 1.0, "Empirical gold diff (gold)"),
                ("rel_gold_diff", 100.0, "Empirical rel. gold diff (%)"),
            ]
        ):
            ax = axes[r_idx, c_idx]
            vals = sub[col].dropna().to_numpy(dtype=float) * scale
            qq = qq_normal_vs_student_t(vals)
            if qq["n"] < 5:
                ax.text(0.5, 0.5, "Too few games", ha="center", va="center")
                continue

            ax.scatter(qq["norm_q"], qq["emp_q"], s=11, alpha=0.55, color="#1f77b4", label="Empirical")
            ax.plot(qq["norm_q"], qq["norm_line"], "--", color="#222222", linewidth=1.3, label="Normal fit")
            if np.all(np.isfinite(qq["t_line"])):
                ax.plot(
                    qq["norm_q"],
                    qq["t_line"],
                    "-",
                    color="#d62728",
                    linewidth=1.6,
                    label=f"Student-t fit (df={qq['t_df']:.1f})",
                )
            ax.set_title(
                f"Minute {cp} — {'Raw' if c_idx == 0 else 'Relative'} (n={qq['n']:,} games)",
                loc="left",
                fontsize=10,
            )
            ax.set_xlabel("Standard Normal theoretical quantile", fontsize=8.5)
            ax.set_ylabel(ylabel, fontsize=8.5)
            ax.grid(alpha=0.25, linestyle="--")
            ax.legend(fontsize=8, loc="upper left")
            ax.text(
                0.98,
                0.06,
                f"Excess kurt = {qq['excess_kurtosis']:+.2f}\nΔAIC (Norm − t) = {qq['delta_aic_normal_minus_t']:+.1f}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
            )

    fig.suptitle(f"{title}\n{subtitle}", x=0.02, ha="left", fontsize=11.5, y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return fig, axes


def plot_game_tempo_by_season(
    tempo_by_minute: pd.DataFrame,
    *,
    subtitle: str,
    title: str = "Game tempo: combined two-team gold per minute by season",
) -> tuple[plt.Figure, Any]:
    """Plot cumulative and incremental two-team gold per minute (minutes 1–20)."""
    if tempo_by_minute.empty:
        return _empty_figure(title, subtitle, EMPTY_SELECTION_MESSAGE)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
    seasons = sorted(tempo_by_minute["season"].astype(str).unique())

    for s in seasons:
        sub = tempo_by_minute[tempo_by_minute["season"].astype(str) == s].sort_values("minute")
        color = SEASON_COLORS.get(s, "#333333")
        n_max = int(sub["n_games"].max())
        axes[0].plot(
            sub["minute"],
            sub["mean_gold_per_min"],
            "-o",
            markersize=3.5,
            color=color,
            linewidth=1.8,
            label=f"{s} (n={n_max:,} games)",
        )
        axes[0].fill_between(
            sub["minute"],
            sub["q25_gold_per_min"],
            sub["q75_gold_per_min"],
            color=color,
            alpha=0.16,
        )
        inc = sub.dropna(subset=["mean_incremental_gpm"])
        axes[1].plot(
            inc["minute"],
            inc["mean_incremental_gpm"],
            "-o",
            markersize=3.5,
            color=color,
            linewidth=1.8,
            label=f"{s} (n={n_max:,} games)",
        )

    axes[0].set_title("Cumulative total gold / minute (mean & IQR)", loc="left", fontsize=10)
    axes[0].set_xlabel("In-game minute")
    axes[0].set_ylabel("Combined gold / minute")
    axes[0].grid(alpha=0.3, linestyle="--")
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Incremental combined gold earned in minute t", loc="left", fontsize=10)
    axes[1].set_xlabel("In-game minute")
    axes[1].set_ylabel("Gold earned in minute t (both teams)")
    axes[1].grid(alpha=0.3, linestyle="--")
    axes[1].legend(fontsize=8.5)

    fig.suptitle(f"{title}\n{subtitle}", x=0.02, ha="left", fontsize=11.5, y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    return fig, axes


def plot_leader_fan_chart(
    fan_df: pd.DataFrame,
    *,
    anchor_minute: int = 15,
    measure: str = "raw",
    subtitle: str,
    title: str | None = None,
) -> tuple[plt.Figure, Any]:
    """Fan chart of minutes 1..20 from the minute-15 leader's perspective."""
    chart_title = title or f"Gold trajectory from the minute-{anchor_minute} leader's perspective"
    if fan_df.empty:
        return _empty_figure(chart_title, subtitle, EMPTY_SELECTION_MESSAGE)

    seasons = [s for s in sorted(fan_df["season"].unique()) if s != "All"]
    panels = seasons if seasons else ["All"]
    scale = 1.0 if measure == "raw" else 100.0
    ylabel = (
        f"Gold diff of min-{anchor_minute} leader (gold)"
        if measure == "raw"
        else f"Relative gold diff of min-{anchor_minute} leader (% of total gold)"
    )

    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.3), sharey=True, squeeze=False)
    for idx, s in enumerate(panels):
        ax = axes[0, idx]
        sub = fan_df[fan_df["season"] == s].sort_values("minute")
        color = SEASON_COLORS.get(s, "#1f77b4")
        n_g = int(sub["n_games"].max())
        ax.fill_between(sub["minute"], sub["q10"] * scale, sub["q90"] * scale, color=color, alpha=0.16, label="10th–90th pct")
        ax.fill_between(sub["minute"], sub["q25"] * scale, sub["q75"] * scale, color=color, alpha=0.32, label="25th–75th pct")
        ax.plot(sub["minute"], sub["q50"] * scale, "-", color=color, linewidth=2.2, label="Median")
        ax.axhline(0.0, color="#222222", linestyle="--", linewidth=1.0)
        ax.axvline(anchor_minute, color="#666666", linestyle=":", linewidth=1.2, label=f"Min {anchor_minute} anchor")
        ax.set_title(f"Season {s} (n = {n_g:,} non-tied games)", loc="left", fontsize=10)
        ax.set_xlabel("In-game minute")
        if idx == 0:
            ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(fontsize=8, loc="upper left")

    fig.suptitle(f"{chart_title}\n{subtitle}", x=0.02, ha="left", fontsize=11.5, y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    return fig, axes


def plot_transition_heatmaps(
    transitions: Sequence[tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]],
    *,
    subtitle: str,
    title: str = "Gold-band transition probabilities (row %, with team-game counts)",
) -> tuple[plt.Figure, Any]:
    """Plot side-by-side 3×3 transition heatmaps (e.g. 10→15 and 15→20)."""
    valid = [t for t in transitions if t[2].get("n_team_games", 0) > 0]
    if not valid:
        return _empty_figure(title, subtitle, EMPTY_SELECTION_MESSAGE)

    fig, axes = plt.subplots(1, len(valid), figsize=(5.8 * len(valid), 4.2), squeeze=False)
    for idx, (counts_df, pct_df, meta) in enumerate(valid):
        ax = axes[0, idx]
        band_cols = [c for c in pct_df.columns if c != "n_team_games"]
        mat = pct_df[band_cols].to_numpy(dtype=float)
        cnt = counts_df[band_cols].to_numpy(dtype=int)
        im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")
        ax.set_xticks(range(len(band_cols)))
        ax.set_xticklabels(band_cols, rotation=18, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(pct_df.index)))
        ax.set_yticklabels(list(pct_df.index), fontsize=8.5)
        ax.set_xlabel(f"Minute {meta['to_minute']} band", fontsize=9)
        ax.set_ylabel(f"Minute {meta['from_minute']} band", fontsize=9)
        ax.set_title(
            f"{meta['from_minute']} → {meta['to_minute']} min (n = {meta['n_team_games']:,} team-games / {meta['n_games']:,} games)",
            loc="left",
            fontsize=9.8,
        )
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt = f"{val:.1f}%\n(n={cnt[i, j]:,})" if np.isfinite(val) else f"—\n(n={cnt[i, j]:,})"
                text_color = "white" if (np.isfinite(val) and val >= 55.0) else "#111111"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8.5, color=text_color)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row %")

    fig.suptitle(f"{title}\n{subtitle}", x=0.02, ha="left", fontsize=11.5, y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    return fig, axes


def plot_checkpoint_correlation_heatmaps(
    corr_by_group: Mapping[str, tuple[pd.DataFrame, int]],
    *,
    measure: str = "raw",
    subtitle: str,
    title: str | None = None,
) -> tuple[plt.Figure, Any]:
    """Plot correlation heatmaps of gold difference across checkpoints."""
    chart_title = title or f"Correlation of {measure} gold difference across checkpoints"
    if not corr_by_group:
        return _empty_figure(chart_title, subtitle, EMPTY_SELECTION_MESSAGE)

    items = list(corr_by_group.items())
    fig, axes = plt.subplots(1, len(items), figsize=(4.3 * len(items), 3.9), squeeze=False)
    for idx, (label, (corr, n_g)) in enumerate(items):
        ax = axes[0, idx]
        mat = corr.to_numpy(dtype=float)
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="equal")
        ax.set_xticks(range(len(corr.columns)))
        ax.set_xticklabels(list(corr.columns), fontsize=8.5)
        ax.set_yticks(range(len(corr.index)))
        ax.set_yticklabels(list(corr.index), fontsize=8.5)
        ax.set_title(f"{label} (n = {n_g:,} games)", loc="left", fontsize=10)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt = f"{val:.2f}" if np.isfinite(val) else "—"
                color = "white" if (np.isfinite(val) and val >= 0.65) else "#111111"
                ax.text(j, i, txt, ha="center", va="center", fontsize=9, color=color)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"{chart_title}\n{subtitle}", x=0.02, ha="left", fontsize=11.5, y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    return fig, axes


def plot_binned_win_rate_with_logistic(
    binned_by_cp: Mapping[int, pd.DataFrame],
    curve_fits: Mapping[int, dict[str, Any]],
    *,
    measure: str = "raw",
    min_bin_games: int = 30,
    subtitle: str,
    title: str | None = None,
) -> tuple[plt.Figure, Any]:
    """Plot binned win rate with 95% series-bootstrap CIs and logistic curve overlay."""
    chart_title = title or f"Win rate given {measure} gold difference (team-game perspective)"
    cps = [cp for cp in sorted(binned_by_cp) if not binned_by_cp[cp].empty]
    if not cps:
        return _empty_figure(chart_title, subtitle, EMPTY_SELECTION_MESSAGE)

    n_cols = 2 if len(cps) > 1 else 1
    n_rows = math.ceil(len(cps) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.3 * n_cols, 4.1 * n_rows), squeeze=False)
    scale = 1.0 if measure == "raw" else 100.0
    xlabel = "Team gold difference (gold)" if measure == "raw" else "Team relative gold difference (% of total gold)"

    for idx, cp in enumerate(cps):
        ax = axes[idx // n_cols, idx % n_cols]
        bdf = binned_by_cp[cp]
        shown = bdf[~bdf["hidden"]].copy()
        n_hidden = int(bdf["hidden"].sum())

        if not shown.empty:
            xs = shown["mean_x"].to_numpy(dtype=float) * scale
            ys = shown["win_rate"].to_numpy(dtype=float)
            yerr_lo = np.maximum(0.0, ys - shown["ci_low"].to_numpy(dtype=float))
            yerr_hi = np.maximum(0.0, shown["ci_high"].to_numpy(dtype=float) - ys)
            ax.errorbar(
                xs,
                ys,
                yerr=[yerr_lo, yerr_hi],
                fmt="o",
                color="#1f77b4",
                ecolor="#1f77b4",
                capsize=3,
                markersize=5.5,
                label=f"Binned win rate (≥{min_bin_games} team-games)",
                zorder=4,
            )
            for x_pt, y_pt, n_tg in zip(xs, ys, shown["n_team_games"]):
                ax.annotate(
                    f"n={int(n_tg)}",
                    (x_pt, y_pt),
                    textcoords="offset points",
                    xytext=(0, 7),
                    ha="center",
                    fontsize=7.2,
                    color="#222222",
                )

        if cp in curve_fits:
            fit = curve_fits[cp]
            x_grid_raw = np.linspace(fit["x_min"], fit["x_max"], 200)
            x_grid_scaled, _ = _scale_gold_feature(x_grid_raw, measure)
            y_grid = _sigmoid(fit["intercept"] + fit["slope_scaled"] * x_grid_scaled)
            ax.plot(
                x_grid_raw * scale,
                y_grid,
                "-",
                color="#d62728",
                linewidth=2.0,
                label=(
                    f"Logistic fit: β={fit['slope_scaled']:.3f} "
                    f"[{fit['slope_ci_low']:.3f}, {fit['slope_ci_high']:.3f}] {fit['slope_unit']}"
                ),
                zorder=3,
            )

        ax.axhline(0.5, color="#666666", linestyle="--", linewidth=0.9)
        ax.axvline(0.0, color="#666666", linestyle="--", linewidth=0.9)
        ax.set_ylim(-0.04, 1.07)
        ax.set_title(
            f"Minute {cp} ({n_hidden} sparse bin{'s' if n_hidden != 1 else ''} < {min_bin_games} hidden)",
            loc="left",
            fontsize=9.8,
        )
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("P(win | state)", fontsize=9)
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(fontsize=7.6, loc="lower right")

    for j in range(len(cps), n_rows * n_cols):
        axes[j // n_cols, j % n_cols].set_axis_off()

    fig.suptitle(f"{chart_title}\n{subtitle}", x=0.02, ha="left", fontsize=11.5, y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return fig, axes


def plot_slopes_with_without_strength(
    slopes_df: pd.DataFrame,
    *,
    subtitle: str,
    title: str = "Logistic win slope: without vs. with A5 M4 team-strength control",
) -> tuple[plt.Figure, Any]:
    """Compare conditional win slopes with and without M4 lineup-Elo control."""
    if slopes_df.empty:
        return _empty_figure(title, subtitle, EMPTY_SELECTION_MESSAGE)

    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    x = np.arange(len(slopes_df), dtype=float)
    offset = 0.14
    unit = str(slopes_df["slope_unit"].iloc[0])

    u = slopes_df["slope_uncontrolled"].to_numpy(dtype=float)
    u_lo = np.maximum(0.0, u - slopes_df["uncontrolled_ci_low"].to_numpy(dtype=float))
    u_hi = np.maximum(0.0, slopes_df["uncontrolled_ci_high"].to_numpy(dtype=float) - u)

    c = slopes_df["slope_controlled"].to_numpy(dtype=float)
    c_lo = np.maximum(0.0, c - slopes_df["controlled_ci_low"].to_numpy(dtype=float))
    c_hi = np.maximum(0.0, slopes_df["controlled_ci_high"].to_numpy(dtype=float) - c)

    ax.errorbar(
        x - offset,
        u,
        yerr=[u_lo, u_hi],
        fmt="o",
        color="#1f77b4",
        capsize=4,
        markersize=7,
        linewidth=1.8,
        label="Gold state only (uncontrolled)",
    )
    ax.errorbar(
        x + offset,
        c,
        yerr=[c_lo, c_hi],
        fmt="s",
        color="#d95f02",
        capsize=4,
        markersize=7,
        linewidth=1.8,
        label="Gold state + M4 lineup Elo (controlled)",
    )

    err_pad = float(np.nanmax(np.concatenate([u_hi, c_hi]))) if (np.any(np.isfinite(u_hi)) or np.any(np.isfinite(c_hi))) else 0.0
    for xi, ui, ci, pct in zip(x, u, c, slopes_df["slope_change_pct"]):
        top = float(np.nanmax([ui, ci]))
        if np.isfinite(pct):
            ax.text(xi, top + err_pad * 0.25 + 0.04, f"Δ = {pct:+.1f}%", ha="center", fontsize=8.5, color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Min {int(m)}\n(n={int(n):,} g)" for m, n in zip(slopes_df["minute"], slopes_df["n_games"])])
    ax.set_ylabel(f"Logistic slope β (log-odds {unit})")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=9, loc="upper right")
    _apply_titles(ax, title, subtitle)
    fig.tight_layout()
    return fig, ax


def plot_comeback_rates_by_deficit(
    comeback_df: pd.DataFrame,
    *,
    min_bin_games: int = 30,
    subtitle: str,
    title: str = "Comeback win rates by gold deficit band (team-game perspective)",
) -> tuple[plt.Figure, Any]:
    """Plot comeback win rates across deficit bands for each checkpoint."""
    if comeback_df.empty:
        return _empty_figure(title, subtitle, EMPTY_SELECTION_MESSAGE)

    def_df = comeback_df[comeback_df["is_deficit"] & (~comeback_df["hidden"])].copy()
    if def_df.empty:
        return _empty_figure(
            title,
            subtitle,
            f"No deficit band reaches MIN_BIN_GAMES = {min_bin_games} team-games",
        )

    cps = sorted(def_df["minute"].unique())
    band_order = (
        comeback_df[comeback_df["is_deficit"]][["bin_index", "band"]]
        .drop_duplicates()
        .sort_values("bin_index")["band"]
        .tolist()
    )
    fig, ax = plt.subplots(figsize=(10.2, 4.5))
    x_base = np.arange(len(band_order), dtype=float)
    width = 0.72 / max(len(cps), 1)
    palette = ["#4e79a7", "#f28e2b", "#e15759", "#59a14f", "#b07aa1"]

    for i, cp in enumerate(cps):
        sub = def_df[def_df["minute"] == cp].set_index("band")
        offset = (i - (len(cps) - 1) / 2.0) * width
        color = palette[i % len(palette)]
        xs, ys, lo, hi, ns = [], [], [], [], []
        for b_idx, b_lbl in enumerate(band_order):
            if b_lbl in sub.index:
                r = sub.loc[b_lbl]
                xs.append(x_base[b_idx] + offset)
                ys.append(float(r["win_rate"]))
                lo.append(max(0.0, float(r["win_rate"] - r["ci_low"])))
                hi.append(max(0.0, float(r["ci_high"] - r["win_rate"])))
                ns.append(int(r["n_team_games"]))
        if xs:
            ax.errorbar(
                xs,
                ys,
                yerr=[lo, hi],
                fmt="o",
                color=color,
                capsize=3.5,
                markersize=6.5,
                linewidth=1.5,
                label=f"Min {cp}",
            )
            for xi, yi, ni in zip(xs, ys, ns):
                ax.annotate(
                    f"{100.0 * yi:.0f}%\n(n={ni})",
                    (xi, yi),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    fontsize=7.2,
                    color=color,
                )

    ax.axhline(0.5, color="#666666", linestyle="--", linewidth=0.9)
    ax.set_xticks(x_base)
    ax.set_xticklabels(band_order, fontsize=9)
    ax.set_xlabel("Gold deficit band (gold)")
    ax.set_ylabel("Comeback win rate P(win | deficit)")
    ax.set_ylim(-0.02, 0.72)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(title="Checkpoint", fontsize=8.5)
    _apply_titles(ax, title, subtitle)
    fig.tight_layout()
    return fig, ax


def plot_slopes_by_league(
    league_slopes_df: pd.DataFrame,
    *,
    subtitle: str,
    title: str = "Conditional win slopes by league group (with M4 team-strength control)",
) -> tuple[plt.Figure, Any]:
    """Plot per-league controlled logistic slopes across checkpoints."""
    if league_slopes_df.empty:
        return _empty_figure(title, subtitle, EMPTY_SELECTION_MESSAGE)

    cps = sorted(league_slopes_df["minute"].unique())
    leagues = sorted(league_slopes_df["league_group"].unique())
    unit = str(league_slopes_df["slope_unit"].iloc[0])

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    x_base = np.arange(len(cps), dtype=float)
    width = 0.65 / max(len(leagues), 1)

    for i, lg in enumerate(leagues):
        sub = league_slopes_df[league_slopes_df["league_group"] == lg].set_index("minute")
        offset = (i - (len(leagues) - 1) / 2.0) * width
        color = LEAGUE_COLORS.get(lg, "#444444")
        n_g = int(sub["n_games"].max())
        xs, ys, lo, hi = [], [], [], []
        for idx, cp in enumerate(cps):
            if cp in sub.index and np.isfinite(sub.loc[cp, "slope_controlled"]):
                r = sub.loc[cp]
                xs.append(x_base[idx] + offset)
                ys.append(float(r["slope_controlled"]))
                lo.append(max(0.0, float(r["slope_controlled"] - r["controlled_ci_low"])))
                hi.append(max(0.0, float(r["controlled_ci_high"] - r["slope_controlled"])))
        if xs:
            ax.errorbar(
                xs,
                ys,
                yerr=[lo, hi],
                fmt="o",
                color=color,
                capsize=3.5,
                markersize=6.5,
                linewidth=1.6,
                label=f"{lg} (n={n_g:,} games)",
            )

    ax.set_xticks(x_base)
    ax.set_xticklabels([f"Min {int(c)}" for c in cps])
    ax.set_ylabel(f"Controlled logistic slope β ({unit})")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=9, loc="upper left")
    _apply_titles(ax, title, subtitle)
    fig.tight_layout()
    return fig, ax


def plot_state_correlation_heatmaps(
    corr_matrices: Mapping[int, pd.DataFrame],
    n_by_cp: Mapping[int, int],
    *,
    subtitle: str,
    title: str = "Correlations among early-game state variables (no outcomes)",
) -> tuple[plt.Figure, Any]:
    """Plot correlation heatmaps of early-state variables at 10, 15, and 20 min."""
    cps = sorted(corr_matrices)
    if not cps:
        return _empty_figure(title, subtitle, EMPTY_SELECTION_MESSAGE)

    fig, axes = plt.subplots(1, len(cps), figsize=(5.2 * len(cps), 4.6), squeeze=False)
    for idx, cp in enumerate(cps):
        ax = axes[0, idx]
        corr = corr_matrices[cp]
        mat = corr.to_numpy(dtype=float)
        im = ax.imshow(mat, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="equal")
        ax.set_xticks(range(len(corr.columns)))
        ax.set_xticklabels(list(corr.columns), rotation=32, ha="right", fontsize=8)
        ax.set_yticks(range(len(corr.index)))
        ax.set_yticklabels(list(corr.index), fontsize=8)
        ax.set_title(f"Minute {cp} (n = {n_by_cp.get(cp, 0):,} games)", loc="left", fontsize=10)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt = f"{val:.2f}" if np.isfinite(val) else "—"
                color = "white" if (np.isfinite(val) and abs(val) >= 0.65) else "#111111"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=color)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"{title}\n{subtitle}", x=0.02, ha="left", fontsize=11.5, y=0.995)
    fig.text(
        0.02,
        0.01,
        f"* {KILL_DISAGREEMENT_NOTE}",
        fontsize=8.2,
        color="#8a2c2c",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.90))
    return fig, axes


def plot_support_profile(
    band_counts_df: pd.DataFrame,
    *,
    min_bin_games: int = 30,
    subtitle: str,
    title: str = "Sample support across gold bands by season (team-game counts)",
) -> tuple[plt.Figure, Any]:
    """Plot team-game counts per gold band by season against the MIN_BIN_GAMES line."""
    if band_counts_df.empty:
        return _empty_figure(title, subtitle, EMPTY_SELECTION_MESSAGE)

    sub = band_counts_df[band_counts_df["season"] != "All"].copy()
    if sub.empty:
        sub = band_counts_df.copy()

    cps = sorted(sub["minute"].unique())
    seasons = sorted(sub["season"].unique())
    band_order = (
        sub[["bin_index", "band"]].drop_duplicates().sort_values("bin_index")["band"].tolist()
    )

    n_cols = 2 if len(cps) > 1 else 1
    n_rows = math.ceil(len(cps) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.5 * n_cols, 3.8 * n_rows), squeeze=False)
    x_base = np.arange(len(band_order), dtype=float)
    width = 0.76 / max(len(seasons), 1)

    for idx, cp in enumerate(cps):
        ax = axes[idx // n_cols, idx % n_cols]
        cp_df = sub[sub["minute"] == cp]
        for s_i, s in enumerate(seasons):
            s_df = cp_df[cp_df["season"] == s].set_index("band")
            vals = [int(s_df.loc[b, "n_team_games"]) if b in s_df.index else 0 for b in band_order]
            offset = (s_i - (len(seasons) - 1) / 2.0) * width
            color = SEASON_COLORS.get(s, "#444444")
            bars = ax.bar(x_base + offset, vals, width=width * 0.92, color=color, alpha=0.82, label=f"Season {s}")
            for bar, v in zip(bars, vals):
                if v > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        v + 4,
                        str(v),
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )

        max_bar = int(cp_df["n_team_games"].max()) if not cp_df.empty else min_bin_games
        ax.set_ylim(0, max(max_bar, min_bin_games) * 1.28)
        ax.axhline(
            min_bin_games,
            color="#d62728",
            linestyle="--",
            linewidth=1.3,
            label=f"MIN_BIN_GAMES = {min_bin_games}",
        )
        ax.set_xticks(x_base)
        ax.set_xticklabels(band_order, rotation=28, ha="right", fontsize=7.8)
        ax.set_ylabel("Team-games")
        ax.set_title(f"Minute {cp}", loc="left", fontsize=10)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.legend(fontsize=7.8, loc="upper right")

    for j in range(len(cps), n_rows * n_cols):
        axes[j // n_cols, j % n_cols].set_axis_off()

    fig.suptitle(f"{title}\n{subtitle}", x=0.02, ha="left", fontsize=11.5, y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return fig, axes
