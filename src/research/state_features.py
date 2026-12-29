"""Early-state conditional scorecard features, models, choice rules, and plots (A2b).

Implements ``research/A2b_state_scorecard/PLAN.md`` and
``docs/research/BRIEF_A2B_STATE_SCORECARD.md``:

- **Vault rule (PROTOCOL.md §3):** Vault games are never read and never scored.
- **Conditional-model rule:** All models here are conditional models of
  ``P(blue wins)`` given an in-game state at minute ``t`` in ``{10, 15, 20}``.
  No state variable is ever a pregame feature.
- **Context (DECISIONS.md D-014):** A5 M4 lineup-Elo rating difference
  (``lineup_elo_diff``, K=24, r=0) plus an intercept, both re-estimated on each
  block's training games and left unpenalized in every step of the ladder.
- **Comparable samples:** Every model at a checkpoint uses the exact same games.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize

from src.research.benchmarks import evaluate_model_on_folds
from src.research.metrics import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    brier_score,
    calibration_intercept_slope,
    log_loss,
    paired_series_bootstrap,
    per_game_brier_score,
    per_game_log_loss,
)
from src.research.plotting import LEAGUE_COLORS, _apply_titles
from src.research.splits import (
    DEFAULT_ASSIGNMENT_PATH,
    GAME_KEY_COLS,
    LEAGUE_GROUPS,
    load_splits,
)

# ---------------------------------------------------------------------------
# Pre-registered constants (research/A2b_state_scorecard/PLAN.md)
# ---------------------------------------------------------------------------

DEFAULT_DERIVED_DIR = Path("derived")
DEFAULT_A5_RATINGS_REL = Path("research") / "A5" / "ratings_asof.parquet"

CHECKPOINTS: tuple[int, ...] = (10, 15, 20)
PRIMARY_CHECKPOINT: int = 15
RECENT_KILL_WINDOW_MINUTES: int = 3

GOLD_VARIABLES: tuple[str, ...] = ("gold_raw", "gold_rel")
EXTRA_VARIABLES: tuple[str, ...] = (
    "xp",
    "towers",
    "structures",
    "kills",
    "kills_recent",
    "dragons",
    "grubs",
    "heralds",
)
ALL_STATE_VARIABLES: tuple[str, ...] = GOLD_VARIABLES + EXTRA_VARIABLES

GOLD_TIE_TOLERANCE: float = 0.0005
EXTRA_MIN_GAIN: float = 0.0010
MAX_EXTRA_VARIABLES: int = 2
DEFAULT_RIDGE_GRID: tuple[float, ...] = (
    0.3,
    1.0,
    3.0,
    10.0,
    30.0,
    100.0,
    300.0,
    1000.0,
)
CALIBRATION_SLOPE_BOUNDS: tuple[float, float] = (0.8, 1.2)

KILL_DISAGREEMENT_NOTE: str = (
    "FLAG: kill totals disagree in 69/1,697 games (53/1,346 dev) — FINDINGS.md"
)

VARIABLE_LABELS: dict[str, str] = {
    "gold_raw": "Gold diff (per 1k)",
    "gold_rel": "Relative gold diff (%)",
    "xp": "XP diff (per 1k)",
    "towers": "Towers diff",
    "structures": "Structures diff",
    "kills": "Kills diff [FLAG]",
    "kills_recent": "Kills last 3m diff [FLAG]",
    "dragons": "Dragons diff",
    "grubs": "Void Grubs diff",
    "heralds": "Heralds diff",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalize_key_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in GAME_KEY_COLS:
        if col in out.columns:
            out[col] = out[col].astype(str)
    return out


def _assert_no_vault(df: pd.DataFrame, context: str = "table") -> None:
    """Reject any DataFrame containing vault rows (PROTOCOL.md §3)."""
    for col in ("eval_split", "split"):
        if col in df.columns:
            vals = df[col].astype(str)
            if (vals == "vault").any():
                n_v = int((vals == "vault").sum())
                raise ValueError(
                    f"Vault games ({n_v} rows) must never enter {context}."
                )
    if "is_vault" in df.columns and bool(df["is_vault"].astype(bool).any()):
        n_v = int(df["is_vault"].astype(bool).sum())
        raise ValueError(f"Vault games ({n_v} rows) must never enter {context}.")


def _clean_float(val: float | None) -> float | None:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    return float(val)


def _sigmoid(eta: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -500.0, 500.0)))


# ---------------------------------------------------------------------------
# Data loading (development games only; vault never read for outcomes)
# ---------------------------------------------------------------------------


def load_development_tables(
    derived_dir: Path | str = DEFAULT_DERIVED_DIR,
    assignment_path: Path | str | None = None,
    ratings_path: Path | str | None = None,
) -> dict[str, pd.DataFrame]:
    """Load State-universe development tables for A2b (blocks 1–9 only).

    Strictly filters out vault rows using ``assignment.parquet`` BEFORE reading
    any outcome column (``winner_team_id``), guaranteeing vault outcomes are
    never accessed.
    """
    derived_path = Path(derived_dir)
    if assignment_path is None:
        assignment_path = (
            DEFAULT_ASSIGNMENT_PATH
            if derived_path == DEFAULT_DERIVED_DIR
            else derived_path / "research" / "splits" / "assignment.parquet"
        )
    if ratings_path is None:
        ratings_path = derived_path / DEFAULT_A5_RATINGS_REL

    splits_all = _normalize_key_cols(load_splits(assignment_path))
    dev_splits = splits_all[splits_all["split"] != "vault"].copy().reset_index(drop=True)
    _assert_no_vault(dev_splits, "dev_splits")
    dev_keys = dev_splits[list(GAME_KEY_COLS)]

    raw_games = _normalize_key_cols(pd.read_parquet(derived_path / "games.parquet"))
    # Drop vault rows immediately via inner join before touching winner_team_id
    games = raw_games.merge(dev_keys, on=list(GAME_KEY_COLS), how="inner")
    if not games["analysis_eligible"].all():
        raise ValueError("Non-State-universe games found in development splits")

    games = games.rename(columns={"split": "tournament_split"})
    games = games.merge(
        dev_splits[
            [*GAME_KEY_COLS, "league_group", "series_start_date", "split", "block"]
        ].rename(columns={"split": "eval_split"}),
        on=list(GAME_KEY_COLS),
        how="inner",
    )
    _assert_no_vault(games, "dev_games")

    # Join A5 M4 lineup rating difference (D-014)
    ratings = _normalize_key_cols(pd.read_parquet(ratings_path))
    games = games.merge(
        ratings[[*GAME_KEY_COLS, "lineup_elo_blue", "lineup_elo_red", "lineup_elo_diff"]],
        on=list(GAME_KEY_COLS),
        how="left",
    )
    if games["lineup_elo_diff"].isna().any():
        n_miss = int(games["lineup_elo_diff"].isna().sum())
        raise ValueError(f"Missing A5 lineup_elo_diff on {n_miss} development games")

    # Join kill consistency flags for the kill sensitivity check
    qf = _normalize_key_cols(pd.read_parquet(derived_path / "quality_flags.parquet"))
    games = games.merge(
        qf[
            [
                *GAME_KEY_COLS,
                "draft_eligible",
                "player_kill_sum_matches_team",
                "kill_events_match_final_team_kills",
            ]
        ],
        on=list(GAME_KEY_COLS),
        how="left",
    )
    games["kill_totals_disagree"] = (
        ~games["player_kill_sum_matches_team"].fillna(True).astype(bool)
    ) | (~games["kill_events_match_final_team_kills"].fillna(True).astype(bool))

    games["season"] = games["season"].astype(str)
    games["league_group"] = games["league_group"].astype(str)
    games["league_season"] = games["league_group"] + "_" + games["season"]
    games["blue_team_id"] = games["blue_team_id"].astype(str)
    games["red_team_id"] = games["red_team_id"].astype(str)
    games["blue_won"] = (
        games["winner_team_id"].astype(str) == games["blue_team_id"]
    ).astype(float)
    games["block"] = games["block"].astype("int64")

    if games.duplicated(subset=list(GAME_KEY_COLS)).any():
        raise ValueError("Duplicate game keys in loaded development games")

    state_grid = _normalize_key_cols(
        pd.read_parquet(derived_path / "state_grid.parquet")
    ).merge(dev_keys, on=list(GAME_KEY_COLS), how="inner")

    objectives = _normalize_key_cols(
        pd.read_parquet(derived_path / "objectives.parquet")
    ).merge(dev_keys, on=list(GAME_KEY_COLS), how="inner")

    return {
        "games": games.reset_index(drop=True),
        "assignment": dev_splits,
        "state_grid": state_grid.reset_index(drop=True),
        "objectives": objectives.reset_index(drop=True),
    }


# ---------------------------------------------------------------------------
# Checkpoint feature extraction (blue minus red)
# ---------------------------------------------------------------------------


def build_checkpoint_features(
    games: pd.DataFrame,
    state_grid: pd.DataFrame,
    objectives: pd.DataFrame,
    *,
    checkpoints: Sequence[int] = CHECKPOINTS,
    recent_window_minutes: int = RECENT_KILL_WINDOW_MINUTES,
    require_complete: bool = True,
) -> pd.DataFrame:
    """Compute all 10 blue-minus-red state variables at each checkpoint minute.

    Parameters
    ----------
    games:
        Game-level DataFrame (development games only; vault rejected) containing
        ``GAME_KEY_COLS``, ``blue_team_id``, ``red_team_id``, and any metadata
        columns (e.g. ``lineup_elo_diff``, ``blue_won``, ``league_group``,
        ``season``, ``league_season``, ``eval_split``, ``block``).
    state_grid:
        Team-minute state table with ``gold``, ``xp``, ``towers``,
        ``structures_destroyed``, ``kills``, ``side``, ``minute``.
    objectives:
        Event-level table with ``effective_clock_seconds``, ``team_id``,
        ``type``, ``subtype``.
    checkpoints:
        In-game minutes to extract (default ``(10, 15, 20)``).
    recent_window_minutes:
        Lookback window ``(t - w, t]`` in minutes for ``kills_recent`` (default 3).
    require_complete:
        If True (default), raise ``ValueError`` if any game in ``games`` lacks
        either side's ``state_grid`` snapshot or has null state values at any
        requested checkpoint.

    Returns
    -------
    pd.DataFrame
        One row per ``(game, checkpoint)`` sorted by ``(minute, series_id,
        session, game_id)``, containing game metadata plus ``ALL_STATE_VARIABLES``.
    """
    _assert_no_vault(games, "build_checkpoint_features")

    req_game_cols = set(GAME_KEY_COLS) | {"blue_team_id", "red_team_id"}
    missing_g = req_game_cols - set(games.columns)
    if missing_g:
        raise ValueError(f"games missing required columns: {sorted(missing_g)}")

    g_df = _normalize_key_cols(games)
    g_df["blue_team_id"] = g_df["blue_team_id"].astype(str)
    g_df["red_team_id"] = g_df["red_team_id"].astype(str)

    if g_df.duplicated(subset=list(GAME_KEY_COLS)).any():
        raise ValueError("games contains duplicate game keys")

    cp_list = [int(c) for c in checkpoints]
    if not cp_list:
        raise ValueError("checkpoints must not be empty")

    # Pre-filter state_grid to requested checkpoints and games
    sg = _normalize_key_cols(state_grid)
    sg = sg[sg["minute"].isin(cp_list)].merge(
        g_df[list(GAME_KEY_COLS)], on=list(GAME_KEY_COLS), how="inner"
    )

    # Pre-join team side onto objectives once
    obj = _normalize_key_cols(objectives)
    if not obj.empty:
        obj = obj.merge(
            g_df[[*GAME_KEY_COLS, "blue_team_id", "red_team_id"]],
            on=list(GAME_KEY_COLS),
            how="inner",
        )
        obj["team_id"] = obj["team_id"].astype(str)
        obj["type"] = obj["type"].astype(str)
        obj["subtype_clean"] = obj["subtype"].fillna("").astype(str)
        obj["clock_sec"] = pd.to_numeric(obj["effective_clock_seconds"], errors="raise")
        is_blue = obj["team_id"] == obj["blue_team_id"]
        is_red = obj["team_id"] == obj["red_team_id"]
        unmatched = ~(is_blue | is_red)
        if unmatched.any():
            raise ValueError(
                f"Found {int(unmatched.sum())} objective rows whose team_id "
                f"matches neither blue_team_id nor red_team_id"
            )
        obj["sign"] = np.where(is_blue, 1.0, -1.0)
    else:
        obj = pd.DataFrame(
            columns=[
                *GAME_KEY_COLS,
                "type",
                "subtype_clean",
                "clock_sec",
                "sign",
            ]
        )

    sg_val_cols = ["gold", "xp", "towers", "structures_destroyed", "kills"]
    chunks: list[pd.DataFrame] = []

    for minute in cp_list:
        sg_m = sg[sg["minute"] == minute]
        blue_m = sg_m[sg_m["side"] == "blue"][[*GAME_KEY_COLS, *sg_val_cols]]
        red_m = sg_m[sg_m["side"] == "red"][[*GAME_KEY_COLS, *sg_val_cols]]

        if blue_m.duplicated(subset=list(GAME_KEY_COLS)).any() or red_m.duplicated(
            subset=list(GAME_KEY_COLS)
        ).any():
            raise ValueError(f"Duplicate side rows in state_grid at minute {minute}")

        paired = blue_m.merge(
            red_m,
            on=list(GAME_KEY_COLS),
            how="inner",
            suffixes=("_blue", "_red"),
        )
        merged = g_df.merge(paired, on=list(GAME_KEY_COLS), how="left")

        check_cols = [f"{c}_blue" for c in sg_val_cols] + [
            f"{c}_red" for c in sg_val_cols
        ]
        missing_mask = merged[check_cols].isna().any(axis=1)
        if missing_mask.any():
            n_miss = int(missing_mask.sum())
            if require_complete:
                raise ValueError(
                    f"Missing state_grid values at minute {minute} for {n_miss} games"
                )
            merged = merged.loc[~missing_mask].copy()

        gold_b = merged["gold_blue"].astype(float)
        gold_r = merged["gold_red"].astype(float)
        gold_diff = gold_b - gold_r
        total_gold = gold_b + gold_r
        if (total_gold <= 0.0).any():
            raise ValueError(f"Non-positive total gold at minute {minute}")

        merged["minute"] = int(minute)
        merged["gold_raw"] = gold_diff / 1000.0
        merged["gold_rel"] = 100.0 * gold_diff / total_gold
        merged["xp"] = (merged["xp_blue"].astype(float) - merged["xp_red"].astype(float)) / 1000.0
        merged["towers"] = (
            merged["towers_blue"].astype(float) - merged["towers_red"].astype(float)
        )
        merged["structures"] = (
            merged["structures_destroyed_blue"].astype(float)
            - merged["structures_destroyed_red"].astype(float)
        )
        merged["kills"] = (
            merged["kills_blue"].astype(float) - merged["kills_red"].astype(float)
        )
        merged = merged.drop(columns=check_cols)

        # Objective-derived blue-minus-red counts at minute t
        t_sec = float(minute * 60)
        t_win_start = float((minute - recent_window_minutes) * 60)

        obj_specs: list[tuple[str, pd.Series]] = [
            (
                "kills_recent",
                (obj["type"] == "kill")
                & (obj["clock_sec"] > t_win_start)
                & (obj["clock_sec"] <= t_sec),
            ),
            (
                "dragons",
                (obj["type"] == "dragon")
                & (obj["subtype_clean"] != "Dragon")
                & (obj["clock_sec"] <= t_sec),
            ),
            (
                "grubs",
                (obj["type"] == "void_grub") & (obj["clock_sec"] <= t_sec),
            ),
            (
                "heralds",
                (obj["type"] == "herald") & (obj["clock_sec"] <= t_sec),
            ),
        ]

        for col_name, mask in obj_specs:
            sub_obj = obj.loc[mask]
            if sub_obj.empty:
                merged[col_name] = 0.0
            else:
                agg = (
                    sub_obj.groupby(list(GAME_KEY_COLS), as_index=False)["sign"]
                    .sum()
                    .rename(columns={"sign": col_name})
                )
                merged = merged.merge(agg, on=list(GAME_KEY_COLS), how="left")
                merged[col_name] = merged[col_name].fillna(0.0).astype(float)

        chunks.append(merged)

    result = (
        pd.concat(chunks, ignore_index=True)
        .sort_values(
            by=["minute", "series_id", "session", "game_id"], kind="mergesort"
        )
        .reset_index(drop=True)
    )
    if result[list(ALL_STATE_VARIABLES)].isna().any().any():
        raise ValueError("NaN values found in computed checkpoint state features")
    return result


# ---------------------------------------------------------------------------
# Penalized logistic regression & conditional ladder models
# ---------------------------------------------------------------------------


def fit_penalized_logistic(
    X: np.ndarray,
    y: np.ndarray,
    penalty_mask: np.ndarray,
    ridge_lambda: float = 0.0,
) -> np.ndarray:
    """Fit binary logistic regression with selective L2 ridge penalty.

    Minimizes ``sum_i [log(1 + exp(eta_i)) - y_i * eta_i] + 0.5 * lam * sum_j mask_j * w_j^2``.
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask_arr = np.asarray(penalty_mask, dtype=float)
    if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(f"Incompatible shapes X={X_arr.shape}, y={y_arr.shape}")
    if mask_arr.shape != (X_arr.shape[1],):
        raise ValueError(
            f"penalty_mask shape {mask_arr.shape} != ({X_arr.shape[1]},)"
        )
    if ridge_lambda < 0.0:
        raise ValueError(f"ridge_lambda must be >= 0, got {ridge_lambda}")

    n_params = X_arr.shape[1]
    pen_vec = float(ridge_lambda) * mask_arr

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        eta = X_arr @ w
        nll = float(np.sum(np.logaddexp(0.0, eta) - y_arr * eta))
        reg = 0.5 * float(np.sum(pen_vec * (w * w)))
        diff = _sigmoid(eta) - y_arr
        grad = (X_arr.T @ diff) + pen_vec * w
        return nll + reg, grad

    w0 = np.zeros(n_params, dtype=float)
    res = optimize.minimize(
        loss_and_grad,
        x0=w0,
        jac=True,
        method="BFGS",
        options={"gtol": 1e-10, "maxiter": 500},
    )
    if not res.success and float(np.max(np.abs(res.jac))) > 1e-4:
        res = optimize.minimize(
            loss_and_grad,
            x0=res.x,
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 1000},
        )
    if not res.success and float(np.max(np.abs(res.jac))) > 1e-3:
        raise RuntimeError(
            f"Penalized logistic regression failed to converge: {res.message} "
            f"(max|grad|={float(np.max(np.abs(res.jac))):.3e})"
        )
    return np.asarray(res.x, dtype=float)


class ConditionalStateLogisticModel:
    """Conditional logistic model: context + optional state variables (± ridge).

    Implements steps ``S0``, ``S1r``, ``S1q``, ``S1``, ``S2-x``, ``S2*``, and ``S3``.
    The intercept and pregame context (``lineup_elo_diff``) are always fitted
    on the training games and left **unpenalized**. Any state variable with zero
    variance in a training fold (e.g. ``heralds`` at minute 10) receives a 0
    coefficient cleanly without numerical singularity.
    """

    def __init__(
        self,
        feature_cols: Sequence[str] = (),
        *,
        ridge_lambda: float = 0.0,
        context_col: str = "lineup_elo_diff",
        name: str | None = None,
    ) -> None:
        self.feature_cols = tuple(str(c) for c in feature_cols)
        self.ridge_lambda = float(ridge_lambda)
        self.context_col = str(context_col)
        self.name = name or (
            "S0" if not self.feature_cols else "+".join(self.feature_cols)
        )

        self.means_: dict[str, float] = {}
        self.stds_: dict[str, float] = {}
        self.active_cols_: tuple[str, ...] = ()
        self.intercept_: float | None = None
        self.context_coef_per_100_: float | None = None
        self.coef_std_: dict[str, float] = {}
        self.coef_natural_: dict[str, float] = {}

    def _build_design(
        self, df: pd.DataFrame, active_cols: Sequence[str]
    ) -> np.ndarray:
        n = len(df)
        cols = [
            np.ones(n, dtype=float),
            df[self.context_col].to_numpy(dtype=float) / 100.0,
        ]
        for c in active_cols:
            vals = df[c].to_numpy(dtype=float)
            cols.append((vals - self.means_[c]) / self.stds_[c])
        return np.column_stack(cols)

    def fit(self, train_games: pd.DataFrame) -> ConditionalStateLogisticModel:
        if train_games.empty:
            raise ValueError("train_games must not be empty")
        required = {self.context_col, "blue_won", *self.feature_cols}
        missing = required - set(train_games.columns)
        if missing:
            raise ValueError(f"train_games missing columns: {sorted(missing)}")

        y = train_games["blue_won"].to_numpy(dtype=float)
        if np.isnan(y).any():
            raise ValueError("train_games['blue_won'] contains NaN")

        self.means_ = {}
        self.stds_ = {}
        active: list[str] = []
        for c in self.feature_cols:
            vals = train_games[c].to_numpy(dtype=float)
            if np.isnan(vals).any():
                raise ValueError(f"train_games[{c!r}] contains NaN")
            mu = float(np.mean(vals))
            sd = float(np.std(vals, ddof=0))
            self.means_[c] = mu
            self.stds_[c] = sd
            if sd > 1e-12:
                active.append(c)
        self.active_cols_ = tuple(active)

        X = self._build_design(train_games, self.active_cols_)
        penalty_mask = np.zeros(X.shape[1], dtype=float)
        if len(self.active_cols_) > 0:
            penalty_mask[2:] = 1.0

        w = fit_penalized_logistic(
            X, y, penalty_mask=penalty_mask, ridge_lambda=self.ridge_lambda
        )
        self.intercept_ = float(w[0])
        self.context_coef_per_100_ = float(w[1])
        self.coef_std_ = {c: 0.0 for c in self.feature_cols}
        self.coef_natural_ = {c: 0.0 for c in self.feature_cols}
        for idx, c in enumerate(self.active_cols_):
            beta_z = float(w[2 + idx])
            self.coef_std_[c] = beta_z
            self.coef_natural_[c] = beta_z / self.stds_[c]
        return self

    def predict(self, test_games: pd.DataFrame) -> np.ndarray:
        if self.intercept_ is None or self.context_coef_per_100_ is None:
            raise RuntimeError("Model must be fitted before calling predict()")
        X = self._build_design(test_games, self.active_cols_)
        w = np.array(
            [
                self.intercept_,
                self.context_coef_per_100_,
                *(self.coef_std_[c] for c in self.active_cols_),
            ],
            dtype=float,
        )
        return _sigmoid(X @ w)


class PartiallyPooledSlopeModel:
    """Model H: S1 with partially pooled league-season gold slopes.

    Specification::

        logit P(blue wins) = alpha
                             + beta_ctx * (lineup_elo_diff / 100)
                             + (beta_g + delta_{ls}) * (g / sd_train(g))

    Minimizes ``NLL + 0.5 * ridge_lambda * sum_ls delta_{ls}^2`` with
    ``alpha``, ``beta_ctx``, and ``beta_g`` unpenalized. Because ``beta_g`` is
    unpenalized and ``sum_ls I(ls) * g = g``, the KKT condition automatically
    enforces ``sum_ls delta_{ls} = 0`` for every ``ridge_lambda > 0`` without
    picking an arbitrary reference category. Any league-season unseen in
    training receives ``delta = 0`` (the shared slope ``beta_g``).
    """

    def __init__(
        self,
        gold_col: str,
        *,
        ridge_lambda: float = 10.0,
        group_col: str = "league_season",
        context_col: str = "lineup_elo_diff",
        name: str = "H",
    ) -> None:
        self.gold_col = str(gold_col)
        self.ridge_lambda = float(ridge_lambda)
        self.group_col = str(group_col)
        self.context_col = str(context_col)
        self.name = name

        self.gold_sd_: float | None = None
        self.groups_: tuple[str, ...] = ()
        self.intercept_: float | None = None
        self.context_coef_per_100_: float | None = None
        self.shared_slope_std_: float | None = None
        self.deltas_std_: dict[str, float] = {}

    def _build_design(self, df: pd.DataFrame) -> np.ndarray:
        assert self.gold_sd_ is not None
        n = len(df)
        g_scaled = df[self.gold_col].to_numpy(dtype=float) / self.gold_sd_
        grp_vals = df[self.group_col].astype(str).to_numpy()
        cols = [
            np.ones(n, dtype=float),
            df[self.context_col].to_numpy(dtype=float) / 100.0,
            g_scaled,
        ]
        for grp in self.groups_:
            cols.append(np.where(grp_vals == grp, g_scaled, 0.0))
        return np.column_stack(cols)

    def fit(self, train_games: pd.DataFrame) -> PartiallyPooledSlopeModel:
        if train_games.empty:
            raise ValueError("train_games must not be empty")
        required = {self.context_col, self.gold_col, self.group_col, "blue_won"}
        missing = required - set(train_games.columns)
        if missing:
            raise ValueError(f"train_games missing columns: {sorted(missing)}")

        y = train_games["blue_won"].to_numpy(dtype=float)
        g = train_games[self.gold_col].to_numpy(dtype=float)
        sd_g = float(np.std(g, ddof=0))
        if sd_g <= 1e-12:
            raise ValueError(f"Gold column {self.gold_col!r} has zero variance")
        self.gold_sd_ = sd_g
        self.groups_ = tuple(sorted(train_games[self.group_col].astype(str).unique()))

        X = self._build_design(train_games)
        penalty_mask = np.zeros(X.shape[1], dtype=float)
        penalty_mask[3:] = 1.0  # penalize only league-season deviations delta_ls

        w = fit_penalized_logistic(
            X, y, penalty_mask=penalty_mask, ridge_lambda=self.ridge_lambda
        )
        self.intercept_ = float(w[0])
        self.context_coef_per_100_ = float(w[1])
        self.shared_slope_std_ = float(w[2])
        self.deltas_std_ = {
            grp: float(w[3 + i]) for i, grp in enumerate(self.groups_)
        }
        return self

    def predict(self, test_games: pd.DataFrame) -> np.ndarray:
        if self.intercept_ is None or self.shared_slope_std_ is None:
            raise RuntimeError("Model must be fitted before calling predict()")
        X = self._build_design(test_games)
        w = np.array(
            [
                self.intercept_,
                self.context_coef_per_100_,
                self.shared_slope_std_,
                *(self.deltas_std_[grp] for grp in self.groups_),
            ],
            dtype=float,
        )
        return _sigmoid(X @ w)

    def group_slopes_std(self) -> dict[str, float]:
        """Partially pooled slope per 1 SD of training gold diff by league-season."""
        if self.shared_slope_std_ is None:
            raise RuntimeError("Model must be fitted first")
        return {
            grp: self.shared_slope_std_ + self.deltas_std_[grp]
            for grp in self.groups_
        }

    def group_slopes_natural(self) -> dict[str, float]:
        """Partially pooled slope in natural units (per +1k gold or per +1% rel)."""
        if self.gold_sd_ is None:
            raise RuntimeError("Model must be fitted first")
        return {
            grp: slope / self.gold_sd_ for grp, slope in self.group_slopes_std().items()
        }

    def shared_slope_natural(self) -> float:
        if self.shared_slope_std_ is None or self.gold_sd_ is None:
            raise RuntimeError("Model must be fitted first")
        return self.shared_slope_std_ / self.gold_sd_


# ---------------------------------------------------------------------------
# Pre-registered tuning choice rules & verdict evaluation
# ---------------------------------------------------------------------------


def choose_gold_representation(
    ll_raw: float,
    ll_rel: float,
    *,
    tie_tolerance: float = GOLD_TIE_TOLERANCE,
) -> dict[str, Any]:
    """Choice rule 1: choose ``g*`` on minute-15 tuning log loss.

    Takes whichever of ``gold_raw`` (S1r) and ``gold_rel`` (S1q) has lower
    pooled tuning log loss; if ``|ll_raw - ll_rel| < tie_tolerance`` (default
    0.0005), defaults to ``gold_raw``.
    """
    diff_raw_minus_rel = float(ll_raw - ll_rel)
    abs_diff = abs(diff_raw_minus_rel)
    within_tol = abs_diff < float(tie_tolerance)
    if within_tol:
        chosen = "gold_raw"
        reason = (
            f"|LL(S1r) - LL(S1q)| = {abs_diff:.6f} < {tie_tolerance:.4f}; "
            "tie-breaker chooses gold_raw"
        )
    elif ll_rel < ll_raw:
        chosen = "gold_rel"
        reason = (
            f"LL(S1q) = {ll_rel:.6f} < LL(S1r) = {ll_raw:.6f} by "
            f"{diff_raw_minus_rel:.6f} >= {tie_tolerance:.4f}"
        )
    else:
        chosen = "gold_raw"
        reason = (
            f"LL(S1r) = {ll_raw:.6f} < LL(S1q) = {ll_rel:.6f} by "
            f"{-diff_raw_minus_rel:.6f} >= {tie_tolerance:.4f}"
        )
    return {
        "chosen": chosen,
        "ll_raw": float(ll_raw),
        "ll_rel": float(ll_rel),
        "diff_raw_minus_rel": diff_raw_minus_rel,
        "abs_diff": abs_diff,
        "tie_tolerance": float(tie_tolerance),
        "within_tie_tolerance": bool(within_tol),
        "reason": reason,
    }


def select_extra_variables(
    s1_ll: float,
    s2_tuning_lls: Mapping[str, float],
    evaluate_subset_ll: Callable[[Sequence[str]], float],
    *,
    min_gain: float = EXTRA_MIN_GAIN,
    max_vars: int = MAX_EXTRA_VARIABLES,
) -> dict[str, Any]:
    """Choice rule 2: select at most ``max_vars`` extra variables on tuning.

    Ranks ``S2-x`` models by tuning log-loss gain over ``S1``
    (``s1_ll - ll_x`` descending). Walks through candidates whose marginal
    ``S2-x`` gain is at least ``min_gain`` (0.0010), adding them in ranked order
    only if each added variable delivers at least ``min_gain`` incremental
    tuning log-loss improvement over the already selected set.
    """
    ranking: list[dict[str, Any]] = []
    for var, ll_val in s2_tuning_lls.items():
        gain = float(s1_ll - ll_val)
        ranking.append(
            {
                "variable": str(var),
                "tuning_ll": float(ll_val),
                "gain_over_s1": gain,
                "meets_marginal_threshold": bool(gain >= min_gain),
            }
        )
    # Deterministic descending sort by gain, breaking exact ties alphabetically
    ranking.sort(key=lambda r: (-r["gain_over_s1"], r["variable"]))

    selected: list[str] = []
    steps: list[dict[str, Any]] = []
    current_ll = float(s1_ll)

    for row in ranking:
        if len(selected) >= max_vars:
            break
        if not row["meets_marginal_threshold"]:
            continue
        var = row["variable"]
        if not selected:
            cand_ll = row["tuning_ll"]
        else:
            cand_ll = float(evaluate_subset_ll([*selected, var]))
        inc_gain = float(current_ll - cand_ll)
        accepted = bool(inc_gain >= min_gain)
        steps.append(
            {
                "candidate": var,
                "prior_selected": list(selected),
                "prior_ll": current_ll,
                "candidate_ll": cand_ll,
                "incremental_gain": inc_gain,
                "accepted": accepted,
            }
        )
        if accepted:
            selected.append(var)
            current_ll = cand_ll

    return {
        "selected": selected,
        "s1_ll": float(s1_ll),
        "s2_star_ll": current_ll,
        "total_gain_over_s1": float(s1_ll - current_ll),
        "min_gain": float(min_gain),
        "max_vars": int(max_vars),
        "ranking": ranking,
        "steps": steps,
    }


def select_best_penalty(grid_lls: Mapping[float, float]) -> dict[str, Any]:
    """Choice rule 3: choose ridge penalty with lowest pooled tuning log loss.

    On exact ties, chooses the larger penalty (stronger regularization).
    """
    if not grid_lls:
        raise ValueError("grid_lls must not be empty")
    items = sorted(
        ((float(lam), float(ll)) for lam, ll in grid_lls.items()),
        key=lambda kv: (kv[1], -kv[0]),
    )
    best_lam, best_ll = items[0]
    return {
        "best_lambda": best_lam,
        "best_tuning_ll": best_ll,
        "grid": [
            {"lambda": float(lam), "tuning_ll": float(ll)}
            for lam, ll in sorted(grid_lls.items(), key=lambda kv: float(kv[0]))
        ],
    }


def evaluate_verdict(
    ll_diff_boot: Mapping[str, Any],
    cal_slope: float | None,
    *,
    qualified: bool = True,
    unqualified_reason: str = "no variable qualified on tuning",
    slope_bounds: tuple[float, float] = CALIBRATION_SLOPE_BOUNDS,
) -> str:
    """Pre-registered PROTOCOL.md §5/§7 verdict rule for a claim.

    ``ll_diff_boot`` is the paired series bootstrap of ``LL(cand) - LL(base)``
    (negative values mean the candidate beats the baseline).
    """
    if not qualified:
        return f"not supported ({unqualified_reason})"

    ci_high = float(ll_diff_boot["ci_high"])
    if ci_high < 0.0:
        if (
            cal_slope is not None
            and not math.isnan(float(cal_slope))
            and slope_bounds[0] <= float(cal_slope) <= slope_bounds[1]
        ):
            return "supported"
        return "inconclusive"
    return "not supported"


# ---------------------------------------------------------------------------
# Scoring, paired bootstrap, information share, calibration, slope spread
# ---------------------------------------------------------------------------


def assert_identical_game_sets(
    preds_by_model: Mapping[str, pd.DataFrame],
) -> None:
    """Verify every model's prediction table covers the exact same game keys."""
    names = list(preds_by_model.keys())
    if len(names) < 2:
        return
    ref_name = names[0]
    ref_keys = (
        preds_by_model[ref_name][list(GAME_KEY_COLS)]
        .astype(str)
        .reset_index(drop=True)
    )
    for name in names[1:]:
        cur_keys = (
            preds_by_model[name][list(GAME_KEY_COLS)]
            .astype(str)
            .reset_index(drop=True)
        )
        if not ref_keys.equals(cur_keys):
            raise AssertionError(
                f"Game set mismatch between {ref_name!r} (n={len(ref_keys)}) "
                f"and {name!r} (n={len(cur_keys)})"
            )


def score_predictions(df: pd.DataFrame) -> dict[str, Any]:
    """Game-level metrics for a prediction DataFrame (outcome, prediction, series_id)."""
    y = df["outcome"].to_numpy(dtype=float)
    p = df["prediction"].to_numpy(dtype=float)
    cal = calibration_intercept_slope(y, p)
    return {
        "n_games": int(len(df)),
        "n_series": int(df["series_id"].nunique()),
        "blue_win_rate": float(np.mean(y)),
        "mean_pred": float(np.mean(p)),
        "log_loss": log_loss(y, p),
        "brier": brier_score(y, p),
        "cal_intercept": _clean_float(cal["intercept"]),
        "cal_slope": _clean_float(cal["slope"]),
    }


def compare_predictions_paired(
    df_cand: pd.DataFrame,
    df_base: pd.DataFrame,
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired whole-series bootstrap of candidate minus baseline (and gain)."""
    assert_identical_game_sets({"cand": df_cand, "base": df_base})
    ll_c = per_game_log_loss(df_cand["outcome"], df_cand["prediction"])
    ll_b = per_game_log_loss(df_base["outcome"], df_base["prediction"])
    br_c = per_game_brier_score(df_cand["outcome"], df_cand["prediction"])
    br_b = per_game_brier_score(df_base["outcome"], df_base["prediction"])

    ll_boot = paired_series_bootstrap(
        df_cand["series_id"],
        ll_c,
        ll_b,
        n_resamples=n_resamples,
        seed=seed,
    )
    br_boot = paired_series_bootstrap(
        df_cand["series_id"],
        br_c,
        br_b,
        n_resamples=n_resamples,
        seed=seed,
    )
    return {
        "n_games": int(len(df_cand)),
        "n_series": int(df_cand["series_id"].nunique()),
        "ll_cand": float(np.mean(ll_c)),
        "ll_base": float(np.mean(ll_b)),
        "ll_diff": ll_boot,  # cand - base (negative = cand better)
        "ll_gain": {
            "point_estimate": -float(ll_boot["point_estimate"]),
            "ci_low": -float(ll_boot["ci_high"]),
            "ci_high": -float(ll_boot["ci_low"]),
            "std_error": float(ll_boot["std_error"]),
        },
        "brier_cand": float(np.mean(br_c)),
        "brier_base": float(np.mean(br_b)),
        "brier_diff": br_boot,
        "brier_gain": {
            "point_estimate": -float(br_boot["point_estimate"]),
            "ci_low": -float(br_boot["ci_high"]),
            "ci_high": -float(br_boot["ci_low"]),
            "std_error": float(br_boot["std_error"]),
        },
    }


def score_and_compare_by_subgroups(
    df_cand: pd.DataFrame,
    df_base: pd.DataFrame,
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute overall, per-season, and per-league-group paired comparisons."""
    out: dict[str, Any] = {
        "overall": compare_predictions_paired(
            df_cand, df_base, n_resamples=n_resamples, seed=seed
        ),
        "by_season": {},
        "by_league_group": {},
    }
    if "season" in df_cand.columns:
        for season in sorted(df_cand["season"].astype(str).unique()):
            mask = df_cand["season"].astype(str) == season
            if int(mask.sum()) == 0:
                continue
            out["by_season"][season] = compare_predictions_paired(
                df_cand.loc[mask].reset_index(drop=True),
                df_base.loc[mask].reset_index(drop=True),
                n_resamples=n_resamples,
                seed=seed,
            )
    if "league_group" in df_cand.columns:
        for lg in LEAGUE_GROUPS:
            mask = df_cand["league_group"].astype(str) == lg
            if int(mask.sum()) == 0:
                continue
            out["by_league_group"][lg] = compare_predictions_paired(
                df_cand.loc[mask].reset_index(drop=True),
                df_base.loc[mask].reset_index(drop=True),
                n_resamples=n_resamples,
                seed=seed,
            )
    return out


def compute_information_share(
    s0_preds_by_cp: Mapping[int, pd.DataFrame],
    s1_preds_by_cp: Mapping[int, pd.DataFrame],
    *,
    reference_cp: int = 20,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[int, dict[str, Any]]:
    """Compute information share ``(LL_S0 - LL_S1)_t / (LL_S0 - LL_S1)_ref``.

    Uses whole-series resampling with the same seed so numerator and denominator
    are paired on the exact same series draws.
    """
    if reference_cp not in s0_preds_by_cp or reference_cp not in s1_preds_by_cp:
        raise ValueError(f"reference_cp={reference_cp} missing from predictions")

    all_tables = {f"S0_{cp}": df for cp, df in s0_preds_by_cp.items()}
    all_tables.update({f"S1_{cp}": df for cp, df in s1_preds_by_cp.items()})
    assert_identical_game_sets(all_tables)

    ref_s0 = s0_preds_by_cp[reference_cp]
    ref_s1 = s1_preds_by_cp[reference_cp]
    series_arr = ref_s0["series_id"].astype(str).to_numpy()
    uniq_series = np.unique(series_arr)
    n_series = len(uniq_series)
    series_to_idx = {s: i for i, s in enumerate(uniq_series)}
    s_codes = np.array([series_to_idx[s] for s in series_arr], dtype=int)
    n_games_per_series = np.bincount(s_codes, minlength=n_series).astype(float)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_series, size=(n_resamples, n_series))
    mult = np.zeros((n_resamples, n_series), dtype=float)
    row_idx = np.repeat(np.arange(n_resamples), n_series)
    np.add.at(mult, (row_idx, draws.ravel()), 1.0)
    denom_games = mult @ n_games_per_series

    ref_gain_per_game = per_game_log_loss(ref_s0["outcome"], ref_s0["prediction"]) - per_game_log_loss(
        ref_s1["outcome"], ref_s1["prediction"]
    )
    ref_sum_by_s = np.bincount(s_codes, weights=ref_gain_per_game, minlength=n_series)
    ref_gain_point = float(np.mean(ref_gain_per_game))
    ref_gain_boot = (mult @ ref_sum_by_s) / denom_games

    results: dict[int, dict[str, Any]] = {}
    for cp in sorted(s1_preds_by_cp.keys()):
        d0 = s0_preds_by_cp[cp]
        d1 = s1_preds_by_cp[cp]
        gain_per_game = per_game_log_loss(d0["outcome"], d0["prediction"]) - per_game_log_loss(
            d1["outcome"], d1["prediction"]
        )
        gain_point = float(np.mean(gain_per_game))
        if cp == reference_cp:
            results[cp] = {
                "minute": int(cp),
                "n_games": int(len(d1)),
                "n_series": int(n_series),
                "ll_gain_over_s0": gain_point,
                "reference_ll_gain": ref_gain_point,
                "info_share": 1.0,
                "ci_low": 1.0,
                "ci_high": 1.0,
            }
            continue

        sum_by_s = np.bincount(s_codes, weights=gain_per_game, minlength=n_series)
        gain_boot = (mult @ sum_by_s) / denom_games
        valid = np.abs(ref_gain_boot) > 1e-12
        share_boot = gain_boot[valid] / ref_gain_boot[valid]
        share_point = gain_point / ref_gain_point if abs(ref_gain_point) > 1e-12 else float("nan")
        results[cp] = {
            "minute": int(cp),
            "n_games": int(len(d1)),
            "n_series": int(n_series),
            "ll_gain_over_s0": gain_point,
            "reference_ll_gain": ref_gain_point,
            "info_share": _clean_float(share_point),
            "ci_low": _clean_float(float(np.quantile(share_boot, 0.025))) if share_boot.size else None,
            "ci_high": _clean_float(float(np.quantile(share_boot, 0.975))) if share_boot.size else None,
        }
    return results


def estimate_league_season_slopes(
    df_cp: pd.DataFrame,
    gold_col: str,
    ridge_lambda: float,
    *,
    group_col: str = "league_season",
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Descriptive league-season slope estimates and heterogeneity spread from H.

    Fits ``PartiallyPooledSlopeModel(gold_col, ridge_lambda)`` on the provided
    development games (never vault) and computes whole-series bootstrap 95% CIs
    for each league-season slope and for the across-group spread (SD, range,
    coefficient of variation, and max/min ratio — all comparable between raw
    and relative gold). Also records unpenalized within-group slopes for
    comparison.
    """
    _assert_no_vault(df_cp, "estimate_league_season_slopes")

    model = PartiallyPooledSlopeModel(
        gold_col=gold_col, ridge_lambda=ridge_lambda, group_col=group_col
    ).fit(df_cp)
    groups = list(model.groups_)
    pooled_std = model.group_slopes_std()
    pooled_nat = model.group_slopes_natural()
    shared_std = float(model.shared_slope_std_)
    shared_nat = float(model.shared_slope_natural())
    gold_sd = float(model.gold_sd_)

    # Unpenalized within-group slopes (for reference alongside partially pooled)
    unpooled_nat: dict[str, float] = {}
    unpooled_std: dict[str, float] = {}
    counts: dict[str, dict[str, int]] = {}
    for grp in groups:
        sub = df_cp[df_cp[group_col].astype(str) == grp]
        counts[grp] = {
            "n_games": int(len(sub)),
            "n_series": int(sub["series_id"].nunique()),
        }
        m_grp = ConditionalStateLogisticModel([gold_col], ridge_lambda=0.0).fit(sub)
        nat_b = float(m_grp.coef_natural_[gold_col])
        unpooled_nat[grp] = nat_b
        unpooled_std[grp] = nat_b * gold_sd

    def _spread_stats(slope_map: Mapping[str, float]) -> dict[str, float]:
        vals = np.array([slope_map[g] for g in groups], dtype=float)
        mean_v = float(np.mean(vals))
        sd_v = float(np.std(vals, ddof=0))
        rng_v = float(np.max(vals) - np.min(vals))
        min_v = float(np.min(vals))
        max_v = float(np.max(vals))
        return {
            "sd": sd_v,
            "range": rng_v,
            "cv": sd_v / abs(mean_v) if abs(mean_v) > 1e-12 else float("nan"),
            "max_min_ratio": max_v / min_v if min_v > 1e-12 else float("nan"),
        }

    point_spread_std = _spread_stats(pooled_std)
    point_spread_nat = _spread_stats(pooled_nat)
    unpooled_spread_std = _spread_stats(unpooled_std)

    # Whole-series bootstrap for H slopes and spread
    series_ids = df_cp["series_id"].astype(str).to_numpy()
    uniq_series = np.unique(series_ids)
    n_series = len(uniq_series)
    rows_by_series = [np.flatnonzero(series_ids == s) for s in uniq_series]
    rng = np.random.default_rng(seed)

    boot_std: dict[str, list[float]] = {g: [] for g in groups}
    boot_nat: dict[str, list[float]] = {g: [] for g in groups}
    boot_sd_std: list[float] = []
    boot_cv: list[float] = []
    boot_range_std: list[float] = []
    boot_ratio: list[float] = []

    for _ in range(n_resamples):
        drawn = rng.integers(0, n_series, size=n_series)
        idx = np.concatenate([rows_by_series[i] for i in drawn])
        sub_b = df_cp.iloc[idx]
        if sub_b["blue_won"].nunique() < 2:
            continue
        try:
            mb = PartiallyPooledSlopeModel(
                gold_col=gold_col, ridge_lambda=ridge_lambda, group_col=group_col
            ).fit(sub_b)
        except (ValueError, RuntimeError):
            continue
        s_std = mb.group_slopes_std()
        s_nat = mb.group_slopes_natural()
        if set(s_std.keys()) != set(groups):
            continue
        for g in groups:
            boot_std[g].append(s_std[g])
            boot_nat[g].append(s_nat[g])
        sp = _spread_stats(s_std)
        boot_sd_std.append(sp["sd"])
        boot_range_std.append(sp["range"])
        if not math.isnan(sp["cv"]):
            boot_cv.append(sp["cv"])
        if not math.isnan(sp["max_min_ratio"]):
            boot_ratio.append(sp["max_min_ratio"])

    def _ci(arr: list[float]) -> tuple[float | None, float | None]:
        if not arr:
            return None, None
        a = np.asarray(arr, dtype=float)
        return float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))

    group_rows: list[dict[str, Any]] = []
    for grp in groups:
        ci_std = _ci(boot_std[grp])
        ci_nat = _ci(boot_nat[grp])
        group_rows.append(
            {
                "league_season": grp,
                "n_games": counts[grp]["n_games"],
                "n_series": counts[grp]["n_series"],
                "pooled_slope_std": pooled_std[grp],
                "pooled_slope_std_ci_low": ci_std[0],
                "pooled_slope_std_ci_high": ci_std[1],
                "pooled_slope_natural": pooled_nat[grp],
                "pooled_slope_natural_ci_low": ci_nat[0],
                "pooled_slope_natural_ci_high": ci_nat[1],
                "delta_std": model.deltas_std_[grp],
                "unpooled_slope_std": unpooled_std[grp],
                "unpooled_slope_natural": unpooled_nat[grp],
            }
        )

    sd_ci = _ci(boot_sd_std)
    range_ci = _ci(boot_range_std)
    cv_ci = _ci(boot_cv)
    ratio_ci = _ci(boot_ratio)

    return {
        "gold_col": gold_col,
        "ridge_lambda": float(ridge_lambda),
        "n_games": int(len(df_cp)),
        "n_series": int(n_series),
        "gold_sd": gold_sd,
        "shared_slope_std": shared_std,
        "shared_slope_natural": shared_nat,
        "groups": group_rows,
        "spread_std": {
            "sd": point_spread_std["sd"],
            "sd_ci_low": sd_ci[0],
            "sd_ci_high": sd_ci[1],
            "range": point_spread_std["range"],
            "range_ci_low": range_ci[0],
            "range_ci_high": range_ci[1],
            "cv": _clean_float(point_spread_std["cv"]),
            "cv_ci_low": cv_ci[0],
            "cv_ci_high": cv_ci[1],
            "max_min_ratio": _clean_float(point_spread_std["max_min_ratio"]),
            "max_min_ratio_ci_low": ratio_ci[0],
            "max_min_ratio_ci_high": ratio_ci[1],
        },
        "spread_natural": {
            "sd": point_spread_nat["sd"],
            "range": point_spread_nat["range"],
        },
        "unpooled_spread_std": unpooled_spread_std,
    }


def calibration_bin_table(
    preds_df: pd.DataFrame,
    *,
    n_bins: int = 10,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Compute equal-count (quantile) calibration bins with series-bootstrap CIs."""
    df = preds_df.copy().reset_index(drop=True)
    y = df["outcome"].to_numpy(dtype=float)
    p = df["prediction"].to_numpy(dtype=float)
    s_ids = df["series_id"].astype(str).to_numpy()

    # Quantile bins (duplicates='drop' avoids errors if ties occur)
    bin_codes = pd.qcut(p, q=n_bins, labels=False, duplicates="drop")
    rows: list[dict[str, Any]] = []
    for b in sorted(pd.unique(bin_codes)):
        mask = bin_codes == b
        y_b = y[mask]
        p_b = p[mask]
        s_b = s_ids[mask]
        boot = paired_series_bootstrap(
            s_b, y_b, np.zeros_like(y_b), n_resamples=n_resamples, seed=seed
        )
        rows.append(
            {
                "bin": int(b) + 1,
                "n_games": int(mask.sum()),
                "n_series": int(len(np.unique(s_b))),
                "pred_min": float(np.min(p_b)),
                "pred_max": float(np.max(p_b)),
                "mean_pred": float(np.mean(p_b)),
                "obs_rate": float(np.mean(y_b)),
                "obs_ci_low": float(boot["ci_low"]),
                "obs_ci_high": float(boot["ci_high"]),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Full ladder evaluation on a single checkpoint
# ---------------------------------------------------------------------------


def evaluate_ladder_at_checkpoint(
    df_cp: pd.DataFrame,
    assignment: pd.DataFrame,
    *,
    gold_star: str,
    extra_vars: Sequence[str],
    lambda_s3: float,
    lambda_h: float,
    splits: Sequence[str] = ("tuning", "confirmation"),
) -> dict[str, pd.DataFrame]:
    """Run the full A2b ladder on rolling-origin folds at one checkpoint.

    Returns a mapping ``model_name -> prediction DataFrame`` and verifies
    identical game sets across all models.
    """
    _assert_no_vault(df_cp, "evaluate_ladder_at_checkpoint")

    factories: dict[str, Callable[[], Any]] = {
        "S0": lambda: ConditionalStateLogisticModel((), ridge_lambda=0.0, name="S0"),
        "S1r": lambda: ConditionalStateLogisticModel(
            ("gold_raw",), ridge_lambda=0.0, name="S1r"
        ),
        "S1q": lambda: ConditionalStateLogisticModel(
            ("gold_rel",), ridge_lambda=0.0, name="S1q"
        ),
    }

    preds: dict[str, pd.DataFrame] = {}
    for name, factory in factories.items():
        preds[name] = evaluate_model_on_folds(factory, df_cp, assignment, splits=splits)

    # S1 is identically S1r or S1q depending on g*
    preds["S1"] = preds["S1r" if gold_star == "gold_raw" else "S1q"].copy()

    # S2-x for each non-gold variable x
    for var in EXTRA_VARIABLES:
        preds[f"S2-{var}"] = evaluate_model_on_folds(
            lambda v=var: ConditionalStateLogisticModel(
                (gold_star, v), ridge_lambda=0.0, name=f"S2-{v}"
            ),
            df_cp,
            assignment,
            splits=splits,
        )

    # S2*
    extra_tuple = tuple(extra_vars)
    if not extra_tuple:
        preds["S2*"] = preds["S1"].copy()
    elif len(extra_tuple) == 1:
        preds["S2*"] = preds[f"S2-{extra_tuple[0]}"].copy()
    else:
        preds["S2*"] = evaluate_model_on_folds(
            lambda cols=(gold_star, *extra_tuple): ConditionalStateLogisticModel(
                cols, ridge_lambda=0.0, name="S2*"
            ),
            df_cp,
            assignment,
            splits=splits,
        )

    # S3: context + g* + all 8 non-gold variables, ridge-penalized
    s3_cols = (gold_star, *EXTRA_VARIABLES)
    preds["S3"] = evaluate_model_on_folds(
        lambda: ConditionalStateLogisticModel(
            s3_cols, ridge_lambda=lambda_s3, name="S3"
        ),
        df_cp,
        assignment,
        splits=splits,
    )

    # H: partially pooled league-season gold slopes (using g*)
    preds["H"] = evaluate_model_on_folds(
        lambda: PartiallyPooledSlopeModel(
            gold_col=gold_star, ridge_lambda=lambda_h, name="H"
        ),
        df_cp,
        assignment,
        splits=splits,
    )

    assert_identical_game_sets(preds)
    return preds


# ---------------------------------------------------------------------------
# Plotting helpers for A2b_scorecard.ipynb
# ---------------------------------------------------------------------------


def plot_scorecard_gains(
    summary: Mapping[str, Any],
    *,
    split: str = "confirmation",
    checkpoints: Sequence[int] = CHECKPOINTS,
    subtitle: str | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot log-loss gain over S1 (and S1 gain over S0) across steps & minutes."""
    cp_list = [int(c) for c in checkpoints]
    fig, axes = plt.subplots(
        1, len(cp_list), figsize=(5.2 * len(cp_list), 5.6), sharey=True
    )
    if len(cp_list) == 1:
        axes = np.array([axes])

    # Steps shown relative to S1 (with S1 vs S0 highlighted at the top)
    steps_order = [
        ("S1 vs. S0", "S1_vs_S0"),
        ("S1q vs. S1r", "S1q_vs_S1r"),
        ("S2* vs. S1", "S2*_vs_S1"),
        ("S3 vs. S1", "S3_vs_S1"),
        ("H vs. S1", "H_vs_S1"),
        *[(f"S2-{v} vs. S1", f"S2-{v}_vs_S1") for v in EXTRA_VARIABLES],
    ]

    for ax, cp in zip(axes, cp_list):
        cp_block = summary["checkpoints"][str(cp)][split]
        comps = cp_block["comparisons"]
        y_pos = np.arange(len(steps_order))
        labels = [lbl for lbl, _ in steps_order]

        for i, (lbl, key) in enumerate(steps_order):
            c = comps[key]["overall"]["ll_gain"]
            pt = c["point_estimate"]
            lo = c["ci_low"]
            hi = c["ci_high"]
            if key == "S1_vs_S0":
                color = "#1f77b4"
                marker = "D"
            elif key in ("S2*_vs_S1", "S3_vs_S1", "H_vs_S1"):
                color = "#d95f02"
                marker = "s"
            elif key == "S1q_vs_S1r":
                color = "#2ca02c"
                marker = "^"
            else:
                color = "#555555"
                marker = "o"
            ax.errorbar(
                pt,
                i,
                xerr=[[pt - lo], [hi - pt]],
                fmt=marker,
                color=color,
                capsize=3,
                markersize=6,
                linewidth=1.5,
            )

        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
        ax.axhline(4.5, color="#cccccc", linestyle=":", linewidth=1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Log-loss gain (positive = better)")
        n_g = cp_block["metrics"]["S1"]["overall"]["n_games"]
        n_s = cp_block["metrics"]["S1"]["overall"]["n_series"]
        tag = " [PRIMARY]" if cp == PRIMARY_CHECKPOINT else ""
        ax.set_title(f"Minute {cp}{tag}\n(n={n_g} games, {n_s} series)", fontsize=10)
        ax.grid(axis="x", alpha=0.25)

    default_sub = (
        f"Conditional win models ({split.title()} blocks) | "
        "Paired 95% whole-series bootstrap CI (2,000 resamples, seed 42) | Vault: EXCLUDED"
    )
    fig.suptitle(
        "A2b Early-State Information Scorecard: Log-Loss Gain by Step and Checkpoint",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.text(0.5, 0.925, subtitle or default_sub, ha="center", va="top", fontsize=9, color="#444444")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.89])
    return fig, axes


def plot_s1_calibration(
    preds_m15: pd.DataFrame,
    *,
    n_bins: int = 10,
    subtitle: str | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Reliability diagram for S1 at minute 15 with bin counts and 95% series CIs."""
    bin_df = calibration_bin_table(preds_m15, n_bins=n_bins)
    metrics = score_predictions(preds_m15)

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#666666", linewidth=1.2, label="Perfect calibration")

    yerr_lo = np.maximum(0.0, bin_df["obs_rate"] - bin_df["obs_ci_low"])
    yerr_hi = np.maximum(0.0, bin_df["obs_ci_high"] - bin_df["obs_rate"])
    ax.errorbar(
        bin_df["mean_pred"],
        bin_df["obs_rate"],
        yerr=[yerr_lo, yerr_hi],
        fmt="o-",
        color="#1f77b4",
        capsize=3.5,
        linewidth=1.5,
        markersize=6.5,
        label="S1 quantile bins (95% series CI)",
    )
    for _, row in bin_df.iterrows():
        ax.annotate(
            f"n={int(row['n_games'])}",
            (row["mean_pred"], row["obs_rate"]),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8,
            color="#222222",
        )

    # Per-season calibration stats in inset box if both seasons exist
    box_lines = [
        f"Overall (n={metrics['n_games']} games, {metrics['n_series']} series)",
        f"Log loss: {metrics['log_loss']:.4f} | Brier: {metrics['brier']:.4f}",
        f"Intercept: {metrics['cal_intercept']:+.3f} | Slope: {metrics['cal_slope']:.3f}",
    ]
    if "season" in preds_m15.columns:
        for season in sorted(preds_m15["season"].astype(str).unique()):
            sub = preds_m15[preds_m15["season"].astype(str) == season]
            sm = score_predictions(sub)
            box_lines.append(
                f"{season} (n={sm['n_games']}): LL={sm['log_loss']:.4f}, slope={sm['cal_slope']:.3f}"
            )
    ax.text(
        0.03,
        0.97,
        "\n".join(box_lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f7f7f7", "edgecolor": "#bbbbbb"},
    )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Predicted P(blue wins | context, gold at min 15)")
    ax.set_ylabel("Observed blue win rate")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.25)

    default_sub = (
        f"Conditional model S1 at minute 15 | Level: game | n={metrics['n_games']} games "
        f"({metrics['n_series']} series) | Confirmation blocks 6–9 | Vault: EXCLUDED"
    )
    _apply_titles(ax, "Calibration of S1 (Context + Gold) at Minute 15", subtitle or default_sub)
    fig.tight_layout()
    return fig, ax


def plot_league_season_slopes_raw_vs_rel(
    slope_raw: Mapping[str, Any],
    slope_rel: Mapping[str, Any],
    *,
    subtitle: str | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Compare partially pooled league-season slopes from H: raw vs. relative gold."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)

    panels = [
        (axes[0], slope_raw, "Raw gold diff (H-raw)", "per +1k g"),
        (axes[1], slope_rel, "Relative gold diff (H-rel)", "per +1%"),
    ]

    for ax, data, title, nat_unit in panels:
        groups = data["groups"]
        y_pos = np.arange(len(groups))
        labels = [
            f"{g['league_season']} (n={g['n_games']})" for g in groups
        ]
        shared = data["shared_slope_std"]
        ax.axvline(
            shared,
            color="#333333",
            linestyle="--",
            linewidth=1.2,
            label=f"Shared slope ({shared:.3f})",
        )

        x_lo_all: list[float] = [shared]
        x_hi_all: list[float] = [shared]
        for i, g in enumerate(groups):
            lg = g["league_season"].split("_")[0]
            color = LEAGUE_COLORS.get(lg, "#1f77b4")
            pt = g["pooled_slope_std"]
            lo = g["pooled_slope_std_ci_low"]
            hi = g["pooled_slope_std_ci_high"]
            x_lo_all.append(lo if lo is not None else pt)
            x_hi_all.append(hi if hi is not None else pt)
            x_lo_all.append(g["unpooled_slope_std"])
            x_hi_all.append(g["unpooled_slope_std"])
            xerr = (
                [[max(0.0, pt - lo)], [max(0.0, hi - pt)]]
                if lo is not None and hi is not None
                else None
            )
            ax.errorbar(
                pt,
                i,
                xerr=xerr,
                fmt="o",
                color=color,
                capsize=4,
                markersize=7,
                linewidth=1.6,
                label="Partially pooled H (95% series CI)" if i == 0 else None,
            )
            ax.scatter(
                [g["unpooled_slope_std"]],
                [i],
                marker="x",
                color=color,
                alpha=0.65,
                s=48,
                zorder=3,
                label="Unpooled within-group" if i == 0 else None,
            )
            ax.annotate(
                f"{g['pooled_slope_natural']:.2f} {nat_unit}",
                (hi if hi is not None else pt, i),
                textcoords="offset points",
                xytext=(6, 0),
                va="center",
                fontsize=8.2,
                color="#333333",
            )

        x_min = min(x_lo_all)
        x_max = max(x_hi_all)
        span = max(0.2, x_max - x_min)
        ax.set_xlim(x_min - 0.08 * span, x_max + 0.36 * span)
        ax.set_ylim(-0.6, len(groups) - 0.4)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Partially pooled log-odds slope per +1 SD gold diff")

        sp = data["spread_std"]
        ax.set_title(
            f"{title} (λ = {data['ridge_lambda']:g})\n"
            f"SD(β_std) = {sp['sd']:.3f} [{sp['sd_ci_low']:.3f}, {sp['sd_ci_high']:.3f}] | "
            f"CV = {sp['cv']:.3f} | Max/Min = {sp['max_min_ratio']:.2f}×",
            fontsize=9.5,
        )
        ax.grid(axis="x", alpha=0.25)

    axes[0].invert_yaxis()
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="lower center",
        ncol=3,
        frameon=True,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.01),
    )

    default_sub = (
        f"Descriptive H slopes at minute 15 (blocks 1–9, n={slope_raw['n_games']} games, "
        f"{slope_raw['n_series']} series) | 95% whole-series bootstrap CI | Vault: EXCLUDED"
    )
    fig.suptitle(
        "Partially Pooled League-Season Gold Slopes (Model H): Raw vs. Relative Gold",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.925,
        subtitle or default_sub,
        ha="center",
        va="top",
        fontsize=9,
        color="#444444",
    )
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 0.89])
    return fig, axes
