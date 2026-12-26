"""Benchmark models and rolling-origin fold evaluation harness (PROTOCOL.md §4, §6).

Three benchmarks that predict P(blue wins):
1. ``ConstantHalfModel``: constant 0.5.
2. ``BlueSideRateModel``: empirical blue-side win rate in the training games.
3. ``V0RetrainedModel``: ``src.pricing_v0.build_model`` fitted on training
   games' pick rows only, scored with the exact v0 ``price_draft`` formula.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from src import pricing_v0
from src.research.splits import (
    GAME_KEY_COLS,
    SCORED_SPLITS,
    get_training_games_for_block,
)


class BinaryWinModel(Protocol):
    """Minimal interface for models evaluated by ``evaluate_model_on_folds``."""

    def fit(self, train_games: pd.DataFrame) -> BinaryWinModel: ...

    def predict(self, test_games: pd.DataFrame) -> np.ndarray: ...


def make_game_key_str(df: pd.DataFrame) -> pd.Series:
    """Format (series_id, session, game_id) as ``series_id|session|game_id``."""
    missing = set(GAME_KEY_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing game key columns: {sorted(missing)}")
    return df[list(GAME_KEY_COLS)].astype(str).agg("|".join, axis=1)


class ConstantHalfModel:
    """Benchmark 1: always predicts P(blue wins) = 0.5."""

    name: str = "constant_50"

    def fit(self, train_games: pd.DataFrame) -> ConstantHalfModel:
        if train_games.empty:
            raise ValueError("train_games must not be empty")
        return self

    def predict(self, test_games: pd.DataFrame) -> np.ndarray:
        return np.full(len(test_games), 0.5, dtype=float)


class BlueSideRateModel:
    """Benchmark 2: empirical blue-side win rate in the training games."""

    name: str = "blue_side_rate"

    def __init__(self) -> None:
        self.blue_win_rate_: float | None = None

    def fit(self, train_games: pd.DataFrame) -> BlueSideRateModel:
        if train_games.empty:
            raise ValueError("train_games must not be empty")
        if "blue_won" not in train_games.columns:
            raise ValueError("train_games must contain column 'blue_won'")
        self.blue_win_rate_ = float(train_games["blue_won"].astype(float).mean())
        return self

    def predict(self, test_games: pd.DataFrame) -> np.ndarray:
        if self.blue_win_rate_ is None:
            raise RuntimeError("Model must be fitted before calling predict()")
        return np.full(len(test_games), self.blue_win_rate_, dtype=float)


class V0RetrainedModel:
    """Benchmark 3: v0 pricing engine retrained strictly on each fold's training games.

    Uses ``pricing_v0.build_model`` on pick rows filtered to the training games,
    then scores test games with the exact ``pricing_v0`` blue-win formula:
    ``inv_logit(logit(blue_win_rate) + RATING_WEIGHT * (blue_sum - red_sum))``.
    """

    name: str = "v0_retrained"

    def __init__(
        self,
        pick_rows: pd.DataFrame | None = None,
        *,
        derived_dir: Path | str | None = None,
    ) -> None:
        if pick_rows is None:
            self._pick_rows = pricing_v0.load_pick_rows(
                derived_dir if derived_dir is not None else pricing_v0.DERIVED_DIR
            )
        else:
            self._pick_rows = pick_rows

        required = {"game", "champion", "side", "won", "behind"}
        missing = required - set(self._pick_rows.columns)
        if missing:
            raise ValueError(f"pick_rows missing required columns: {sorted(missing)}")

        self._picks_by_game: dict[str, tuple[list[str], list[str]]] = {}
        for game_str, grp in self._pick_rows.groupby("game", sort=False):
            blue_picks = grp.loc[grp["side"] == "blue", "champion"].tolist()
            red_picks = grp.loc[grp["side"] == "red", "champion"].tolist()
            self._picks_by_game[str(game_str)] = (blue_picks, red_picks)

        self.model_: dict[str, Any] | None = None

    def fit(self, train_games: pd.DataFrame) -> V0RetrainedModel:
        if train_games.empty:
            raise ValueError("train_games must not be empty")
        train_keys = set(make_game_key_str(train_games))
        train_picks = self._pick_rows[self._pick_rows["game"].isin(train_keys)]
        if train_picks.empty:
            raise ValueError("No pick rows matched train_games")
        self.model_ = pricing_v0.build_model(train_picks)
        return self

    def predict(self, test_games: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Model must be fitted before calling predict()")
        base_logit = pricing_v0.logit(self.model_["blue_win_rate"])
        win_ratings: dict[str, float] = self.model_["win"]
        weight = pricing_v0.RATING_WEIGHT

        preds = np.empty(len(test_games), dtype=float)
        for idx, game_str in enumerate(make_game_key_str(test_games)):
            if game_str not in self._picks_by_game:
                raise KeyError(f"Test game {game_str!r} not found in pick_rows")
            blue_picks, red_picks = self._picks_by_game[game_str]
            blue_sum = sum(win_ratings.get(c, 0.0) for c in blue_picks)
            red_sum = sum(win_ratings.get(c, 0.0) for c in red_picks)
            preds[idx] = pricing_v0.inv_logit(base_logit + weight * (blue_sum - red_sum))
        return preds


def load_draft_universe_games(
    derived_dir: Path | str = pricing_v0.DERIVED_DIR,
) -> pd.DataFrame:
    """Load Draft-universe games (``draft_eligible == True``) with ``blue_won``."""
    derived_path = Path(derived_dir)
    flags = pd.read_parquet(derived_path / "quality_flags.parquet")
    eligible = flags.loc[flags["draft_eligible"], list(GAME_KEY_COLS)]
    games = pd.read_parquet(derived_path / "games.parquet").merge(
        eligible, on=list(GAME_KEY_COLS), how="inner"
    )
    games["blue_won"] = (games["winner_team_id"] == games["blue_team_id"]).astype(float)
    return games.reset_index(drop=True)


def evaluate_model_on_folds(
    model_factory: Callable[[], BinaryWinModel],
    games: pd.DataFrame,
    assignment: pd.DataFrame,
    *,
    splits: Sequence[str] = SCORED_SPLITS,
) -> pd.DataFrame:
    """Train and predict per scored development block, returning one row per game.

    Never scores vault games (``PROTOCOL.md`` §3). For each scored block, the
    training set comes strictly from ``get_training_games_for_block(assignment, block)``
    intersected with ``games`` (preserving the exact F1 block start date cutoff).

    Parameters
    ----------
    model_factory:
        Zero-argument callable returning a fresh unfitted model with ``fit`` and
        ``predict``.
    games:
        Game-level DataFrame for the target universe (e.g. Draft universe),
        containing ``(series_id, session, game_id)`` and ``blue_won``.
    assignment:
        Split assignment table produced by ``src.research.splits``.
    splits:
        Subset of ``("tuning", "confirmation")`` to score.

    Returns
    -------
    pd.DataFrame
        One row per scored game with columns: ``series_id``, ``session``,
        ``game_id``, ``block``, ``split``, ``league_group``, (``season`` if
        present in ``games``), ``prediction``, ``outcome``.
    """
    invalid = set(splits) - set(SCORED_SPLITS)
    if invalid:
        raise ValueError(
            f"Invalid splits {sorted(invalid)}; only scored development splits "
            f"{SCORED_SPLITS} are allowed (never the vault)."
        )

    required_game_cols = set(GAME_KEY_COLS) | {"blue_won"}
    missing = required_game_cols - set(games.columns)
    if missing:
        raise ValueError(f"games missing required columns: {sorted(missing)}")

    if games.duplicated(subset=list(GAME_KEY_COLS)).any():
        raise ValueError(f"Duplicate game keys found in games on {GAME_KEY_COLS}")

    scored_rows = assignment[assignment["split"].isin(splits)]
    scored_blocks = sorted(int(b) for b in scored_rows["block"].dropna().unique())
    if not scored_blocks:
        raise ValueError(f"No scored blocks found for splits={splits!r}")

    has_season = "season" in games.columns
    chunks: list[pd.DataFrame] = []

    for block in scored_blocks:
        train_keys = get_training_games_for_block(assignment, block)[list(GAME_KEY_COLS)]
        test_meta = assignment.loc[
            assignment["block"] == block,
            [*GAME_KEY_COLS, "block", "split", "league_group"],
        ].rename(
            columns={
                "block": "_eval_block",
                "split": "_eval_split",
                "league_group": "_eval_league_group",
            }
        )

        train_df = games.merge(train_keys, on=list(GAME_KEY_COLS), how="inner")
        test_df = test_meta.merge(games, on=list(GAME_KEY_COLS), how="inner")
        if test_df.empty:
            continue
        if train_df.empty:
            raise ValueError(f"Block {block} has 0 training games in the provided games table")

        model = model_factory()
        model.fit(train_df)
        preds = np.asarray(model.predict(test_df), dtype=float)
        if preds.shape != (len(test_df),):
            raise ValueError(
                f"Model predict() returned shape {preds.shape}, expected ({len(test_df)},)"
            )

        out_data: dict[str, Any] = {
            "series_id": test_df["series_id"],
            "session": test_df["session"],
            "game_id": test_df["game_id"],
            "block": test_df["_eval_block"].astype("int64"),
            "split": test_df["_eval_split"],
            "league_group": test_df["_eval_league_group"],
        }
        if has_season:
            out_data["season"] = test_df["season"]
        out_data["prediction"] = preds
        out_data["outcome"] = test_df["blue_won"].astype(float)
        chunks.append(pd.DataFrame(out_data))

    if not chunks:
        raise ValueError("No scored games matched between games and assignment")

    result = (
        pd.concat(chunks, ignore_index=True)
        .sort_values(by=["block", "series_id", "session", "game_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    return result
