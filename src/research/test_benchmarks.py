"""Unit tests for src/research/benchmarks.py on synthetic data only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import pricing_v0
from src.research.benchmarks import (
    BlueSideRateModel,
    ConstantHalfModel,
    V0RetrainedModel,
    evaluate_model_on_folds,
    make_game_key_str,
)
from src.research.splits import assign_splits


def _make_synthetic_games_and_picks() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build 24 synthetic games (12 series, 2 games each) with complete 2-pick drafts."""
    game_rows: list[dict] = []
    pick_rows: list[dict] = []
    game_id = 1

    # 12 distinct dates so vault + multiple development blocks are well-formed.
    specs = [
        (1, "LCK", "2025-01-01T10:00:00Z", 1, ["A", "C"], ["B", "D"]),
        (1, "LCK", "2025-01-01T11:00:00Z", 1, ["A", "C"], ["B", "D"]),
        (2, "LCK", "2025-01-05T10:00:00Z", 0, ["B", "D"], ["A", "C"]),
        (2, "LCK", "2025-01-05T11:00:00Z", 1, ["A", "D"], ["B", "C"]),
        (3, "LEC", "2025-01-10T10:00:00Z", 1, ["A", "C"], ["B", "D"]),
        (3, "LEC", "2025-01-10T11:00:00Z", 0, ["B", "C"], ["A", "D"]),
        (4, "LEC", "2025-01-15T10:00:00Z", 1, ["A", "C"], ["B", "D"]),
        (4, "LEC", "2025-01-15T11:00:00Z", 1, ["A", "D"], ["B", "C"]),
        (5, "LCK", "2025-01-20T10:00:00Z", 0, ["B", "D"], ["A", "C"]),
        (5, "LCK", "2025-01-20T11:00:00Z", 1, ["A", "C"], ["B", "D"]),
        (6, "LEC", "2025-01-25T10:00:00Z", 1, ["A", "C"], ["B", "D"]),
        (6, "LEC", "2025-01-25T11:00:00Z", 0, ["B", "D"], ["A", "C"]),
        (7, "LCK", "2025-02-01T10:00:00Z", 1, ["A", "C"], ["B", "D"]),
        (7, "LCK", "2025-02-01T11:00:00Z", 1, ["A", "E"], ["B", "F"]),
        (8, "LEC", "2025-02-05T10:00:00Z", 0, ["B", "D"], ["A", "C"]),
        (8, "LEC", "2025-02-05T11:00:00Z", 1, ["A", "C"], ["B", "D"]),
        (9, "LCK", "2025-02-10T10:00:00Z", 1, ["A", "C"], ["B", "D"]),
        (9, "LCK", "2025-02-10T11:00:00Z", 0, ["B", "D"], ["A", "C"]),
        (10, "LEC", "2025-02-15T10:00:00Z", 1, ["A", "C"], ["B", "D"]),
        (10, "LEC", "2025-02-15T11:00:00Z", 1, ["A", "C"], ["B", "D"]),
        # Latest series per league -> vault
        (11, "LCK", "2025-03-01T10:00:00Z", 0, ["B", "D"], ["A", "C"]),
        (11, "LCK", "2025-03-01T11:00:00Z", 0, ["B", "D"], ["A", "C"]),
        (12, "LEC", "2025-03-05T10:00:00Z", 0, ["B", "D"], ["A", "C"]),
        (12, "LEC", "2025-03-05T11:00:00Z", 0, ["B", "D"], ["A", "C"]),
    ]

    for sid, league, dt, blue_won, blue_picks, red_picks in specs:
        gkey = f"{sid}|1|{game_id}"
        game_rows.append(
            {
                "series_id": str(sid),
                "session": "1",
                "game_id": str(game_id),
                "league": league,
                "split": "Spring",
                "season": "2025",
                "date": dt,
                "analysis_eligible": True,
                "blue_won": float(blue_won),
            }
        )
        # Mix of leading wins and comebacks so 0 < recovery_average < 1
        blue_behind = float(game_id % 2 == 0)
        for champ in blue_picks:
            pick_rows.append(
                {
                    "game": gkey,
                    "champion": champ,
                    "side": "blue",
                    "won": float(blue_won),
                    "behind": blue_behind,
                }
            )
        for champ in red_picks:
            pick_rows.append(
                {
                    "game": gkey,
                    "champion": champ,
                    "side": "red",
                    "won": float(1 - blue_won),
                    "behind": 1.0 - blue_behind,
                }
            )
        game_id += 1

    return pd.DataFrame(game_rows), pd.DataFrame(pick_rows)


def test_constant_and_blue_side_models():
    games, _ = _make_synthetic_games_and_picks()
    train = games.iloc[:10]
    test = games.iloc[10:14]

    c_preds = ConstantHalfModel().fit(train).predict(test)
    assert np.all(c_preds == 0.5)
    assert c_preds.shape == (4,)

    b_preds = BlueSideRateModel().fit(train).predict(test)
    assert b_preds == pytest.approx(np.full(4, train["blue_won"].mean()))


def test_v0_retrained_matches_pricing_v0_exactly():
    games, picks = _make_synthetic_games_and_picks()
    train = games.iloc[:12]
    test = games.iloc[12:16]

    v0 = V0RetrainedModel(pick_rows=picks).fit(train)
    preds = v0.predict(test)

    # Compare directly against pricing_v0.build_model + pricing_v0.price
    train_keys = set(make_game_key_str(train))
    ref_model = pricing_v0.build_model(picks[picks["game"].isin(train_keys)])
    for idx, gkey in enumerate(make_game_key_str(test)):
        g_picks = picks[picks["game"] == gkey]
        blue = g_picks.loc[g_picks["side"] == "blue", "champion"].tolist()
        red = g_picks.loc[g_picks["side"] == "red", "champion"].tolist()
        expected = pricing_v0.price(ref_model, blue, red)["blue"]["win"]
        assert preds[idx] == pytest.approx(expected, abs=1e-12)


def test_evaluate_model_on_folds_enforces_no_vault_and_strict_temporal_cutoff():
    games, picks = _make_synthetic_games_and_picks()
    assignment = assign_splits(games, target_block_size=4, train_only_blocks=2)

    # Vault must be strictly rejected
    with pytest.raises(ValueError, match="never the vault"):
        evaluate_model_on_folds(ConstantHalfModel, games, assignment, splits=("vault",))

    # Spy model verifies no vault game and no same-date/future game ever enters training.
    vault_keys = set(
        make_game_key_str(assignment[assignment["split"] == "vault"])
    )
    date_lookup = dict(
        zip(make_game_key_str(assignment), assignment["series_start_date"])
    )

    class SpyModel:
        def fit(self, train_games: pd.DataFrame) -> SpyModel:
            self.train_keys = set(make_game_key_str(train_games))
            assert self.train_keys.isdisjoint(vault_keys)
            self.max_train_date = max(date_lookup[k] for k in self.train_keys)
            return self

        def predict(self, test_games: pd.DataFrame) -> np.ndarray:
            test_keys = set(make_game_key_str(test_games))
            assert test_keys.isdisjoint(vault_keys)
            assert test_keys.isdisjoint(self.train_keys)
            min_test_date = min(date_lookup[k] for k in test_keys)
            assert self.max_train_date < min_test_date
            return np.full(len(test_games), 0.5)

    spy_out = evaluate_model_on_folds(SpyModel, games, assignment)
    expected_n = int(assignment["split"].isin(["tuning", "confirmation"]).sum())
    assert len(spy_out) == expected_n
    assert set(spy_out["split"]) <= {"tuning", "confirmation"}
    assert list(spy_out.columns) == [
        "series_id",
        "session",
        "game_id",
        "block",
        "split",
        "league_group",
        "season",
        "prediction",
        "outcome",
    ]

    # V0RetrainedModel runs cleanly through the full harness
    v0_out = evaluate_model_on_folds(
        lambda: V0RetrainedModel(pick_rows=picks), games, assignment
    )
    assert len(v0_out) == expected_n
    assert np.all((v0_out["prediction"] > 0.0) & (v0_out["prediction"] < 1.0))
