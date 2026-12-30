"""Tests for src/research/stability.py on made-up data (no project data needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.research.draft_models import build_draft_design
from src.research.stability import (
    bootstrap_series_index,
    choose_penalty_cv,
    chrono_half_split,
    composition_coefficients,
    fit_champion_effects,
    implied_size,
    random_half_split,
    spearman_brown,
    split_half_correlation,
)


def _toy(n_games: int = 600, n_champs: int = 40, seed: int = 0, with_labels: bool = True):
    rng = np.random.default_rng(seed)
    champs = [f"c{i:02d}" for i in range(n_champs)]
    groups = np.array(["A", "B", "C"])
    rows, acts = [], []
    for gi in range(n_games):
        sid = f"s{gi // 2}"  # two games per series
        grp = groups[(gi // 2) % 3]
        key = (sid, "1", f"g{gi}")
        rows.append({"series_id": key[0], "session": key[1], "game_id": key[2],
                     "league_group": grp, "series_start_date": f"2025-{1 + (gi // 2) % 6:02d}-01",
                     "lineup_elo_diff": float(rng.normal(0, 50))})
        picked = rng.choice(n_champs, size=10, replace=False)
        for j, c in enumerate(picked):
            acts.append({"series_id": key[0], "session": key[1], "game_id": key[2],
                         "action_type": "pick", "side": "blue" if j < 5 else "red",
                         "champion_id": champs[c], "realized_role": "TOP"})
    games = pd.DataFrame(rows)
    da = pd.DataFrame(acts)
    labels = None
    if with_labels:
        labels = pd.DataFrame({"champion_id": champs,
                               "scaling": rng.integers(1, 4, n_champs).astype(float),
                               "engage": rng.integers(0, 3, n_champs).astype(float),
                               "hard_cc": rng.integers(0, 3, n_champs).astype(float)})
    design = build_draft_design(games, da, labels=labels)
    return games, design, rng


def test_random_split_keeps_series_whole_and_stratifies():
    games, _, _ = _toy()
    sids = games["series_id"].to_numpy()
    strata = games["league_group"].to_numpy()
    mask = random_half_split(sids, strata, np.random.default_rng(1))
    df = pd.DataFrame({"s": sids, "g": strata, "a": mask})
    assert (df.groupby("s")["a"].nunique() == 1).all()
    per_group = df.drop_duplicates("s").groupby("g")["a"].agg(["sum", "size"])
    assert ((per_group["sum"] - per_group["size"] / 2).abs() <= 0.5).all()


def test_split_assigns_duplicated_series_to_one_half():
    games, _, _ = _toy()
    sids = games["series_id"].to_numpy()
    rng = np.random.default_rng(3)
    idx = bootstrap_series_index(sids, rng)
    s_b = sids[idx]
    mask = random_half_split(s_b, games["league_group"].to_numpy()[idx], rng)
    df = pd.DataFrame({"s": s_b, "a": mask})
    assert (df.groupby("s")["a"].nunique() == 1).all()


def test_bootstrap_resamples_whole_series():
    games, _, _ = _toy(n_games=40)
    sids = games["series_id"].to_numpy()
    idx = bootstrap_series_index(sids, np.random.default_rng(5))
    counts = pd.Series(sids[idx]).value_counts()
    assert (counts % 2 == 0).all()  # each series has two games, drawn together
    assert len(idx) == len(sids)


def test_chrono_split_puts_early_series_first_within_each_stratum():
    games, _, _ = _toy()
    mask = chrono_half_split(games["series_id"], games["league_group"], games["series_start_date"])
    df = games.assign(early=mask, d=pd.to_datetime(games["series_start_date"]))
    for _, grp in df.groupby("league_group"):
        assert grp.loc[grp.early, "d"].max() <= grp.loc[~grp.early, "d"].min()
        assert (grp.groupby("series_id")["early"].nunique() == 1).all()


def test_planted_champion_effect_gives_high_split_half_r():
    games, design, rng = _toy(n_games=1200, n_champs=30, seed=2)
    eff = rng.normal(0, 600, design.n_champs)
    y = design.X_champ_diff @ eff + 3.0 * design.elo_diff + rng.normal(0, 1500, design.n_games)
    mask = random_half_split(games["series_id"], games["league_group"], np.random.default_rng(0))
    res = split_half_correlation(design, y, "g15", mask, penalty=10.0)
    assert res["pearson"] > 0.6
    assert res["n_champs"] == design.n_champs


def test_noise_gives_split_half_r_near_zero():
    games, design, rng = _toy(n_games=1200, n_champs=30, seed=4)
    rs = []
    for s in range(20):
        y = rng.normal(0, 2000, design.n_games)
        mask = random_half_split(games["series_id"], games["league_group"], np.random.default_rng(s))
        rs.append(split_half_correlation(design, y, "g15", mask, penalty=10.0)["pearson"])
    assert abs(np.mean(rs)) < 0.12


def test_win_effects_recover_sign_of_planted_effect():
    games, design, rng = _toy(n_games=2000, n_champs=20, seed=6)
    eff = np.linspace(-0.6, 0.6, design.n_champs)
    p = 1 / (1 + np.exp(-(design.X_champ_diff @ eff)))
    y = (rng.random(design.n_games) < p).astype(float)
    est = fit_champion_effects(design, y, "win", penalty=3.0)
    assert np.corrcoef(est, eff)[0, 1] > 0.8


def test_penalty_cv_prefers_heavy_shrinkage_under_noise():
    games, design, rng = _toy(n_games=600, n_champs=40, seed=7)
    y = rng.normal(0, 2000, design.n_games)
    lam, scores = choose_penalty_cv(design, y, "g15", games["series_id"].to_numpy())
    assert lam >= 100.0
    assert set(scores) == {"1.0", "3.0", "10.0", "30.0", "100.0", "300.0", "1000.0"}


def test_composition_coefficients_recover_planted_scaling_effect():
    games, design, rng = _toy(n_games=3000, n_champs=40, seed=8)
    y = -800.0 * design.X_label_diff[:, 0] + rng.normal(0, 1500, design.n_games)
    coef = composition_coefficients(design, y, "g15")
    assert coef[0] == pytest.approx(-800.0, rel=0.25)
    assert abs(coef[1]) < 300


def test_spearman_brown():
    assert spearman_brown(0.5) == pytest.approx(2 / 3)
    assert np.isnan(spearman_brown(-0.1))
    assert np.isnan(spearman_brown(0.0))


def test_implied_size_interpolates_and_reports_range():
    sizes, r = [0, 250, 500, 1000], [0.0, 0.1, 0.3, 0.6]
    assert implied_size(0.2, sizes, r) == pytest.approx(375.0)
    assert implied_size(-0.05, sizes, r) == 0.0
    assert implied_size(0.7, sizes, r) == "above 1000"


def test_design_ignores_realized_role():
    _, design, _ = _toy(n_games=20)
    assert not any("role" in c for c in design.feature_columns)
