"""Tests for src/research/tradeoff.py on made-up data (no project data needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.research.draft_models import build_draft_design
from src.research.tradeoff import (
    Fit,
    design_b,
    direct_delta,
    net_effect,
    support_count,
    support_table,
    team_rows,
    win_when_behind,
)


def _toy(n_games: int = 400, n_champs: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    champs = [f"c{i:02d}" for i in range(n_champs)]
    rows, acts = [], []
    for gi in range(n_games):
        key = (f"s{gi // 3}", "1", f"g{gi}")
        rows.append({"series_id": key[0], "session": key[1], "game_id": key[2], "lineup_elo_diff": float(rng.normal(0, 60))})
        for j, c in enumerate(rng.choice(n_champs, size=10, replace=False)):
            acts.append({"series_id": key[0], "session": key[1], "game_id": key[2], "action_type": "pick",
                         "side": "blue" if j < 5 else "red", "champion_id": champs[c]})
    labels = pd.DataFrame({"champion_id": champs, "scaling": rng.integers(1, 4, n_champs).astype(float),
                           "engage": rng.integers(0, 3, n_champs).astype(float),
                           "hard_cc": rng.integers(0, 3, n_champs).astype(float)})
    design = build_draft_design(pd.DataFrame(rows), pd.DataFrame(acts), labels=labels)
    return design, rng.normal(0, 2000, n_games), rng


def _fit(a=(0, 0, 0, 0), sigma=2000.0, b=(0, 0, 0.6, 0, 0, 0, 0, 0, 0), direct=(0, 0, 0, 0)):
    return Fit(a=np.array(a, float), sigma=sigma, resid=np.random.default_rng(1).normal(0, sigma, 2000),
               b=np.array(b, float), direct=np.array(direct, float))


def test_no_draft_terms_gives_zero_effect():
    ne = net_effect(_fit(), np.array([0.3, 0.3]))
    assert ne["delta_p"] == pytest.approx(0.0, abs=1e-12)
    assert ne["p_average"] == pytest.approx(0.5, abs=1e-9)  # symmetric, no side advantage


def test_decomposition_and_states_add_up():
    f = _fit(a=(150, 0, -500, 100), b=(0.1, 0, 0.6, 0.2, 0.4, 0.3, -0.2, 0.1, 0.05))
    ne = net_effect(f, np.array([0.3, -0.2]))
    assert ne["exposure"] + ne["conditional"] + ne["interaction"] == pytest.approx(ne["delta_p"])
    assert sum(v["contrib_delta"] for v in ne["by_state"].values()) == pytest.approx(ne["delta_p"])
    assert sum(v["pi_draft"] for v in ne["by_state"].values()) == pytest.approx(1.0)


def test_pure_exposure_shift_hurts_and_has_no_conditional_part():
    f = _fit(a=(0, 0, -1000, 0))  # scaling lowers G15, no conditional draft terms
    ne = net_effect(f, np.array([0.3, 0.0]))
    assert ne["mean_g15_shift_team"] == pytest.approx(-300.0)
    assert ne["exposure"] < 0
    assert ne["conditional"] == pytest.approx(0.0, abs=1e-12)
    assert ne["by_state"]["behind"]["pi_draft"] > ne["by_state"]["behind"]["pi_average"]


def test_compensation_through_conditional_win():
    f = _fit(a=(0, 0, -1000, 0), b=(0, 0, 0.6, 1.0, 0, 0, 0, 0, 0))
    ne = net_effect(f, np.array([0.3, 0.0]))
    assert ne["exposure"] < 0 < ne["conditional"]


def test_empirical_noise_close_to_normal_when_residuals_normal():
    f = _fit(a=(0, 0, -800, 0), b=(0, 0, 0.6, 0.5, 0, 0.2, -0.1, 0, 0))
    n1 = net_effect(f, np.array([0.3, 0.0]))
    n2 = net_effect(f, np.array([0.3, 0.0]), noise="empirical")
    assert n2["delta_p"] == pytest.approx(n1["delta_p"], abs=0.01)


def test_behind_tilt_acts_only_when_behind():
    f = _fit(b=(0, 0, 0.6, 0, 0, 0, 0, 1.0, 0))  # engage behind tilt only
    assert win_when_behind(f, 2000, np.array([0, 0.3])) > win_when_behind(f, 2000, np.zeros(2))
    fa = _fit(b=(0, 0, 0.6, 0, 0, 0, 0, 0, 1.0))  # engage ahead tilt only
    assert win_when_behind(fa, 2000, np.array([0, 0.3])) == pytest.approx(win_when_behind(fa, 2000, np.zeros(2)))


def test_design_b_antisymmetric_under_side_swap():
    design, g15, _ = _toy()
    Z = design_b(design, g15)
    Zs = design_b(design.swap_sides(), -g15)
    assert np.allclose(Zs[:, 1:], -Z[:, 1:])


def test_direct_delta_side_averaged():
    f = _fit(direct=(0.2, 0, 0.5, 0))
    assert direct_delta(f, np.zeros(2)) == pytest.approx(0.0)
    assert direct_delta(f, np.array([0.3, 0])) > 0


def test_support_table_and_counts():
    design, g15, _ = _toy()
    tr = team_rows(design, g15)
    assert len(tr) == 2 * design.n_games
    st = support_table(tr)
    assert len(st) == 27
    expect = int(((tr["g_team"] <= -1500) & (tr["g_team"] >= -3000)).sum())
    assert st["team_games"].sum() == expect
    c = support_count(tr, 2000, "engage", tr["engage"].mean(), tr["engage"].std())
    manual = int(((tr["g_team"] + 2000).abs().le(500) & (tr["engage"] - tr["engage"].mean()).abs().le(0.5 * tr["engage"].std())).sum())
    assert c == manual
