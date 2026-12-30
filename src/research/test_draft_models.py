"""Unit tests for src/research/draft_models.py (synthetic data only)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.research.draft_models import (
    FORBIDDEN_FEATURE_COLS,
    DraftDesign,
    F0LocationModel,
    F0SpreadModel,
    F0WinModel,
    F1LocationModel,
    F1SpreadModel,
    F1WinModel,
    F2LocationModel,
    F2SpreadModel,
    F2WinModel,
    F3LocationModel,
    F3WinModel,
    F4LocationModel,
    F4WinModel,
    _interaction_term_and_grads,
    build_draft_design,
    tune_and_fit_location,
    tune_and_fit_spread,
    tune_and_fit_win,
)


def _make_synthetic_dataset(
    n_games: int = 180,
    n_champs: int = 24,
    seed: int = 123,
    *,
    include_vault: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate a complete synthetic games, draft_actions, and labels dataset."""
    rng = np.random.default_rng(seed)
    champ_ids = [f"C{i:02d}" for i in range(n_champs)]

    labels = pd.DataFrame(
        {
            "champion_id": champ_ids,
            "scaling": rng.choice([1.0, 2.0, 3.0], size=n_champs),
            "engage": rng.choice([0.0, 1.0, 2.0], size=n_champs),
            "hard_cc": rng.choice([0.0, 1.0, 2.0], size=n_champs),
        }
    )

    game_rows = []
    da_rows = []
    for g in range(n_games):
        sid = f"S{g // 3:03d}"
        gid = f"G{g:04d}"
        t_a = f"T{(g // 3) % 6}"
        t_b = f"T{((g // 3) + 1) % 6}"
        if g % 2 == 0:
            bt, rt = t_a, t_b
        else:
            bt, rt = t_b, t_a
        ev_split = "vault" if (include_vault and g == n_games - 1) else "tuning"
        game_rows.append(
            {
                "series_id": sid,
                "session": "1",
                "game_id": gid,
                "eval_split": ev_split,
                "block": 1 + (g % 5),
                "draft_eligible": True,
                "blue_team_id": bt,
                "red_team_id": rt,
                "lineup_elo_diff": float(rng.normal(0.0, 80.0)),
                "blue_lane_swap": bool(g % 4 == 0),
                "red_lane_swap": bool(g % 5 == 0),
            }
        )
        # Draw 10 distinct champions (5 blue, 5 red) + 2 dummy bans (ignored)
        picked = rng.choice(champ_ids, size=10, replace=False)
        for order_i, cid in enumerate(picked[:5], start=1):
            da_rows.append(
                {
                    "series_id": sid,
                    "session": "1",
                    "game_id": gid,
                    "order": order_i,
                    "action_type": "pick",
                    "side": "blue",
                    "champion_id": cid,
                    "realized_role": ["TOP", "JUNGLE", "MID", "BOT", "SUPPORT"][order_i - 1],
                    "player_id": f"P_B_{order_i}",
                }
            )
        for order_i, cid in enumerate(picked[5:], start=6):
            da_rows.append(
                {
                    "series_id": sid,
                    "session": "1",
                    "game_id": gid,
                    "order": order_i,
                    "action_type": "pick",
                    "side": "red",
                    "champion_id": cid,
                    "realized_role": ["TOP", "JUNGLE", "MID", "BOT", "SUPPORT"][order_i - 6],
                    "player_id": f"P_R_{order_i}",
                }
            )
        da_rows.append(
            {
                "series_id": sid,
                "session": "1",
                "game_id": gid,
                "order": 11,
                "action_type": "ban",
                "side": "blue",
                "champion_id": champ_ids[0],
                "realized_role": None,
                "player_id": None,
            }
        )

    return pd.DataFrame(game_rows), pd.DataFrame(da_rows), labels


def test_vault_and_forbidden_columns_excluded() -> None:
    """No vault rows accepted, and no realized_role or other in-game columns in features."""
    games_v, da_v, labels = _make_synthetic_dataset(n_games=30, include_vault=True)
    with pytest.raises(ValueError, match="Vault"):
        build_draft_design(games_v, da_v, labels=labels)

    games, da, labels = _make_synthetic_dataset(n_games=60, include_vault=False)
    design = build_draft_design(games, da, labels=labels)
    assert set(design.feature_columns).isdisjoint(FORBIDDEN_FEATURE_COLS)
    assert not any("role" in c.lower() for c in design.feature_columns)
    assert not any("player" in c.lower() for c in design.feature_columns)
    assert not any("swap" in c.lower() for c in design.feature_columns)

    # Shuffling realized_role and player_id in draft_actions must not change design
    da_mut = da.copy()
    da_mut["realized_role"] = "MID"
    da_mut["player_id"] = "SHUFFLED"
    design_mut = build_draft_design(games, da_mut, labels=labels)
    np.testing.assert_array_equal(design.X_champ_diff, design_mut.X_champ_diff)
    np.testing.assert_array_equal(design.X_label_diff, design_mut.X_label_diff)


def test_blue_red_antisymmetry_every_family() -> None:
    """Swapping blue and red flips the sign of G15 mean and win logit apart from intercept."""
    games, da, labels = _make_synthetic_dataset(n_games=160, n_champs=20, seed=7)
    design = build_draft_design(games, da, labels=labels)
    swapped = design.swap_sides()
    rng = np.random.default_rng(77)

    y_g15 = 120.0 + 4.0 * design.elo_diff + rng.normal(0.0, 1500.0, size=design.n_games)
    y_win = rng.binomial(1, 1.0 / (1.0 + np.exp(-(0.1 + 0.6 * y_g15 / 1000.0)))).astype(float)

    # Location models: F0, F1, F2, F3, F4
    loc_models = [
        F0LocationModel().fit(design, y_g15),
        F1LocationModel().fit(design, y_g15),
        F2LocationModel(penalty=10.0).fit(design, y_g15),
        F3LocationModel(rank=2, interaction_penalty=5.0, main_penalty=10.0, min_picks=10).fit(
            design, y_g15
        ),
        F4LocationModel(penalty=10.0).fit(design, y_g15),
    ]
    for model in loc_models:
        mu_orig, sig_orig = model.predict(design)
        mu_swap, sig_swap = model.predict(swapped)
        np.testing.assert_allclose(
            mu_swap - model.intercept_,
            -(mu_orig - model.intercept_),
            atol=1e-10,
            err_msg=f"Antisymmetry failed for {model.family}-L",
        )
        np.testing.assert_allclose(sig_swap, sig_orig, atol=1e-10)

    # Spread models: F0, F1, F2 (sigma must be INVARIANT under blue/red swap)
    spread_models = [
        F0SpreadModel().fit(design, y_g15),
        F1SpreadModel().fit(design, y_g15),
        F2SpreadModel(penalty=10.0).fit(design, y_g15),
    ]
    for model in spread_models:
        _, sig_orig = model.predict(design)
        _, sig_swap = model.predict(swapped)
        np.testing.assert_allclose(
            sig_swap,
            sig_orig,
            atol=1e-10,
            err_msg=f"Spread invariance failed for {model.family}-S",
        )

    # Win models: F0, F1 (with/without tilts), F2 (with/without slope), F3, F4 (with/without slope)
    win_models = [
        F0WinModel().fit(design, y_g15, y_win),
        F1WinModel(include_tilts=True).fit(design, y_g15, y_win),
        F1WinModel(include_tilts=False).fit(design, y_g15, y_win),
        F2WinModel(penalty=10.0, slope_penalty=30.0, include_slope=True).fit(design, y_g15, y_win),
        F2WinModel(penalty=10.0, include_slope=False).fit(design, y_g15, y_win),
        F3WinModel(rank=2, interaction_penalty=5.0, main_penalty=10.0, min_picks=10).fit(
            design, y_g15, y_win
        ),
        F4WinModel(penalty=10.0, slope_penalty=30.0, include_slope=True).fit(design, y_g15, y_win),
        F4WinModel(penalty=10.0, include_slope=False).fit(design, y_g15, y_win),
    ]
    for model in win_models:
        eta_orig = model.predict_logit(design, y_g15)
        eta_swap = model.predict_logit(swapped, -y_g15)
        np.testing.assert_allclose(
            eta_swap - model.intercept_,
            -(eta_orig - model.intercept_),
            atol=1e-10,
            err_msg=f"Win antisymmetry failed for {model.family}-{model.kind}",
        )


def test_f4_equals_f1_as_penalty_goes_to_infinity() -> None:
    """F4 reduces identically to F1 when the champion penalty goes to infinity (both L and R)."""
    games, da, labels = _make_synthetic_dataset(n_games=150, n_champs=20, seed=99)
    design = build_draft_design(games, da, labels=labels)
    rng = np.random.default_rng(99)
    y_g15 = 50.0 + 3.0 * design.elo_diff + 400.0 * design.X_label_diff[:, 0] + rng.normal(0.0, 1200.0, design.n_games)
    y_win = rng.binomial(1, 1.0 / (1.0 + np.exp(-(0.1 + 0.6 * y_g15 / 1000.0)))).astype(float)

    # Location: F4(inf) == F1 and F4(1e9) ~= F1
    f1_l = F1LocationModel().fit(design, y_g15)
    f4_l_inf = F4LocationModel(penalty=math.inf).fit(design, y_g15)
    f4_l_big = F4LocationModel(penalty=1e9).fit(design, y_g15)

    mu1, sig1 = f1_l.predict(design)
    mu4_inf, sig4_inf = f4_l_inf.predict(design)
    mu4_big, sig4_big = f4_l_big.predict(design)
    np.testing.assert_allclose(mu4_inf, mu1, atol=1e-12)
    np.testing.assert_allclose(sig4_inf, sig1, atol=1e-12)
    np.testing.assert_allclose(mu4_big, mu1, atol=1e-4)
    np.testing.assert_allclose(f4_l_big.label_coefs_, f1_l.label_coefs_, atol=1e-4)
    np.testing.assert_allclose(f4_l_big.champ_coefs_, 0.0, atol=1e-4)

    # Win R: F4(inf, inf) == F1 and F4(1e9, 1e9) ~= F1
    f1_r = F1WinModel(include_tilts=True).fit(design, y_g15, y_win)
    f4_r_inf = F4WinModel(penalty=math.inf, slope_penalty=math.inf, include_slope=True).fit(
        design, y_g15, y_win
    )
    f4_r_big = F4WinModel(penalty=1e9, slope_penalty=1e9, include_slope=True).fit(
        design, y_g15, y_win
    )

    p1 = f1_r.predict(design, y_g15)
    p4_inf = f4_r_inf.predict(design, y_g15)
    p4_big = f4_r_big.predict(design, y_g15)
    np.testing.assert_allclose(p4_inf, p1, atol=1e-10)
    np.testing.assert_allclose(p4_big, p1, atol=1e-5)
    np.testing.assert_allclose(f4_r_big.label_int_coefs_, f1_r.label_int_coefs_, atol=1e-4)
    np.testing.assert_allclose(f4_r_big.label_tilt_coefs_, f1_r.label_tilt_coefs_, atol=1e-4)


def test_ridge_recovers_known_coefficients_on_toy_dataset() -> None:
    """F2 ridge recovers known champion coefficients accurately on low-noise toy data."""
    games, da, labels = _make_synthetic_dataset(n_games=600, n_champs=20, seed=42)
    design = build_draft_design(games, da, labels=labels)
    rng = np.random.default_rng(42)

    true_beta = np.linspace(-400.0, 400.0, design.n_champs)
    true_beta = true_beta - true_beta.mean()
    y_g15 = 100.0 + 5.0 * design.elo_diff + design.X_champ_diff @ true_beta + rng.normal(0.0, 50.0, design.n_games)

    m = F2LocationModel(penalty=0.5).fit(design, y_g15)
    assert abs(m.intercept_ - 100.0) < 15.0
    assert abs(m.elo_coef_ - 5.0) < 0.2
    corr = float(np.corrcoef(m.champ_coefs_, true_beta)[0, 1])
    assert corr > 0.995
    assert float(np.max(np.abs(m.champ_coefs_ - true_beta))) < 35.0


def test_f3_gradients_pick_threshold_and_pair_effects() -> None:
    """F3 analytical gradients match finite differences; below-threshold champions get 0."""
    rng = np.random.default_rng(314)
    n, m, k = 25, 8, 2
    B_e = np.zeros((n, m))
    R_e = np.zeros((n, m))
    for g in range(n):
        perm = rng.choice(m, size=4, replace=False)
        B_e[g, perm[:2]] = 1.0
        R_e[g, perm[2:]] = 1.0

    W = rng.normal(0.0, 0.3, size=(m, k))
    P = rng.normal(0.0, 0.3, size=(m, k))
    Q = rng.normal(0.0, 0.3, size=(m, k))
    weights = rng.normal(0.0, 1.0, size=n)

    pred, grads = _interaction_term_and_grads(B_e, R_e, W, P, Q, d_loss_d_pred=weights)
    assert grads is not None
    dW, dP, dQ = grads

    # Verify vectorized prediction equals explicit double loop over pairs
    syn = W @ W.T
    cnt = P @ Q.T - Q @ P.T
    explicit = np.zeros(n)
    for g in range(n):
        b_idx = np.where(B_e[g] > 0.5)[0]
        r_idx = np.where(R_e[g] > 0.5)[0]
        for a in range(len(b_idx)):
            for b in range(a + 1, len(b_idx)):
                explicit[g] += syn[b_idx[a], b_idx[b]]
        for a in range(len(r_idx)):
            for b in range(a + 1, len(r_idx)):
                explicit[g] -= syn[r_idx[a], r_idx[b]]
        for i in b_idx:
            for j in r_idx:
                explicit[g] += cnt[i, j]
    np.testing.assert_allclose(pred, explicit, atol=1e-12)

    # Finite-difference check on W, P, Q
    eps = 1e-6
    for mat, ana in ((W, dW), (P, dP), (Q, dQ)):
        num = np.zeros_like(mat)
        for i in range(m):
            for r in range(k):
                orig = mat[i, r]
                mat[i, r] = orig + eps
                f_plus = float(np.dot(weights, _interaction_term_and_grads(B_e, R_e, W, P, Q)[0]))
                mat[i, r] = orig - eps
                f_minus = float(np.dot(weights, _interaction_term_and_grads(B_e, R_e, W, P, Q)[0]))
                mat[i, r] = orig
                num[i, r] = (f_plus - f_minus) / (2.0 * eps)
        np.testing.assert_allclose(ana, num, atol=1e-6)

    # Pick threshold test: make champion C00..C04 rare (< threshold) and verify zero vectors
    games, da, labels = _make_synthetic_dataset(n_games=80, n_champs=24, seed=11)
    design = build_draft_design(games, da, labels=labels)
    counts = design.pick_counts()
    threshold = int(np.median(counts)) + 1
    assert np.any(counts < threshold) and np.any(counts >= threshold)

    y_g15 = rng.normal(0.0, 1500.0, size=design.n_games)
    y_win = rng.binomial(1, 0.5, size=design.n_games).astype(float)

    f3_l = F3LocationModel(rank=2, interaction_penalty=3.0, main_penalty=10.0, min_picks=threshold).fit(
        design, y_g15
    )
    rare = counts < threshold
    np.testing.assert_array_equal(f3_l.W_[rare], 0.0)
    np.testing.assert_array_equal(f3_l.P_[rare], 0.0)
    np.testing.assert_array_equal(f3_l.Q_[rare], 0.0)
    syn_l, cnt_l = f3_l.pair_effects()
    np.testing.assert_array_equal(syn_l[rare, :], 0.0)
    np.testing.assert_array_equal(cnt_l[rare, :], 0.0)
    np.testing.assert_allclose(syn_l, syn_l.T, atol=1e-12)
    np.testing.assert_allclose(cnt_l, -cnt_l.T, atol=1e-12)

    f3_w = F3WinModel(rank=2, interaction_penalty=3.0, main_penalty=10.0, min_picks=threshold).fit(
        design, y_g15, y_win
    )
    np.testing.assert_array_equal(f3_w.W_[rare], 0.0)
    np.testing.assert_array_equal(f3_w.P_[rare], 0.0)
    np.testing.assert_array_equal(f3_w.Q_[rare], 0.0)


def test_inner_tuning_helpers_end_to_end() -> None:
    """Smoke-test tune_and_fit_{location,spread,win} on synthetic splits."""
    games, da, labels = _make_synthetic_dataset(n_games=120, n_champs=18, seed=55)
    design = build_draft_design(games, da, labels=labels)
    rng = np.random.default_rng(55)
    y_g15 = 3.0 * design.elo_diff + rng.normal(0.0, 1800.0, size=design.n_games)
    y_win = rng.binomial(1, 1.0 / (1.0 + np.exp(-(0.6 * y_g15 / 1000.0)))).astype(float)

    d_in = design.subset(np.arange(0, 60))
    d_va = design.subset(np.arange(60, 90))
    d_tr = design.subset(np.arange(0, 90))
    d_te = design.subset(np.arange(90, 120))

    for fam in ("F0", "F1", "F2", "F3", "F4"):
        m, info = tune_and_fit_location(
            fam,
            d_in,
            y_g15[:60],
            d_va,
            y_g15[60:90],
            d_tr,
            y_g15[:90],
            penalty_grid=(3.0, 30.0),
            f3_ranks=(1,),
            f3_penalty_grid=(30.0, 300.0),
            f3_min_picks=10,
        )
        mu, sig = m.predict(d_te)
        assert mu.shape == (30,) and np.all(sig > 0.0)
        assert math.isfinite(info["val_loss"])

    for fam in ("F0", "F1", "F2"):
        m, info = tune_and_fit_spread(
            fam,
            d_in,
            y_g15[:60],
            d_va,
            y_g15[60:90],
            d_tr,
            y_g15[:90],
            penalty_grid=(3.0, 30.0),
        )
        mu, sig = m.predict(d_te)
        assert mu.shape == (30,) and np.all(sig > 0.0)

    for fam in ("F0", "F1", "F2", "F3", "F4"):
        m, info = tune_and_fit_win(
            fam,
            d_in,
            y_g15[:60],
            y_win[:60],
            d_va,
            y_g15[60:90],
            y_win[60:90],
            d_tr,
            y_g15[:90],
            y_win[:90],
            include_slope=(fam != "F3"),
            penalty_grid=(3.0, 30.0),
            slope_penalty_grid=(30.0, 300.0),
            f3_ranks=(1,),
            f3_penalty_grid=(30.0, 300.0),
            f3_min_picks=10,
        )
        p = m.predict(d_te, y_g15[90:120])
        assert p.shape == (30,) and np.all((p > 0.0) & (p < 1.0))
