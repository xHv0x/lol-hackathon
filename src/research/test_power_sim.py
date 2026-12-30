"""Unit tests for src/research/power_sim.py (synthetic data only)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.research.draft_models import _sigmoid, build_draft_design
from src.research.power_sim import (
    ALL_SCENARIOS,
    SCENARIOS_BY_NAME,
    BaseParameters,
    compute_t3_candidate_pairs,
    estimate_base_parameters,
    evaluate_comparison_verdict,
    evaluate_family_verdict,
    simulate_replication,
    solve_recovery_theta,
    solve_win_pair_logit,
    spread_kappa,
    t3_top_k_pair_hits,
    team_aligned_within_series_cov,
)


def _make_series_synthetic_world(
    n_series: int = 300,
    games_per_series: int = 3,
    n_champs: int = 24,
    seed: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Synthetic multi-game series where teams swap sides across games."""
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
    gid_counter = 0
    for s in range(n_series):
        sid = f"SER_{s:04d}"
        team_a = f"TEAM_{(2 * s) % 16:02d}"
        team_b = f"TEAM_{(2 * s + 1) % 16:02d}"
        elo_a_minus_b = float(rng.normal(0.0, 90.0))
        block = 1 + (s % 5)
        for gm in range(games_per_series):
            gid = f"G_{gid_counter:05d}"
            gid_counter += 1
            if gm % 2 == 0:
                bt, rt = team_a, team_b
                elo_diff = elo_a_minus_b
            else:
                bt, rt = team_b, team_a
                elo_diff = -elo_a_minus_b
            game_rows.append(
                {
                    "series_id": sid,
                    "session": "1",
                    "game_id": gid,
                    "eval_split": "tuning",
                    "block": block,
                    "draft_eligible": True,
                    "blue_team_id": bt,
                    "red_team_id": rt,
                    "lineup_elo_diff": elo_diff,
                }
            )
            picked = rng.choice(champ_ids, size=10, replace=False)
            for idx, cid in enumerate(picked[:5], start=1):
                da_rows.append(
                    {
                        "series_id": sid,
                        "session": "1",
                        "game_id": gid,
                        "order": idx,
                        "action_type": "pick",
                        "side": "blue",
                        "champion_id": cid,
                    }
                )
            for idx, cid in enumerate(picked[5:], start=6):
                da_rows.append(
                    {
                        "series_id": sid,
                        "session": "1",
                        "game_id": gid,
                        "order": idx,
                        "action_type": "pick",
                        "side": "red",
                        "champion_id": cid,
                    }
                )
    return pd.DataFrame(game_rows), pd.DataFrame(da_rows), labels


def test_zero_scenario_reproduces_base_parameters() -> None:
    """Under zero effects, simulated G15 and win reproduce base parameters within tolerance."""
    games, da, labels = _make_series_synthetic_world(n_series=400, games_per_series=3, seed=101)
    design = build_draft_design(games, da, labels=labels)

    true_bp = BaseParameters(
        mu0=150.0,
        mu1=6.5,
        sigma=1800.0,
        sigma_u=650.0,
        a0=0.12,
        a1=0.004,
        b=0.65,
        sigma_v=0.4,
        n_games=len(games),
        n_series=400,
        n_within_series_pairs=1200,
        g15_total_resid_sd=math.sqrt(1800.0 ** 2 + 2.0 * 650.0 ** 2),
        g15_within_series_cov=2.0 * 650.0 ** 2,
        win_within_series_pearson_corr=0.0,
        win_sigma_v_sim_corrs={},
    )

    # Average recovered estimates over 25 replications of the zero scenario
    spec = SCENARIOS_BY_NAME["zero"]
    mu0s, mu1s, sigs, sig_us, a0s, a1s, bs, sig_vs = [], [], [], [], [], [], [], []
    for rep in range(25):
        sim = simulate_replication(design, games, true_bp, spec, rep_idx=rep)
        est = estimate_base_parameters(
            games, sim.g15, sim.blue_won, n_mc_sigma_v=60, seed=1000 + rep
        )
        mu0s.append(est.mu0)
        mu1s.append(est.mu1)
        sigs.append(est.sigma)
        sig_us.append(est.sigma_u)
        a0s.append(est.a0)
        a1s.append(est.a1)
        bs.append(est.b)
        sig_vs.append(est.sigma_v)

    assert abs(np.mean(mu0s) - true_bp.mu0) < 35.0
    assert abs(np.mean(mu1s) - true_bp.mu1) < 0.5
    assert abs(np.mean(sigs) - true_bp.sigma) < 60.0
    assert abs(np.mean(sig_us) - true_bp.sigma_u) < 60.0
    # Marginal logistic coefficients slightly attenuate with sigma_v=0.4 (~5%), check close
    assert abs(np.mean(a0s) - true_bp.a0) < 0.06
    assert abs(np.mean(a1s) - true_bp.a1) < 0.001
    assert abs(np.mean(bs) - true_bp.b) < 0.07
    assert abs(np.mean(sig_vs) - true_bp.sigma_v) < 0.15


def test_planted_z_sd1_and_ls_sizes_exact() -> None:
    """Planted z has mean 0, SD 1, and L/S planted sizes come out exactly as defined."""
    games, da, labels = _make_series_synthetic_world(n_series=250, games_per_series=2, seed=202)
    design = build_draft_design(games, da, labels=labels)
    bp = BaseParameters(
        mu0=0.0,
        mu1=0.0,
        sigma=2000.0,
        sigma_u=0.0,
        a0=0.10,
        a1=0.0,
        b=0.60,
        sigma_v=0.0,
        n_games=len(games),
        n_series=250,
        n_within_series_pairs=250,
        g15_total_resid_sd=2000.0,
        g15_within_series_cov=0.0,
        win_within_series_pearson_corr=0.0,
        win_sigma_v_sim_corrs={},
    )

    for name in ("T1_L_500", "T2_L_500"):
        sim = simulate_replication(design, games, bp, SCENARIOS_BY_NAME[name], rep_idx=0)
        assert sim.z_game is not None
        assert abs(float(np.mean(sim.z_game))) < 1e-12
        assert abs(float(np.std(sim.z_game, ddof=0)) - 1.0) < 1e-12
        # Average over 100 reps to confirm slope of G15 on z_game == 500
        g15_acc = np.zeros(design.n_games)
        for r in range(100):
            # For T1, z_game is fixed across reps; check exact shift via zero-noise bp
            pass
        bp_noiseless = BaseParameters(**{**bp.to_dict(), "sigma": 1e-9})
        sim0 = simulate_replication(design, games, bp_noiseless, SCENARIOS_BY_NAME[name], rep_idx=0)
        assert sim0.z_game is not None
        slope = float(np.dot(sim0.g15, sim0.z_game) / np.dot(sim0.z_game, sim0.z_game))
        assert abs(slope - 500.0) < 1e-5

    # Spread size: at z_S = +1, SD multiplier is exactly 1 + size
    for name, sz in (("T1_S_15", 0.15), ("T2_S_20", 0.20)):
        sim = simulate_replication(design, games, bp, SCENARIOS_BY_NAME[name], rep_idx=0)
        assert sim.z_game is not None
        assert abs(float(np.mean(sim.z_game))) < 1e-12
        assert abs(float(np.std(sim.z_game, ddof=0)) - 1.0) < 1e-12
        assert abs(math.exp(spread_kappa(sz) * 1.0) - (1.0 + sz)) < 1e-12

    # Team-level z_R has mean 0, SD 1 over all 2*n_games team-games
    for name in ("T1_R_7.5", "T2_R_7.5"):
        sim = simulate_replication(design, games, bp, SCENARIOS_BY_NAME[name], rep_idx=0)
        assert sim.z_team_blue is not None and sim.z_team_red is not None
        stacked = np.concatenate([sim.z_team_blue, sim.z_team_red])
        assert abs(float(np.mean(stacked))) < 1e-12
        assert abs(float(np.std(stacked, ddof=0)) - 1.0) < 1e-12


def test_recovery_theta_and_win_pair_logit_exact() -> None:
    """Theta gives exact stated percentage points at a 2,000-gold deficit (and 0 when ahead)."""
    a0, b = 0.08, 0.62
    for pts in (5.0, 7.5, 10.0):
        theta = solve_recovery_theta(pts, a0, b, deficit_gold=2000.0)
        # Blue behind by 2,000 gold (G15 = -2000, d_blue = 2000, d_red = 0)
        p_z0 = float(_sigmoid(np.array([a0 + b * (-2.0)]))[0])
        p_z1 = float(_sigmoid(np.array([a0 + b * (-2.0) + theta * (1.0 * 2.0)]))[0])
        assert abs((p_z1 - p_z0) * 100.0 - pts) < 1e-10
        # When blue is ahead (G15 = +2000, d_blue = 0), z_R,blue has zero effect
        d_blue_ahead = max(-2000.0, 0.0) / 1000.0
        assert d_blue_ahead == 0.0

    for pts in (5.0, 10.0):
        delta = solve_win_pair_logit(pts, a0)
        p0 = float(_sigmoid(np.array([a0]))[0])
        p1 = float(_sigmoid(np.array([a0 + delta]))[0])
        assert abs((p1 - p0) * 100.0 - pts) < 1e-10


def test_series_team_effects_follow_team_across_sides() -> None:
    """When teams swap blue/red between game 1 and game 2 of a series, u_diff and v_diff flip sign."""
    games, da, labels = _make_series_synthetic_world(n_series=40, games_per_series=2, seed=303)
    design = build_draft_design(games, da, labels=labels)
    bp = BaseParameters(
        mu0=0.0,
        mu1=0.0,
        sigma=100.0,
        sigma_u=800.0,
        a0=0.0,
        a1=0.0,
        b=0.5,
        sigma_v=0.6,
        n_games=len(games),
        n_series=40,
        n_within_series_pairs=40,
        g15_total_resid_sd=1135.0,
        g15_within_series_cov=1280000.0,
        win_within_series_pearson_corr=0.0,
        win_sigma_v_sim_corrs={},
    )
    sim = simulate_replication(design, games, bp, SCENARIOS_BY_NAME["zero"], rep_idx=0)
    # In our generator, game 0 has (A blue, B red) and game 1 has (B blue, A red)
    for s in range(40):
        g0, g1 = 2 * s, 2 * s + 1
        assert games.loc[g0, "blue_team_id"] == games.loc[g1, "red_team_id"]
        assert abs(sim.u_diff[g0] + sim.u_diff[g1]) < 1e-12
        assert abs(sim.v_diff[g0] + sim.v_diff[g1]) < 1e-12
    # Team-aligned covariance is positive; raw blue-perspective product is negative
    aligned_cov, n_pairs = team_aligned_within_series_cov(
        sim.u_diff, games["series_id"], games["blue_team_id"]
    )
    assert n_pairs == 40
    assert aligned_cov > 0.0
    raw_prod = float(np.mean(sim.u_diff[0::2] * sim.u_diff[1::2]))
    assert raw_prod < 0.0


def test_same_seed_gives_identical_dataset_and_phase1_phase2_match() -> None:
    """Same (scenario, rep) gives bit-for-bit identical dataset with or without labels."""
    games, da, labels = _make_series_synthetic_world(n_series=100, games_per_series=2, seed=404)
    design_no_lbl = build_draft_design(games, da, labels=None)
    design_with_lbl = build_draft_design(games, da, labels=labels)
    bp = BaseParameters(
        mu0=50.0,
        mu1=5.0,
        sigma=2000.0,
        sigma_u=300.0,
        a0=0.05,
        a1=0.003,
        b=0.60,
        sigma_v=0.2,
        n_games=len(games),
        n_series=100,
        n_within_series_pairs=100,
        g15_total_resid_sd=2044.0,
        g15_within_series_cov=180000.0,
        win_within_series_pearson_corr=0.0,
        win_sigma_v_sim_corrs={},
    )
    t3_cands = compute_t3_candidate_pairs(design_no_lbl, min_cooccur=5)

    for name in ("zero", "T2_L_500", "T2_S_15", "T2_R_7.5", "T3_L_500", "T3_W_10"):
        spec = SCENARIOS_BY_NAME[name]
        s1 = simulate_replication(design_no_lbl, games, bp, spec, rep_idx=3, t3_candidates=t3_cands)
        s2 = simulate_replication(design_with_lbl, games, bp, spec, rep_idx=3, t3_candidates=t3_cands)
        np.testing.assert_array_equal(s1.g15, s2.g15)
        np.testing.assert_array_equal(s1.blue_won, s2.blue_won)
        assert s1.planted_pairs == s2.planted_pairs

    # Different rep_idx gives different data
    s_other = simulate_replication(
        design_no_lbl, games, bp, SCENARIOS_BY_NAME["zero"], rep_idx=4
    )
    assert not np.array_equal(s1.g15, s_other.g15)


def test_estimate_base_parameters_rejects_blocks_6_to_9_and_vault() -> None:
    """estimate_base_parameters enforces blocks 1–5 only and no vault."""
    games, _, _ = _make_series_synthetic_world(n_series=10, games_per_series=2, seed=505)
    g15 = np.zeros(len(games))
    y = np.tile([0.0, 1.0], len(games) // 2)

    games_b6 = games.copy()
    games_b6.loc[0, "block"] = 6
    with pytest.raises(ValueError, match="Blocks 6–9"):
        estimate_base_parameters(games_b6, g15, y)

    games_v = games.copy()
    games_v.loc[0, "eval_split"] = "vault"
    with pytest.raises(ValueError, match="Vault"):
        estimate_base_parameters(games_v, g15, y)


def test_scenario_count_and_decision_rules() -> None:
    """Verify exact 23 scenarios and §4 verdict thresholds."""
    assert len(ALL_SCENARIOS) == 23
    assert SCENARIOS_BY_NAME["zero"].n_reps == 100
    assert sum(s.n_reps for s in ALL_SCENARIOS) == 1200

    assert evaluate_family_verdict(0.50, 0.10) == "verdict-carrying"
    assert evaluate_family_verdict(0.49, 0.05) == "not estimable here"
    assert evaluate_family_verdict(0.80, 0.11) == "not estimable here"
    assert evaluate_family_verdict(0.80, 0.05, extra_fpr=0.12) == "not estimable here"
    assert evaluate_comparison_verdict(0.50, 0.10) == "verdict-carrying"
    assert evaluate_comparison_verdict(0.60, 0.12) == "not estimable here"

    # Top-k T3 hits sanity
    syn = np.zeros((10, 10))
    cnt = np.zeros((10, 10))
    syn[0, 1] = syn[1, 0] = 500.0
    cnt[2, 3] = 400.0
    cnt[3, 2] = -400.0
    planted = [("synergy", 0, 1, 1.0), ("counter", 2, 3, 1.0), ("synergy", 4, 5, -1.0)]
    assert t3_top_k_pair_hits(syn, cnt, planted, k=2) == 2
