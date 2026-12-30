# C0: Power check by simulation — result

Run: 2026-12-29 · Code: `src/research/draft_models.py`, `src/research/test_draft_models.py`, `src/research/power_sim.py`, `src/research/test_power_sim.py`, `research/C0_power_check/run.py`, `research/C0_power_check/C0_power.ipynb` · Plan: `research/C0_power_check/PLAN.md` (written pre-run) · Base seed: `20261229` · Bootstrap: `2,000` whole-series resamples per replication · Status: **done** (Phase 1 + Phase 2 complete).

> **Simulated-outcomes & vault confirmation:** **0 vault games** read (`vault_read: false`); **0 real outcomes from blocks 6–9** read (`blocks_6_to_9_real_outcomes_read: false`). Real outcomes (`G15`, `blue_won`) were read once on **blocks 1–5** only (**n = 750** Draft-universe development games, **357** series) to estimate and freeze the base simulation parameters. Because C0 scores no real outcomes, the `research/README.md` running comparison count stays unchanged at **8**.

> **Frozen champion labels (D-017):** `derived/research/labels/champion_labels.csv` (read-only, local only), frozen **2026-12-29**, verified SHA-256 `2403f849ab978611df9b0196f2109ad475662514af4b4c81b5a18c198117ee38` (154/154 champions labeled; 0 missing among the 152 champions picked in development Draft games). Phase 2 verified exact SHA-256 dataset digests against Phase 1 on every regenerated replication (`zero`, `T2`, `T3`).

---

## 1. Scope, base parameters, and run time

- **Universe and level:** Draft universe (`draft_eligible == True`), **game level** (blue perspective, blue minus red), **1,330** development games (**615** series) across blocks 1–9:
  - Inner training (blocks 1–3): **452** games
  - Inner validation (blocks 4–5): **298** games
  - Full training (blocks 1–5): **750** games (**357** series, **73** champions with `≥ 20` picks)
  - Out-of-fold test (blocks 6–9): **580** games (**258** series)
- **T3 candidate pair pool** (`≥ 15` development games out of 1,330): **515** same-team synergy pairs and **682** cross-team counter pairs (**1,197** total).
- **Run time and cuts:** Step 0 pilot projected **21.4 min** (0.36 hr, far below the 4-hour cutoff). Actual wall time: **Phase 1 = 13.26 min** (750 reps), **Phase 2 = 4.79 min** (1,200 reps), **Total = 18.05 min**. **No cuts were applied** (full 8-value penalty grids, both F3 ranks `{1, 2}`, 100 zero reps, 50 reps per planted scenario).

### Frozen base parameters (blocks 1–5 Draft dev games, n = 750 games / 357 series / 566 within-series pairs)

| Component | Parameter | Estimate | Notes |
|---|---|---:|---|
| **G15 model** | `μ0` (blue intercept) | `+195.67` gold | OLS on blocks 1–5 |
| | `μ1` (`lineup_elo_diff`) | `+5.0306` gold/Elo | `+503.1` gold per 100 Elo |
| | `σ_u` (series-team SD) | `400.75` gold | Team-aligned within-series cov = `321,200.3` gold² (`= 2 σ_u²`; ~8.0% ICC) |
| | `σ` (game noise SD) | `1,923.44` gold | Total residual SD = `2,005.20` gold |
| **Win model** | `a0` (blue intercept) | `+0.1912` logit | At `G15 = 0, elo_diff = 0` (`p0 = 54.8%`) |
| | `a1` (`lineup_elo_diff`) | `+0.007434` /Elo | `+0.7434` per 100 Elo |
| | `b` (`G15 / 1000`) | `+0.5778` /1k gold | Shared slope (D-016) |
| | `σ_v` (series-team logit SD) | `0.2` | Real within-series Pearson corr `+0.0227`; simulated grid `{0: +0.0025, 0.2: +0.0158, 0.4: +0.0523, 0.6: +0.1001, 0.8: +0.1613}` |

Planted effect parameter conversions under these frozen base parameters:
- **Spread (`S`):** `κ = ln(1 + size)` = `0.0953` (10%), **`0.1398` (15%)**, `0.1823` (20%).
- **Recovery (`R`, at −2,000g deficit, `elo_diff = 0`):** `θ` = `0.1190` (5pp), **`0.1749` (7.5pp)**, `0.2289` (10pp) per 1,000g deficit.
- **Win pair intercept (`T3-W`, at `G15 = 0, elo_diff = 0`):** `δ_W` = `0.2045` (5pp), **`0.4175` (10pp)** per pair.

---

## 2. Pre-registered decision table (B4 and B5 verdicts)

Rule (`PLAN.md` §4): a family carries a verdict in B4/B5 only if, at the decision size of the truth it is built for (`n = 50` replications), its detection rate is **≥ 50%** AND its zero-scenario false-positive rate (`n = 100` replications) is **≤ 10%** (for F3, also `≤ 10%` across T2 scenarios). Otherwise it runs in B4/B5 as descriptive, labeled **"not estimable here"**, never "no effect".

| Family | Kind | Judged on (decision size) | Detection rate [95% Wilson CI] | Zero FPR (n = 100) [95% CI] | Extra FPR (F3 on T2) | B4 / B5 Verdict |
|---|---|---|---:|---:|---:|---|
| **F1** (labels) | **L** | `T1_L_500` (500g) | **37/50 (74.0%)** `[60.4, 84.1]` | 0/100 (0.0%) `[0.0, 3.7]` | — | **verdict-carrying** |
| **F1** (labels) | **S** | `T1_S_15` (15%) | 22/50 (44.0%) `[31.2, 57.7]` | 0/100 (0.0%) `[0.0, 3.7]` | — | **not estimable here** |
| **F1** (labels) | **R** | `T1_R_7.5` (7.5pp) | 3/50 (6.0%) `[2.1, 16.2]` | 1/100 (1.0%) `[0.2, 5.4]` | — | **not estimable here** |
| *F1 slope-only* | *R* | `T1_R_7.5` (`F1 vs F1_noslope`) | 5/50 (10.0%) `[4.3, 21.4]` | 2/100 (2.0%) `[0.6, 7.0]` | — | **not estimable here** |
| **F2** (learned main) | **L** | `T2_L_500` (500g) | 19/50 (38.0%) `[25.9, 51.8]` | 0/100 (0.0%) `[0.0, 3.7]` | — | **not estimable here** |
| **F2** (vol. index) | **S** | `T2_S_15` (15%) | 0/50 (0.0%) `[0.0, 7.1]` | 0/100 (0.0%) `[0.0, 3.7]` | — | **not estimable here** |
| **F2** (learned main+slope) | **R** | `T2_R_7.5` (7.5pp) | 1/50 (2.0%) `[0.4, 10.5]` | 1/100 (1.0%) `[0.2, 5.4]` | — | **not estimable here** |
| *F2 slope-only* | *R* | `T2_R_7.5` (`F2 vs F2_noslope`) | 2/50 (4.0%) `[1.1, 13.5]` | 0/100 (0.0%) `[0.0, 3.7]` | — | **not estimable here** |
| **F3** (interactions) | **L** | `T3_L_500` (`F3 vs F2`) | 3/50 (6.0%) `[2.1, 16.2]` | 4/100 (4.0%) `[1.6, 9.8]` | max 10.0% (5/50 on `T2_L_500`) | **not estimable here** |
| **F3** (interactions) | **W** | `T3_W_10` (`F3 vs F2`) | 6/50 (12.0%) `[5.6, 23.8]` | 6/100 (6.0%) `[2.8, 12.5]` | max 16.0% (8/50 on `T2_R_7.5`) | **not estimable here** |
| **F4** (hybrid) | **L** | `T1_L_500` / `T2_L_500` | **T1: 34/50 (68.0%)** `[54.2, 79.2]` · T2: 10/50 (20.0%) `[11.2, 33.0]` | 1/100 (1.0%) `[0.2, 5.4]` | — | **verdict-carrying** *(via T1; T2 fails)* |
| **F4** (hybrid) | **R** | `T1_R_7.5` / `T2_R_7.5` | T1: 1/50 (2.0%) · T2: 0/50 (0.0%) | 1/100 (1.0%) `[0.2, 5.4]` | — | **not estimable here** |
| *F4 slope-only* | *R* | `T1_R_7.5` / `T2_R_7.5` (`F4 vs F4_noslope`) | T1: 3/50 (6.0%) · T2: 0/50 (0.0%) | 1/100 (1.0%) `[0.2, 5.4]` | — | **not estimable here** |

**Bottom line for B4 and B5:**
- **B4 (Exposure — G15 location `L`):** Only **F1** (74.0%) and **F4** (68.0% on T1) carry verdicts at the 500g decision size. **F2** (38.0% at 500g, rising to 98.0% at 1,000g) and **F3** (6.0% vs. F2) are **not estimable here** at the decision size and run as descriptive.
- **B4 (Exposure — G15 spread `S`):** **F1** reaches 44.0% at 15% (and 76.0% at 20%), just short of the 50% bar at the 15% decision size; **F2**'s volatility index sits at 0.0%. Both are **not estimable here** at 15%.
- **B5 (Recovery — conditional win `R` and slopes):** Every family and every draft-dependent slope test is **not estimable here** by out-of-fold log loss at 7.5pp (2–10% detection). However, see §5 below for an important finding on F1's single-parameter `engage` tilt CI (54% at 7.5pp, 92% at 10pp).

---

## 3. Detection rates, false-positive rates, and mean gains across all 23 scenarios

Level: simulation replication (`n = 50` per planted scenario; `n = 100` for `zero`; each replication scores `580` test Draft dev games across `258` series). Gain vs. F0 is CRPS reduction in gold for `L` and `S`, and log-loss reduction for `R` and `W` (positive = better than F0).

### Zero scenario — False-positive rates (`n = 100` replications)

| Kind | Family / Test | False positives | FPR [95% Wilson CI] | Mean gain vs. baseline |
|---|---|---:|---|---:|
| **L** | `F1 vs F0` | 0 / 100 | 0.0% `[0.0, 3.7]` | −2.41 g |
| **L** | `F2 vs F0` | 0 / 100 | 0.0% `[0.0, 3.7]` | −1.69 g |
| **L** | `F4 vs F0` | 1 / 100 | 1.0% `[0.2, 5.4]` | −4.07 g |
| **L** | `F3 vs F2` | 4 / 100 | 4.0% `[1.6, 9.8]` | +0.00 g |
| **S** | `F1 vs F0` | 0 / 100 | 0.0% `[0.0, 3.7]` | −0.67 g |
| **S** | `F2 vs F0` | 0 / 100 | 0.0% `[0.0, 3.7]` | −3.47 g |
| **R** | `F1 vs F0` | 1 / 100 | 1.0% `[0.2, 5.4]` | −0.0047 |
| **R** | `F2 vs F0` | 1 / 100 | 1.0% `[0.2, 5.4]` | −0.0017 |
| **R** | `F4 vs F0` | 1 / 100 | 1.0% `[0.2, 5.4]` | −0.0069 |
| **R** | `F1_tilt vs F1_noslope` | 2 / 100 | 2.0% `[0.6, 7.0]` | −0.0027 |
| **R** | `F2_slope vs F2_noslope` | 0 / 100 | 0.0% `[0.0, 3.7]` | −0.0006 |
| **R** | `F4_slope vs F4_noslope` | 1 / 100 | 1.0% `[0.2, 5.4]` | −0.0037 |
| **R** | `F1 engage-tilt 95% cluster CI > 0` (b1–5) | 2 / 100 | 2.0% `[0.6, 7.0]` (2-sided: 3.0%) | −0.039 logit |
| **W** | `F3 vs F2` | 6 / 100 | 6.0% `[2.8, 12.5]` | +0.0000 |

Every zero-scenario false-positive rate is comfortably within the 10% cap (`0.0%–6.0%`).

### Kind L — G15 location (`n = 50` replications per scenario; CRPS gain in gold)

| Scenario | Size | `F1` det. (mean gain) | `F2` det. (mean gain) | `F4` det. (mean gain) | `F3 vs F2` det. (mean gain) |
|---|---|---:|---:|---:|---:|
| `T1_L_250` | 250g | 5/50 (10.0%) `+4.34` | 1/50 (2.0%) `−1.99` | 2/50 (4.0%) `+1.51` | — |
| **`T1_L_500`** | **500g** | **37/50 (74.0%)** `+32.83` | 20/50 (40.0%) `+10.55` | **34/50 (68.0%)** `+31.46` | — |
| `T1_L_1000` | 1,000g | 50/50 (100.0%) `+122.27` | 42/50 (84.0%) `+58.36` | 50/50 (100.0%) `+121.26` | — |
| `T2_L_250` | 250g | 0/50 (0.0%) `−2.64` | 1/50 (2.0%) `−0.75` | 0/50 (0.0%) `−2.66` | 1/50 (2.0%) `+0.00` |
| **`T2_L_500`** | **500g** | 0/50 (0.0%) `−2.48` | 19/50 (38.0%) `+10.28` | 10/50 (20.0%) `+7.55` | 5/50 (10.0%) `−0.00` |
| `T2_L_1000` | 1,000g | 3/50 (6.0%) `+0.45` | 49/50 (98.0%) `+78.30` | 49/50 (98.0%) `+74.01` | 2/50 (4.0%) `+0.00` |
| `T3_L_250` | 250g/pair | 0/50 (0.0%) `−2.98` | 0/50 (0.0%) `−1.96` | 0/50 (0.0%) `−4.70` | 2/50 (4.0%) `−0.00` |
| **`T3_L_500`** | **500g/pair** | 0/50 (0.0%) `−3.17` | 3/50 (6.0%) `−1.73` | 0/50 (0.0%) `−4.75` | 3/50 (6.0%) `−0.00` |

### Kind S — G15 spread (`n = 50` replications per scenario; CRPS gain in gold)

| Scenario | Size | `F1` det. [95% CI] (mean gain) | `F2` det. [95% CI] (mean gain) |
|---|---|---:|---:|
| `T1_S_10` | 10% | 17/50 (34.0%) `[22.4, 47.8]` (`+2.34`) | 0/50 (0.0%) `[0.0, 7.1]` (`−2.99`) |
| **`T1_S_15`** | **15%** | 22/50 (44.0%) `[31.2, 57.7]` (`+4.44`) | 0/50 (0.0%) `[0.0, 7.1]` (`−3.11`) |
| `T1_S_20` | 20% | **38/50 (76.0%)** `[62.6, 85.7]` (`+9.44`) | 1/50 (2.0%) `[0.4, 10.5]` (`−1.73`) |
| `T2_S_10` | 10% | 1/50 (2.0%) `[0.4, 10.5]` (`−0.72`) | 1/50 (2.0%) `[0.4, 10.5]` (`−3.09`) |
| **`T2_S_15`** | **15%** | 0/50 (0.0%) `[0.0, 7.1]` (`−0.59`) | 0/50 (0.0%) `[0.0, 7.1]` (`−3.65`) |
| `T2_S_20` | 20% | 5/50 (10.0%) `[4.3, 21.4]` (`−0.36`) | 1/50 (2.0%) `[0.4, 10.5]` (`−1.31`) |

### Kinds R and W — Conditional win recovery and T3 win intercepts (`n = 50` replications per scenario; log-loss gain)

| Scenario | Size | `F1` det. (gain) | `F2` det. (gain) | `F4` det. (gain) | `F1_tilt vs noslope` | `F2_slope vs noslope` | `F1 engage-tilt CI > 0` (b1–5) |
|---|---|---:|---:|---:|---:|---:|---:|
| `T1_R_5` | 5pp | 0/50 (0.0%) `−0.0022` | 1/50 (2.0%) `−0.0027` | 0/50 (0.0%) `−0.0048` | 4/50 (8.0%) | 0/50 (0.0%) | 24/50 (48.0%) |
| **`T1_R_7.5`** | **7.5pp** | 3/50 (6.0%) `+0.0007` | 2/50 (4.0%) `−0.0015` | 1/50 (2.0%) `−0.0011` | 5/50 (10.0%) | 1/50 (2.0%) | **27/50 (54.0%)** |
| `T1_R_10` | 10pp | 8/50 (16.0%) `+0.0055` | 5/50 (10.0%) `−0.0004` | 5/50 (10.0%) `+0.0038` | 7/50 (14.0%) | 9/50 (18.0%) | **46/50 (92.0%)** |
| `T2_R_5` | 5pp | 0/50 (0.0%) `−0.0053` | 3/50 (6.0%) `−0.0024` | 0/50 (0.0%) `−0.0080` | 0/50 (0.0%) | 4/50 (8.0%) | 1/50 (2.0%) |
| **`T2_R_7.5`** | **7.5pp** | 0/50 (0.0%) `−0.0046` | 1/50 (2.0%) `−0.0015` | 0/50 (0.0%) `−0.0059` | 0/50 (0.0%) | 2/50 (4.0%) | 4/50 (8.0%) |
| `T2_R_10` | 10pp | 0/50 (0.0%) `−0.0060` | 4/50 (8.0%) `−0.0007` | 0/50 (0.0%) `−0.0067` | 0/50 (0.0%) | 11/50 (22.0%) | 1/50 (2.0%) |
| `T3_W_5` | 5pp/pair | 0/50 (0.0%) `−0.0021` | 0/50 (0.0%) `−0.0018` | 0/50 (0.0%) `−0.0040` | — | `F3 vs F2`: 6/50 (12.0%) | — |
| **`T3_W_10`** | **10pp/pair** | 0/50 (0.0%) `−0.0029` | 4/50 (8.0%) `−0.0008` | 0/50 (0.0%) `−0.0035` | — | `F3 vs F2`: 6/50 (12.0%) | — |

---

## 4. Between-family discrimination table (B4 / B5 comparisons)

Rule (`PLAN.md` §4): verdict-carrying iff at the decision size (`n = 50` reps), the comparison picks the truth-favored side in **≥ 50%** of replications and the wrong side in **≤ 10%**.

| Comparison | Kind | Scenario | Expected side | Picks expected | Picks wrong side | Mean gain (`A − B`) | Verdict |
|---|---|---|---|---:|---:|---:|---|
| **F1 vs. F2** | **L** | `T1_L_500` | F1 | **30/50 (60.0%)** | 0/50 (0.0%) | `+22.28 g` | **verdict-carrying** |
| **F1 vs. F2** | **L** | `T2_L_500` | F2 | 16/50 (32.0%) | 0/50 (0.0%) | `−12.76 g` | **not estimable here** *(100% at 1,000g)* |
| **F1 vs. F2** | **S** | `T1_S_15` | F1 | **38/50 (76.0%)** | 0/50 (0.0%) | `+7.55 g` | **verdict-carrying\*** *(see caveat below)* |
| **F1 vs. F2** | **S** | `T2_S_15` | F2 | 0/50 (0.0%) | **14/50 (28.0%)** | `+3.05 g` | **not estimable here** |
| **F1 vs. F2** | **R** | `T1_R_7.5` | F1 | 3/50 (6.0%) | 1/50 (2.0%) | `+0.0022` | **not estimable here** |
| **F1 vs. F2** | **R** | `T2_R_7.5` | F2 | 7/50 (14.0%) | 1/50 (2.0%) | `−0.0031` | **not estimable here** |
| **F3 vs. F2** | **L** | `T3_L_500` | F3 | 3/50 (6.0%) | 9/50 (18.0%) | `−0.00 g` | **not estimable here** |
| **F3 vs. F2** | **W** | `T3_W_10` | F3 | 6/50 (12.0%) | 1/50 (2.0%) | `+0.0000` | **not estimable here** |
| **F4 vs. best(F1, F2)** | **L** | `T1_L_500` | F4 | 6/50 (12.0%) | 0/50 (0.0%) | `+1.90 g` | **not estimable here** *(best12: F1 43, F2 7)* |
| **F4 vs. best(F1, F2)** | **L** | `T2_L_500` | F4 | 1/50 (2.0%) | 9/50 (18.0%) | `−2.73 g` | **not estimable here** *(best12: F2 50)* |
| **F4 vs. best(F1, F2)** | **L** | `zero` (n=100) | — | 1/100 (1.0%) | 14/100 (14.0%) | `−1.76 g` | descriptive *(best12: F2 82, F1 18)* |
| **F4 vs. best(F1, F2)** | **R** | `T1_R_7.5` | F4 | 2/50 (4.0%) | 3/50 (6.0%) | `+0.0000` | **not estimable here** *(best12: F2 35, F1 15)* |
| **F4 vs. best(F1, F2)** | **R** | `T2_R_7.5` | F4 | 1/50 (2.0%) | 12/50 (24.0%) | `−0.0042` | **not estimable here** *(best12: F2 47, F1 3)* |
| **F4 vs. best(F1, F2)** | **R** | `zero` (n=100) | — | 1/100 (1.0%) | 22/100 (22.0%) | `−0.0043` | descriptive *(best12: F2 86, F1 14)* |

**\*Important caveat on `F1 vs. F2` for spread (`S`):** Although `F1` beats `F2` in 76.0% of `T1_S_15` replications (0.0% wrong), `F1` **also** beats `F2` in **24.0%** of `zero` replications (24/100) and **28.0%** of `T2_S_15` replications (14/50). This happens because `F2-S` calibrates `log σ` on an in-sample ridge volatility index `v_g`, paying a `~3.5g` CRPS noise penalty even when `λ = 1000` is selected (49/50 reps on `T2_S_15`). Therefore `F1` beating `F2` on `S` does **not** discriminate label-aligned from champion-specific spread — in B4, `F1-S` should be judged against `F0-S`, not credited for beating `F2-S`.

---

## 5. Recovery of truth & diagnostic insights

### Recovery-of-truth summaries (`n = 50` replications per scenario)

| Truth | Kind | Scenario | Family | Metric | Mean (Median) | SD |
|---|---|---|---|---|---:|---:|
| **T1** | **L** | `T1_L_250 / 500 / 1000` | F1 | `est / true` scaling coef | `1.002 / 1.053 / 0.991` (`0.961 / 1.031 / 0.986`) | `0.625 / 0.256 / 0.130` |
| **T1** | **L** | `T1_L_250 / 500 / 1000` | F4 | `est / true` scaling coef | `1.012 / 1.053 / 0.990` (`0.992 / 1.034 / 0.983`) | `0.633 / 0.257 / 0.131` |
| **T1** | **S** | `T1_S_10 / 15 / 20` | F1 | `est / true` scaling-sum `κ` | `0.904 / 0.945 / 0.969` (`0.892 / 0.929 / 0.957`) | `0.369 / 0.236 / 0.200` |
| **T1** | **R** | `T1_R_5 / 7.5 / 10` | F1 | `est / true` engage-tilt `θ` | `1.167 / 0.922 / 1.037` (`1.121 / 0.975 / 1.054`) | `0.640 / 0.453 / 0.312` |
| **T2** | **L** | `T2_L_250 / 500 / 1000` | F2 | Spearman (`≥20` picks, n=73) | `0.331 / 0.572 / 0.750` (`0.334 / 0.577 / 0.755`) | `0.107 / 0.087 / 0.049` |
| **T2** | **L** | `T2_L_250 / 500 / 1000` | F4 | Spearman (`≥20` picks, n=73) | `0.214 / 0.489 / 0.727` (`0.205 / 0.506 / 0.733`) | `0.123 / 0.109 / 0.056` |
| **T2** | **S** | `T2_S_10 / 15 / 20` | F2 | Spearman (`≥20` picks, n=73) | `0.239 / 0.298 / 0.382` (`0.244 / 0.290 / 0.371`) | `0.100 / 0.105 / 0.109` |
| **T2** | **R** | `T2_R_5 / 7.5 / 10` | F2 | Spearman (`≥20` picks, n=73) | `0.220 / 0.320 / 0.394` (`0.210 / 0.320 / 0.386`) | `0.114 / 0.118 / 0.102` |
| **T2** | **R** | `T2_R_5 / 7.5 / 10` | F4 | Spearman (`≥20` picks, n=73) | `0.133 / 0.151 / 0.211` (`0.134 / 0.145 / 0.209`) | `0.139 / 0.133 / 0.138` |
| **T3** | **L** | `T3_L_250 / 500` | F3 | Top-20 hits / 20 (eligible / all) | `0.24 / 0.50` (`0.18 / 0.42` all pairs) | `0.48 / 0.68` |
| **T3** | **W** | `T3_W_5 / 10` | F3 | Top-20 hits / 20 (eligible / all) | `0.18 / 0.40` (`0.14 / 0.32` all pairs) | `0.44 / 0.67` |

### Why each pattern happened (statistical takeaways for B4 and B5)

1. **F1 is unbiased across all three T1 kinds, but parameter count drives out-of-fold power on `R`:** F1 recovers the true planted coefficient almost without bias (`est/true` = `1.05` on `T1_L_500`, `0.95` on `T1_S_15`, `0.92` on `T1_R_7.5`). On `T1_R_7.5`, F1's **single-parameter series-clustered 95% CI on the `engage` tilt** excludes 0 on the positive side in **54.0%** (27/50) of replications (and **92.0%** at 10pp, with **2.0%** zero FPR). Yet F1's **out-of-fold log-loss gain** (`F1 vs F0`) detects only **6.0%** at 7.5pp (16.0% at 10pp), because fitting 8 unpenalized draft parameters (7 of which are zero under T1-R) adds ~`0.005` log-loss variance — larger than the ~`0.001–0.005` expected log-loss improvement of a single deficit-only tilt! In B5, reporting F1's pre-registered `engage` tilt coefficient CI alongside out-of-fold log loss (and/or a focused 1-score H2 test) is essential so a genuine ~7.5–10pp recovery effect isn't drowned by 7 noise parameters.
2. **F2 has real ranking skill on G15 location (`L`) even just below the 50% verdict bar:** At `T2_L_500`, F2 detects 38.0% (`[25.9%, 51.8%]`) — just below 50%, with a solid Spearman rank correlation of **0.572** across the 73 `≥ 20`-pick champions, jumping to **98.0%** detection (`Spearman 0.750`) at 1,000g. Inner-split tuning behaves cleanly: `λ = 1000` is picked 73/100 times under `zero`, relaxing to `λ = 100` (31/50) at 500g and `λ = 30` (29/50) at 1,000g. On `S` and `R`, per-champion learning is genuinely data-starved (0–2% detection at decision sizes).
3. **F4 (hybrid) protects against T1 without matching pure F2 on T2:** Under `T1_L_500`, F4 automatically shrinks its champion residual (`λ = 1000` in 35/50 reps) and achieves **68.0%** detection (nearly matching F1's 74.0%). Under `T2_L_500`, paying 4 unpenalized degrees of freedom for unrelated labels costs F4 ~2.7g CRPS vs. F2 (`20.0%` vs `38.0%` detection; Spearman `0.489` vs `0.572`), though both hit **98.0%** at 1,000g. Note also that `F4` rarely beats `best(F1, F2)` significantly when the truth is purely T1 or purely T2 (by design, F4's niche is a *mixed* world where labels explain part of the signal and champion residuals explain the rest).
4. **F3 (low-rank interactions) is decisively not estimable at this sample size:** Across 750 training games and 1,197 candidate pairs, inner validation almost always shrinks F3 to `λ ∈ {300, 3000}` (50/50 reps on `T3_L_500`, 47/50 on `T3_W_10`), yielding 6% (`L`) and 12% (`W`) detection vs. F2 and <0.5/20 top-20 pair recovery. Per `ADDENDUM` §5, F3 should be treated strictly as descriptive ("not estimable here") or dropped from B4/B5 if schedule tightens.

### Realized T2–label correlations (Phase 2 verification, `n = 150` reps per kind)

| Kind | Label score | Mean `r` | SD `r` | Mean `|r|` |
|---|---|---:|---:|---:|
| **L** | `scaling` | `+0.0173` | `0.1284` | `0.1021` |
| **L** | `engage` | `−0.0161` | `0.1167` | `0.0938` |
| **L** | `hard_cc` | `+0.0019` | `0.1259` | `0.1013` |
| **L** | `engage × hard_cc` | `+0.0031` | `0.0607` | `0.0467` |
| **S** | `scaling` | `+0.0196` | `0.1210` | `0.0985` |
| **S** | `engage` | `+0.0028` | `0.1418` | `0.1117` |
| **S** | `hard_cc` | `+0.0143` | `0.1185` | `0.0944` |
| **R** | `scaling` | `−0.0046` | `0.1085` | `0.0888` |
| **R** | `engage` | `+0.0063` | `0.1302` | `0.1012` |
| **R** | `hard_cc` | `−0.0010` | `0.1112` | `0.0890` |
| **R** | `engage × hard_cc` | `+0.0008` | `0.0509` | `0.0401` |

All mean correlations lie within `[-0.016, +0.020]`, confirming T2 champion draws are genuinely orthogonal to the frozen D-017 labels.

---

## 6. Limitations

- **Upper bound on real power:** C0 simulates a stationary world (constant parameters across 2025–2026, no meta drift, no off-season rating miscalibration). Real confirmation power in B4/B5 may be lower when patch or season drift is present (measured in A6).
- **No role or player-on-champion terms:** Left out by design in C0 (D-011, D-015).

## 7. JetBrains tools used

Built `src/research/draft_models.py`, `src/research/power_sim.py`, their synthetic-data `pytest` suites, and `research/C0_power_check/run.py` using Junie in PyCharm (`.venv`, Python 3.13.5). Created, executed, and visually inspected `research/C0_power_check/C0_power.ipynb` directly inside PyCharm's integrated Jupyter notebook kernel, then cleared all cell outputs for clean version control.
