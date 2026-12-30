# C0: Power check by simulation — plan

Written: 2026-12-29 (pre-run, before estimating base parameters or running any replication) · Source brief: `docs/research/BRIEF_C0_POWER_CHECK.md` · Branch: `v0.1` · Design: `docs/research/ADDENDUM_2026-12-28_BITTER_LESSON.md` §2–§3 (`DECISIONS.md` D-015), with D-016 for the early-game state (raw G15, one shared slope) and D-014 for pregame context (A5 M4 lineup-rating difference).

> **Simulated-outcomes notice:** C0 uses the real development drafts, ratings, blocks and series, but **simulated outcomes only**. Real outcomes (`win`, `G15`) are read **only for blocks 1–5** and **only once** to set the simulation's base parameters. Blocks 6–9 contribute drafts, ratings, series and block labels, never outcomes. **The vault is never read.** No real outcome is scored, so `research/README.md`'s "Comparisons made so far" count does not change.

> **Frozen labels (D-017):** `derived/research/labels/champion_labels.csv` (read-only, local only), frozen as of **2026-12-29**, verified SHA-256 `2403f849ab978611df9b0196f2109ad475662514af4b4c81b5a18c198117ee38`. All 154 rows have `scaling` (`1/2/3`), `engage` (`0/1/2`) and `hard_cc` (`0/1/2`) populated; label columns are mapped by prefix (`scaling ( 1 / 2 / 3)`, `engage (0 / 1 / 2)`, `hard_cc (0 / 1 / 2)`).

---

## Pre-registration

**Question.** At the real development sample (Draft universe, blocks 1–9), which model families can detect a planted draft effect on (a) the location of G15, (b) the spread of G15, and (c) recovery from a G15 deficit? How often do they report an effect that isn't there? Can the B4/B5 comparisons between families tell the right family from the wrong one?

**Universe and level.** Draft universe (`draft_eligible == True`), development games, blocks 1–9 (1,330 games across 615 series: blocks 1–5 = 750 games [blocks 1–3 = 452, blocks 4–5 = 298]; blocks 6–9 = 580 games / 258 series). Game level, blue's perspective (blue minus red). Context = intercept + the A5 M4 lineup-rating difference (`lineup_elo_diff`) from `derived/research/A5/ratings_asof.parquet` (D-014), taken as given covariates. Champion × role terms and player-on-champion terms are left out of every family in C0 (D-011, D-015).

### 1. The simulated world

Every replication keeps the real drafts, ratings, blocks and series, and simulates G15 and the win for every development game.

**Base parameters**, estimated once on real blocks 1–5 outcomes, then frozen and recorded in `PLAN.md`'s Deviations section before any replication runs:

- **G15 model:** `G15 = μ0 + μ1 · elo_diff + (u_series,blue − u_series,red) + ε`, with `ε ~ Normal(0, σ²)`.
- **Win model:** `logit P(blue wins) = a0 + a1 · elo_diff + b · G15/1000 + (v_series,blue − v_series,red)`.
- **Series-team effects** `(u, v)`: one draw per team per series, so they follow the team when it changes side between games. Their SDs are estimated on blocks 1–5 by method of moments: the covariance of team-aligned residuals between games of the same series, for G15 directly, and for the win on Pearson residuals, by picking from `{0, 0.2, 0.4, 0.6, 0.8}` the logit SD whose simulated within-series residual correlation matches the real one. Floor at 0.

**Planted draft effects** come in three families of truth and three outcome kinds. Every draft score `z` is standardized over the development games (mean 0, SD 1).

| Kind | What is planted | How the size is defined |
|---|---|---|
| **L**, location of G15 | Add `size · z_L` to the mean of G15 | `size` = gold added by a 1-SD better draft. A 1-SD shift of 250 equals a gap of about 400 gold between the top and bottom halves of drafts |
| **S**, spread of G15 | Multiply `σ` by `exp(κ · z_S)`, `κ = ln(1 + size)` | `size` = % increase in the SD of G15 for a 1-SD more volatile game |
| **R**, recovery | Add `θ · (z_R,blue · d_blue − z_R,red · d_red) / 1000` to the win logit, where `d_blue = max(−G15, 0)` and `d_red = max(G15, 0)` are each team's deficit | `θ` is solved so that a team at `z_R = +1`, compared with `z_R = 0`, behind by 2,000 gold at minute 15, with `elo_diff = 0`, gains `size` percentage points of win probability under the base curve. No effect when the team isn't behind |

For **L**, `z_L` is a blue-minus-red difference. For **S**, `z_S` is a game-level sum over both teams, since a game's volatility belongs to both sides. For **R**, `z_R` is a team-level score (standardized over team-games).

**Truth families:**

| Truth | L | S | R |
|---|---|---|---|
| **T1**, label-aligned (Phase 2) | `z_L = −(team-average scaling, blue minus red)`: early compositions get ahead (H1) | `z_S = −(average scaling, blue + red)`: early games are more volatile | `z_R = team-average engage` (H2) |
| **T2**, champion-specific | Each champion gets an effect `e_c ~ N(0, 1)`, drawn independently of the labels; `z_L = Σ blue e_c − Σ red e_c`, standardized | Each champion gets a volatility `v_c ~ N(0, 1)`; `z_S = Σ over all 10 picks`, standardized | Each champion gets `r_c ~ N(0, 1)`; `z_R = Σ over the team's 5 picks`, standardized |
| **T3**, interaction | 20 pairs: 10 same-team synergy pairs and 10 cross-team counter pairs, drawn at random among pairs co-occurring in at least 15 development games, random signs. A pair adds `±size` gold to its team's G15 | not planted | **W** instead of R: a pair adds `±size` points of win probability at G15 = 0 for its team (an intercept, not a tilt, because F3 has no interaction tilts) |

Champions' T2 effects are drawn independently for every replication. A common champion therefore moves more games than a rare one, in proportion to how often it was picked. T3's pairs also shift the average of the champions in them, so part of a pair effect looks like a main effect. That is intended: F3 vs. F2 measures what the interaction adds beyond that.

**Sizes** (the decision size, used by the decision rule, is in bold):

| Kind | Sizes |
|---|---|
| L (T1, T2) | 250, **500**, 1,000 gold |
| S (T1, T2) | 10%, **15%**, 20% |
| R (T1, T2) | 5, **7.5**, 10 points |
| L (T3) | 250, **500** gold per pair |
| W (T3) | 5, **10** points per pair |

**Scenarios:** one zero scenario (no draft effect anywhere; scored for every test), T1 × 9, T2 × 9, T3 × 4: **23 scenarios.**

**Replications:** 50 per scenario, and **100 for the zero scenario**, since the false-positive rate is judged against 10%. Seeds are deterministic per `(scenario, replication)` from base seed `20261229`, so Phase 2 regenerates exactly the same datasets as Phase 1.

### 2. The families, as fitted in each replication

All families are fitted on blocks 1–5 and scored on blocks 6–9. Draft features are blue minus red unless stated.

| Family | L: G15 location (Gaussian, constant σ) | S: G15 spread (location-scale Gaussian) | R and W: win (logistic) |
|---|---|---|---|
| **F0** context | intercept + `elo_diff` | F0 location, `log σ` constant | intercept + `elo_diff` + `G15/1000` (shared slope, D-016) |
| **F1** labels | F0 + team-average `scaling`, `engage`, `hard_cc`, `engage × hard_cc` (4 terms, unpenalized; `engage` and `hard_cc` centered on their development means before the product, since they correlate 0.39) | F0 location; `log σ ~` blue + red sums of the three labels (3 terms) | F0 + the 4 label differences (intercepts) + 4 label tilts (`z · d_blue − z · d_red`, as in R) |
| **F2** learned main effects | F0 + one column per champion (+1 if blue picked it, −1 if red), ridge | F0 location; `log σ ~` one learned volatility index: ridge of `log(squared F0 residual)` on champion indicators (all 10 picks, +1 each), fitted on training only, summed per game | F0 + champion columns (ridge) + one learned slope index: per-champion weights `ρ_c` on the columns `1[c ∈ blue] · d_blue − 1[c ∈ red] · d_red`, with its own heavier ridge penalty |
| **F3** learned interactions | F2 + low-rank synergy `Σ_{i<j in team} ⟨w_i, w_j⟩` (blue minus red) and low-rank counters `Σ_{i∈blue, j∈red} (⟨p_i, q_j⟩ − ⟨p_j, q_i⟩)`, rank 1 or 2 | not fitted | F2's intercept part + the same interaction terms; no tilts |
| **F4** hybrid | F1's 4 terms unpenalized + champion columns ridge-penalized (each champion's effect shrinks toward its label prediction) | not fitted | F1's terms unpenalized + F2's champion columns and slope index, penalized |

- **F3 vectors** exist only for champions with at least 20 picks in the fitting data; the others get zero. Fitted by penalized L-BFGS from a small seeded random start.
- **Penalties** are chosen inside each replication: fit on blocks 1–3, validate on blocks 4–5, pick from `{0.3, 1, 3, 10, 30, 100, 300, 1000}` (F3: `rank ∈ {1, 2} × λ ∈ {3, 30, 300, 3000}`), then refit on blocks 1–5. This mirrors B4/B5's tuning.
- Every family with antisymmetric features must satisfy: swapping blue and red flips the sign of the predicted G15 mean, or of the win logit apart from the side intercept. Tested.

### 3. What is scored

On blocks 6–9 (Draft universe, development games), per replication:

- **L:** CRPS of the Gaussian predictive (closed form), `σ` from training residuals.
- **S:** CRPS of the location-scale predictive.
- **R, W:** log loss.
- **Gain vs. F0** for each family, with a 95% paired series-bootstrap interval (2,000 resamples, seed fixed per replication).
- **Between-family comparisons** used in B4/B5: F1 vs. F2, F3 vs. F2, and F4 vs. the better of F1 and F2 (the one with the lower validation loss on blocks 4–5).
- **Recovery of the truth:** T1, the estimated F1 coefficient on the planted score over the true one; T2, the Spearman correlation between estimated and true champion effects (F2, F4), for champions with at least 20 picks; T3, how many of the 20 planted pairs are among F3's 20 largest pair effects.
- **Slope identifiability (R):** F2 with the slope index vs. F2 without it, and F1's tilt coefficient interval.

Per family, kind and scenario: **detection rate** (gain vs. F0 above 0 with the interval excluding 0), mean gain, and recovery-of-truth summaries. Under the zero scenario, the same rate is the **false-positive rate**.

### 4. Decision rule (fixed now)

**A family carries a verdict in B4/B5** for an outcome kind only if, at the decision size of the truth it is built for, its detection rate is **at least 50%**, and its false-positive rate under the zero scenario is **at most 10%**. Otherwise it runs in B4/B5 as descriptive, labeled **"not estimable here"**, never "no effect".

| Family | Judged on |
|---|---|
| F1 | T1 |
| F2 | T2 |
| F3 | T3, as F3 vs. F2 (F3 must also not beat F2 with the interval excluding 0 in more than 10% of T2 and zero replications) |
| F4 | T1 and T2, each reported; passes if it passes on either |

**A between-family comparison carries a verdict** in B4/B5 only if, at the decision size, it picks the side the truth favors (F1 under T1, F2 under T2, F3 under T3) in at least 50% of replications, and the wrong side, with the interval excluding 0, in at most 10%.

Kind **S** applies only to F0, F1 and the F2 index. Kind **R** reports the slope parts separately: if only the intercepts pass, B5's draft-dependent slopes are "not estimable here".

**Not in scope:** real-outcome scoring, the choice of checkpoint (minute 15, D-015), player effects, champion × role terms, meta drift (C0's world is stationary, so its power is an upper bound; A6 looks at drift).

### 5. Pilot & run-time cut order

Before running Phase 1 or Phase 2, time two replications of every family on one scenario and record the projected full run time in Deviations below. If > 4 hours, cut in this fixed order and record each cut:

1. drop F3's rank 2;
2. shrink the penalty grid from 8 to 4 values (`3, 30, 300, 3000`);
3. lower the non-decision sizes to 25 replications.

Decision sizes never go below 50 replications, and the zero scenario never below 100.

## Expected outputs

1. Shared module `src/research/draft_models.py` + `src/research/test_draft_models.py` (reused unchanged by B4 and B5).
2. Simulation module `src/research/power_sim.py` + `src/research/test_power_sim.py`.
3. Runner `research/C0_power_check/run.py` (with `--phase 1|2`), writing per-replication results (resumable) and `derived/research/C0/summary.json`.
4. Owner review notebook `research/C0_power_check/C0_power.ipynb` (outputs cleared).
5. `research/C0_power_check/RESULT.md` and updated C0 row in `research/README.md`.

## Deviations

### 2026-12-29 — Step 1: Frozen base parameters (blocks 1–5 Draft dev games only; recorded before any full replication)

Estimated once on blocks 1–5 Draft-universe development games (**n = 750 games**, **357 series**, **566 unordered within-series pairs**; 0 vault games, 0 blocks 6–9 outcomes read) and frozen in `derived/research/C0/base_parameters.json`:

- **G15 model:** `μ0 = +195.67` gold, `μ1 = +5.0306` gold per Elo point (`+503.1` per 100 Elo), `σ_u = 400.75` gold (team-aligned within-series residual covariance `321,200.3` gold²; total residual SD `2,005.20` gold), `σ = 1,923.44` gold.
- **Win model:** `a0 = +0.1912`, `a1 = +0.007434` per Elo point (`+0.7434` per 100 Elo), `b = +0.5778` per 1,000 G15 gold, `σ_v = 0.2` (real team-aligned within-series Pearson residual correlation `+0.0227`; simulated grid means `{0: +0.0025, 0.2: +0.0158, 0.4: +0.0523, 0.6: +0.1001, 0.8: +0.1613}` over 400 MC draws).
- **T3 candidate pair pool** (co-occurring in `≥ 15` development games out of 1,330): **515** same-team synergy pairs and **682** cross-team counter pairs.
- **Implementation detail (slope penalty grid & F3-L scale):** F2/F4's separate heavier ridge penalty on the champion deficit-slope columns uses the 8-value grid `{3, 10, 30, 100, 300, 1000, 3000, 10000}` (10× the intercept grid `{0.3, ..., 1000}`). F3-L optimizes in k-gold (`G15 / 1000`) so `λ ∈ {3, 30, 300, 3000}` operates on an active shrinkage scale rather than raw gold squared.

### 2026-12-29 — Step 0: Timing pilot (2 replications per scenario type; recorded before full run)

- Measured per-replication averages: `zero` (all 4 kinds) `2.35s` P1 / `0.48s` P2; `T2_L` `2.22s` / `0.54s`; `T2_S` `0.53s` / `0.02s`; `T2_R` `0.66s` / `0.25s`; `T3_L` `1.55s` / `0.17s`; `T3_W` `0.58s` / `0.10s`; `T1_L` `0.31s` P2; `T1_S` `0.13s` P2; `T1_R` `0.41s` P2.
- **Projected full run time:** Phase 1 = **16.0 min**, Phase 2 = **5.4 min**, Total = **21.4 min (0.36 hours)** — well below the 4-hour limit. **No cuts applied.**
