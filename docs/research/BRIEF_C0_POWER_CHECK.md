# Brief for Junie: C0, power check by simulation

Written by Claude on 2026-12-29. Branch **`v0.1`**. Design: `docs/research/ADDENDUM_2026-12-28_BITTER_LESSON.md` §2–§3 (`DECISIONS.md` D-015), with D-016 for the early-game state (raw G15, one shared slope).

**What C0 is for.** B4 (exposure) and B5 (recovery) will compare five model families (F0–F4) on real outcomes. Before spending those outcomes, C0 asks: **if a draft effect of a plausible size really existed, would each family find it at this sample size, and would it avoid inventing one that isn't there?** C0 uses the real development drafts, ratings, blocks and series, but **simulated outcomes only.** No real outcome from blocks 6–9 or the vault is read, so nothing is spent.

C0 also builds the **shared module `src/research/draft_models.py`**, which B4 and B5 reuse unchanged. Write it with that in mind.

## How to use this brief (owner)

C0 runs in two phases, because half of it needs your champion labels.

> **Phase 1, now:** Read docs/research/BRIEF_C0_POWER_CHECK.md and run C0 Phase 1. Stop when the Phase 1 result is written, and don't commit.

> **Phase 2, once the labels are handed in:** Run C0 Phase 2 from docs/research/BRIEF_C0_POWER_CHECK.md. The labels are frozen as of <date>. Stop when the result is written, and don't commit.

## Rules (Junie)

- Read `CLAUDE.md`, `.junie/AGENTS.md`, `docs/research/PROTOCOL.md`, the addendum (§2, §3), `docs/research/TABLES.md`, `docs/research/LABELING_GUIDE.md`, `research/A2b_state_scorecard/RESULT.md`, and `src/research/` (`splits.py`, `metrics.py`, `asof.py`, `ratings.py`, `state_features.py`). Reuse them.
- **Real outcomes (win, G15) are read only for blocks 1–5**, and only to set the simulation's base parameters (step 1 below). Blocks 6–9 contribute drafts, ratings, series and block labels, never outcomes. **The vault is never read.**
- Universe: **Draft universe** (`draft_eligible`), development games, blocks 1–9. Game level, blue's perspective (blue minus red). Context = intercept + the A5 M4 lineup-rating difference from `derived/research/A5/ratings_asof.parquet` (D-014). Ratings are taken as given covariates.
- **Labels:** `derived/research/labels/champion_labels.csv`. Read-only: never edit, fill in or "fix" it. Phase 2 starts only when all 154 rows have `scaling`, `engage` and `hard_cc` filled in with allowed values, and the owner has given the freeze date. Record the file's SHA-256 and the freeze date in `PLAN.md` before running Phase 2. **Labels frozen 2026-12-29 (D-017)**, SHA-256 `2403f849ab978611df9b0196f2109ad475662514af4b4c81b5a18c198117ee38`: stop and report if the file's hash differs. Its label columns are headed `scaling ( 1 / 2 / 3)`, `engage (0 / 1 / 2)` and `hard_cc (0 / 1 / 2)`: map them by prefix.
- **Champion × role terms are left out** of every family in C0. Realized roles are in-game facts (D-011), and no draft-time role rule has been agreed yet. Player-on-champion terms are left out too (no player truths are planted, per D-015).
- New logic goes in `src/research/draft_models.py` + `test_draft_models.py`, and `src/research/power_sim.py` + `test_power_sim.py` (made-up data in tests). No change to `derived/` tables, `pricing_v0.py`, `app.py`, `ratings.py` or `state_features.py`. No installs without the owner's yes (numpy and scipy are enough: ridge in closed form or with L-BFGS, factorization with `scipy.optimize.minimize`). Outputs go to `derived/research/C0/` (git-ignored). Aggregates only in committed files.
- Write `research/C0_power_check/PLAN.md` **first**, by copying the pre-registration below. Then run, then `RESULT.md` and the README row.
- C0 scores no real outcomes, so the README's "Comparisons made so far" count does not change.

## Pre-registration (copy into PLAN.md)

**Question.** At the real development sample (Draft universe, blocks 1–9), which model families can detect a planted draft effect on (a) the location of G15, (b) the spread of G15, and (c) recovery from a G15 deficit? How often do they report an effect that isn't there? Can the B4/B5 comparisons between families tell the right family from the wrong one?

### 1. The simulated world

Every replication keeps the real drafts, ratings, blocks and series, and simulates G15 and the win for every development game.

**Base parameters**, estimated once on real blocks 1–5 outcomes, then frozen and recorded in `PLAN.md`'s Deviations section before any replication runs:

- **G15 model:** G15 = μ0 + μ1 · elo_diff + (u_series,blue − u_series,red) + ε, with ε ~ Normal(0, σ²).
- **Win model:** logit P(blue wins) = a0 + a1 · elo_diff + b · G15/1000 + (v_series,blue − v_series,red).
- **Series-team effects** (u, v): one draw per team per series, so they follow the team when it changes side between games. Their SDs are estimated on blocks 1–5 by method of moments: the covariance of team-aligned residuals between games of the same series, for G15 directly, and for the win on Pearson residuals, by picking from {0, 0.2, 0.4, 0.6, 0.8} the logit SD whose simulated within-series residual correlation matches the real one. Floor at 0.

**Planted draft effects** come in three families of truth and three outcome kinds. Every draft score z is standardized over the development games (mean 0, SD 1).

| Kind | What is planted | How the size is defined |
|---|---|---|
| **L**, location of G15 | Add size · z_L to the mean of G15 | size = gold added by a 1-SD better draft. A 1-SD shift of 250 equals a gap of about 400 gold between the top and bottom halves of drafts |
| **S**, spread of G15 | Multiply σ by exp(κ · z_S), κ = ln(1 + size) | size = % increase in the SD of G15 for a 1-SD more volatile game |
| **R**, recovery | Add θ · (z_R,blue · d_blue − z_R,red · d_red) / 1000 to the win logit, where d_blue = max(−G15, 0) and d_red = max(G15, 0) are each team's deficit | θ is solved so that a team at z_R = +1, compared with z_R = 0, behind by 2,000 gold at minute 15, with elo_diff = 0, gains size percentage points of win probability under the base curve. No effect when the team isn't behind |

For **L**, z_L is a blue-minus-red difference. For **S**, z_S is a game-level sum over both teams, since a game's volatility belongs to both sides. For **R**, z_R is a team-level score (standardized over team-games).

**Truth families:**

| Truth | L | S | R |
|---|---|---|---|
| **T1**, label-aligned (Phase 2) | z_L = −(team-average `scaling`, blue minus red): early compositions get ahead (H1) | z_S = −(average `scaling`, blue + red): early games are more volatile | z_R = team-average `engage` (H2) |
| **T2**, champion-specific | Each champion gets an effect e_c ~ N(0, 1), drawn independently of the labels; z_L = Σ blue e_c − Σ red e_c, standardized | Each champion gets a volatility v_c ~ N(0, 1); z_S = Σ over all 10 picks, standardized | Each champion gets r_c ~ N(0, 1); z_R = Σ over the team's 5 picks, standardized |
| **T3**, interaction | 20 pairs: 10 same-team synergy pairs and 10 cross-team counter pairs, drawn at random among pairs co-occurring in at least 15 development games, random signs. A pair adds ±size gold to its team's G15 | not planted | **W** instead of R: a pair adds ±size points of win probability at G15 = 0 for its team (an intercept, not a tilt, because F3 has no interaction tilts) |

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

**Replications:** 50 per scenario, and **100 for the zero scenario**, since the false-positive rate is judged against 10%. Seeds are deterministic per (scenario, replication) from base seed 20261229, so Phase 2 regenerates exactly the same datasets as Phase 1.

### 2. The families, as fitted in each replication

All families are fitted on blocks 1–5 and scored on blocks 6–9. Draft features are blue minus red unless stated.

| Family | L: G15 location (Gaussian, constant σ) | S: G15 spread (location-scale Gaussian) | R and W: win (logistic) |
|---|---|---|---|
| **F0** context | intercept + elo_diff | F0 location, log σ constant | intercept + elo_diff + G15/1000 (shared slope, D-016) |
| **F1** labels | F0 + team-average `scaling`, `engage`, `hard_cc`, `engage × hard_cc` (4 terms, unpenalized; engage and hard_cc centered on their development means before the product, since they correlate 0.39) | F0 location; log σ ~ blue + red sums of the three labels (3 terms) | F0 + the 4 label differences (intercepts) + 4 label tilts (z · d_blue − z · d_red, as in R) |
| **F2** learned main effects | F0 + one column per champion (+1 if blue picked it, −1 if red), ridge | F0 location; log σ ~ one learned volatility index: ridge of log(squared F0 residual) on champion indicators (all 10 picks, +1 each), fitted on training only, summed per game | F0 + champion columns (ridge) + one learned slope index: per-champion weights ρ_c on the columns 1[c ∈ blue] · d_blue − 1[c ∈ red] · d_red, with its own heavier ridge penalty |
| **F3** learned interactions | F2 + low-rank synergy Σ_{i<j in team} ⟨w_i, w_j⟩ (blue minus red) and low-rank counters Σ_{i∈blue, j∈red} (⟨p_i, q_j⟩ − ⟨p_j, q_i⟩), rank 1 or 2 | not fitted | F2's intercept part + the same interaction terms; no tilts |
| **F4** hybrid | F1's 4 terms unpenalized + champion columns ridge-penalized (each champion's effect shrinks toward its label prediction) | not fitted | F1's terms unpenalized + F2's champion columns and slope index, penalized |

- **F3 vectors** exist only for champions with at least 20 picks in the fitting data; the others get zero. Fitted by penalized L-BFGS from a small seeded random start.
- **Penalties** are chosen inside each replication: fit on blocks 1–3, validate on blocks 4–5, pick from {0.3, 1, 3, 10, 30, 100, 300, 1000} (F3: rank ∈ {1, 2} × λ ∈ {3, 30, 300, 3000}), then refit on blocks 1–5. This mirrors B4/B5's tuning.
- Every family with antisymmetric features must satisfy: swapping blue and red flips the sign of the predicted G15 mean, or of the win logit apart from the side intercept. Tested.

### 3. What is scored

On blocks 6–9 (Draft universe, development games), per replication:

- **L:** CRPS of the Gaussian predictive (closed form), σ from training residuals.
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

## Running it

**Step 0: pilot.** Time two replications of every family on one scenario. Project the full run and write the estimate into `PLAN.md`'s Deviations. If it is more than 4 hours, cut in this order and record each cut:

1. drop F3's rank 2;
2. shrink the penalty grid from 8 to 4 values (3, 30, 300, 3000);
3. lower the non-decision sizes to 25 replications.

Decision sizes never go below 50 replications, and the zero scenario never below 100.

**Save per-replication results** (one row per scenario × replication × family × kind) to `derived/research/C0/` as you go, so a crash resumes where it stopped.

**Phase 1 (no labels):** step 1 base parameters; the zero scenario, T2 and T3; families F0, F2 and F3. Write `RESULT.md` with the Phase 1 verdicts, and mark everything that needs labels as pending.

**Phase 2 (labels frozen):** record the SHA-256 and the freeze date; T1; F1 and F4 on every scenario (zero, T1, T2, T3), regenerating the Phase 1 datasets from their seeds; the between-family comparisons. Complete `RESULT.md`. Also report the realized correlation between each label score and the T2 effects, averaged over replications.

## Deliverables

1. `src/research/draft_models.py` + `test_draft_models.py`. The module builds draft design matrices from `draft_actions` (picks only, blue/red), fits F0–F4 for the three outcome kinds with a given penalty, predicts, and chooses penalties on an inner split. B4/B5 will call it as is. Tests:
   - blue/red antisymmetry for every family;
   - F4 equals F1 when the champion penalty goes to infinity;
   - ridge recovers known coefficients on a toy dataset;
   - F3 interaction terms are antisymmetric and zero for champions below the pick threshold;
   - no vault rows, and no realized-role or other in-game columns among the features.
2. `src/research/power_sim.py` + `test_power_sim.py`. Tests:
   - with zero effects, simulated G15 and win reproduce the base parameters (moments within tolerance);
   - planted z has SD 1 and the L/S sizes come out as defined;
   - θ gives the stated points at a deficit of 2,000;
   - series-team effects follow the team across sides;
   - the same seed gives the same dataset.
3. `research/C0_power_check/run.py` (with `--phase 1|2`), writing `derived/research/C0/summary.json` and the per-replication table.
4. A short notebook, `research/C0_power_check/C0_power.ipynb`, for the owner:
   - detection rate against size, one panel per kind, one line per family, with the 50% line and binomial intervals;
   - false-positive rates under the zero scenario, with the 10% line;
   - the discrimination table for the between-family comparisons;
   - the decision table: family × kind → verdict-carrying, or "not estimable here".

   Outputs cleared.
5. `PLAN.md` (written first, with an earlier timestamp than the run), `RESULT.md` (base parameters, run time and any cuts, the decision table, detection and false-positive rates with counts and intervals, recovery-of-truth summaries), the README row.
6. `python -m pytest src` passes.

**Done when** the above holds for the phase being run. **Stop there.** Claude checks the result.
