# A6: Stability of champion and composition effects — result

Run: 2026-12-30, by the owner in PyCharm (`A6_stability.ipynb`) · Code: `src/research/stability.py`, `src/research/test_stability.py` (written by Claude, D-019) · Plan: `PLAN.md` (committed `acc7ea0` before the run) · Seeds: splits 20261230, bootstrap 20261231, coefficient bootstrap 42, simulation 20261232 · Status: **done** (descriptive, no verdict).

> **Scope:** Draft universe, **blocks 1–5 only**: 750 games, 357 series, 2025-01-15 to 2025-06-04 (LCK 313, LEC 208, LTA 229). **0 vault games; 0 outcomes from blocks 6–9.** Game level, blue minus red. Labels: D-017, SHA-256 verified.

## 1. Champion effects: split-half reliability

Ridge champion effects given the lineup rating; penalty chosen by 5-fold series cross-validation (G15: 300; win: 100). Correlation over champions with at least 10 picks in each half (median 70 champions).

| Outcome | Median r over 200 random splits | Spread of r across splits | r 95% bootstrap interval | Reliability ρ (750 games) | ρ 95% interval |
|---|---:|---|---|---:|---|
| G15 | **0.21** (Spearman 0.19) | 0.04 to 0.39 | −0.14 to 0.38 | **0.34** | ≤ 0 to 0.55 |
| Win (pregame) | **0.19** (Spearman 0.12) | 0.01 to 0.36 | −0.17 to 0.36 | **0.32** | ≤ 0 to 0.53 |

- **Against no effect at all:** in 100 simulations with no champion effects (C0's world), split-half r had a median of 0.005 and a 95% range of −0.23 to 0.30. In Claude's check, shuffling G15 within each league group gave r ≥ 0.20 in 9 of 100 shuffles. The real r is therefore suggestive, not distinguishable from zero at 95%.
- **Reading (guide fixed in the plan):** ρ sits just above the 0.3 line, but its interval reaches zero. **Per-champion effects are weak at best at this sample: shrink them heavily toward the labels, or don't show them on their own.**

## 2. Implied size of champion effects on G15

Simulated split-half r (100 runs each) for planted champion effects of 0 / 250 / 500 / 1,000 gold per SD: median **0.005 / 0.09 / 0.31 / 0.60**.

The real r = 0.21 implies champion effects of about **380 gold per SD of a draft's champion mix** (interval 0 to about 630). Real champion effects, if present, are below C0's 500-gold decision size, where F2 detected only 38%.

## 3. Drift within 2025

Each league split at its median series date: early half 342 games (2025-01-15 to 2025-04-20), late half 408 games (2025-02-28 to 2025-06-04; the dates overlap across leagues because each league is split separately).

| Outcome | Random r | Early vs. late r | Difference (early–late minus random) |
|---|---:|---:|---|
| G15 | 0.21 | 0.23 [−0.12, 0.36] | 0.00 [−0.25, 0.27] |
| Win | 0.19 | 0.28 [−0.06, 0.37] | 0.04 [−0.26, 0.26] |

**No drift detected within 2025,** but the interval is wide (±0.26): A6 can't rule out moderate drift. The 2025 → 2026 change is not covered (blocks 1–5 are all 2025).

## 4. Composition scores (owner labels)

Coefficient per +1.0 difference in team-average label (blue minus red), given the rating; 95% series-bootstrap interval (2,000 resamples).

**G15 (gold):**

| Score | All 750 | Early half | Late half | Stable (plan rule) |
|---|---|---|---|---|
| **scaling** | **−917 [−1,350, −483]** | −1,123 [−1,812, −452] | −799 [−1,347, −251] | **yes** |
| engage | −32 [−406, 337] | −238 [−897, 386] | +113 [−350, 576] | no |
| hard CC | −47 [−462, 363] | +102 [−499, 736] | −133 [−645, 426] | no |
| engage × hard CC | −337 [−1,446, 705] | +258 [−1,874, 2,194] | −630 [−1,878, 526] | no |

**Win (log-odds):** no score's interval excludes 0. Scaling −0.11 [−0.59, 0.34], engage +0.15 [−0.26, 0.57], hard CC +0.24 [−0.19, 0.67], engage × hard CC +0.23 [−0.98, 1.50]. Hard CC meets the plan's "stable" rule (same sign in 80.5% of splits, overlapping halves), but its interval includes 0.

- **Scaling and the early game (H1 direction, 2025 training games only).** Compositions with more scaling are behind at 15 minutes, consistently in both halves of the season. The typical blue–red difference in average scaling has SD 0.35, so a draft **1 SD more scaling-heavy than its opponent is about 320 gold behind at 15**, with team strength held fixed. Yet scaling shows no clear effect on the win. That is the pattern the project is about: early exposure without a matching loss in win probability. It is a first look on training data, **not B4's test**. B4's verdict comes from blocks 6–9, which A6 never read.
- **Power for B4:** 320 gold per SD lies between C0's 250 (F1 detected 10%) and 500 (74%). If the effect holds at this size, linear interpolation between those two points puts B4's chance of detecting it with F1 at about 30%. Noted, not acted on: B4's plan follows D-018 (see the B4 plan for whether a focused coefficient test, as D-018 chose for H2, should also be reported for H1).

## Checks

- Claude's independent recomputation (data rebuilt from the tables, statsmodels OLS/logit with series-clustered errors): composition coefficients identical (scaling on G15 −916.8, cluster interval [−1,340, −494]). Champion split-half r with a separately written ridge: median 0.203 over 100 splits (notebook 0.207).
- 158 tests pass (12 new).

## Deviations and caveats (found after the run)

- **The sign-agreement share is not a separate test.** The plan said a share near 50% means no stable effect. That is true on average over datasets, but within one dataset the two halves' estimates average to the full-sample estimate. The share is therefore almost a function of the full-sample t-statistic: near 100% when |t| is large (scaling on G15, t ≈ 4.2), far below 50% when the estimate is near 0 (engage 13%, hard CC 16%). Read the intervals, not the share.
- **The bootstrap interval for r is a little pessimistic.** Bootstrap resamples hold about 63% distinct series, and r computed on them runs lower (median 0.16 against 0.20 on the real data, in Claude's check). The interval's lower end is therefore somewhat too low. The permutation check above doesn't have this problem, and gives the same reading (suggestive, not significant).

## What this changes

- **Engine:** per-champion contributions are shown only shrunk toward the label prediction (F4-style), never as stand-alone champion ratings. Composition explanations lead.
- **B4/B5:** no change to D-018. Expectations: H1 may be detectable but is not a sure thing; F2 stays descriptive.

## JetBrains tools used

The notebook was run by the owner in PyCharm's Jupyter (`.venv`, Python 3.13.5). Code by Claude (D-019).
