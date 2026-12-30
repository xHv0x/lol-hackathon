# A6: Stability of champion and composition effects — plan

Written: 2026-12-30, by Claude (D-019: Claude writes the code; the owner runs it in PyCharm). Commit this file before running anything.

## Question

If we estimate how much each champion moves the gold lead at 15 minutes (G15) and the win, from one half of the games, do we get the same answer from the other half? Is the agreement worse when the halves are early vs. late in the season (meta drift)? Are the owner's composition scores more stable than single champions?

## Hypothesis

- **H-A6a (G15):** champion effects on G15 estimated on two disjoint halves of the games correlate positively. Null: correlation 0, i.e. the estimated champion effects are noise.
- **H-A6b (win):** the same for champion effects on the win (pregame, not conditional on G15).
- **H-A6c (drift):** agreement between an early and a late half is lower than between two random halves.
- **H-A6d (composition):** the four composition-score coefficients (D-017 labels) keep their sign across halves more often than chance.

All four are **descriptive**: A6 carries no verdict (`PROTOCOL.md` §7 verdicts come from confirmation folds). It informs the engine's design and how B4/B5 results are read.

## Data

- **Draft universe** (`draft_eligible`), **blocks 1–5 only**: 750 games, 357 series, all 2025 (2025-01-15 to 2025-06-04); LCK 313, LEC 208, LTA 229 games. **No vault, and no real outcomes from blocks 6–9.** Reason: A6's composition coefficients on G15 are exactly B4's H1 question, and B4 scores on blocks 6–9. Blocks 1–5 are training and tuning data, already used for exploration in A2a.
- **Outcomes:** G15 = blue minus red gold at minute 15 (`state_grid`, D-016); win = blue won (`games.winner_team_id`).
- **Context:** the A5 M4 lineup-rating difference (D-014), always controlled.
- Flagged-clock games included (D-009). Game level, blue's perspective (`PROTOCOL.md` §1a).
- Labels: `derived/research/labels/champion_labels.csv`, frozen (D-017), SHA-256 checked.

## Method

**Champion effects.** Ridge regressions on the D-015 F2 design (one column per champion: +1 if blue picked it, −1 if red), with an unpenalized intercept and rating difference:

- G15: linear ridge (the `draft_models.py` F2 location model).
- Win: logistic ridge with the same columns and no G15 term (pregame).
- **Penalty:** chosen once per outcome on all 750 games by 5-fold cross-validation with whole series per fold, from {1, 3, 10, 30, 100, 300, 1000} (lowest mean held-out squared error for G15, log loss for the win), then held fixed for every split. Choosing it once keeps the splits comparable. The penalty barely changes a correlation between halves.

**Split-half reliability.**

1. **Random halves:** assign whole series to two halves at random, stratified by league group (half of each group's series in each half). Fit both halves. Over champions with **at least 10 picks in each half**, compute the Pearson correlation r (primary) and Spearman correlation of the two halves' effects. Repeat for **200 random splits** (seed 20261230). Point estimate: median r across the splits.
2. **Interval:** 200 series-bootstrap resamples of the 750 games (seed 20261231). In each, draw one random split by original series, so a resampled series never lands in both halves, and compute r. 95% percentile interval.
3. **Full-sample reliability** by Spearman-Brown: ρ = 2r / (1 + r) (reported only where r > 0). This estimates how reliable effects fitted on all 750 games are.

**Chronological halves (drift).** Within each league group, order series by start date and split at the median series. Halves: early 2025 and late 2025. Compute r the same way. Interval and the difference r_chrono − r_random come from the same 200 bootstrap resamples (in each, both splits are drawn).

**What size of champion effect would produce the observed r.** Simulated outcomes on the same 750 real drafts, using C0's frozen base parameters and its T2 generator (`power_sim.simulate_replication`). Champion effects on G15 have SD (as a 1-SD draft shift) of 0, 250, 500 and 1,000 gold, 100 replications each, one random split each, same procedure. The real r is read against this curve. Its interval endpoints give an interval for the **implied effect size** in gold, by linear interpolation; the result is reported as "below 250" or "above 1,000" when outside the range. Win r is reported against the zero-effect simulation only.

**Composition scores.** The four D-015 F1 scores (team-average scaling, engage, hard CC, centered engage × hard CC; blue minus red), with the rating, unpenalized:

- On G15 (linear) and the win (logistic), on all 750 games: coefficient with a 95% series-bootstrap interval (2,000 resamples, seed 42).
- On the two chronological halves: each coefficient per half with its interval.
- Over the 200 random splits: the share of splits where a coefficient has the same sign in both halves. Under no effect this share is about 50%.

**Checks built into the code:** no vault row and no block above 5 can enter (assertions); champion columns come from picks only, never from `realized_role` or other in-game columns; unit tests on made-up data (a planted champion effect gives high r, pure noise gives r near 0, series never split across halves, stratification holds, Spearman-Brown formula).

## Metrics and decision rule

Descriptive, no verdict. Reading guide, fixed now:

| Full-sample reliability ρ (G15) | Reading for the engine |
|---|---|
| below 0.3 | Per-champion effects are mostly noise at this sample. The engine uses them only shrunk toward the label prediction (F4-style), or not at all |
| 0.3 to 0.6 | Usable with heavy shrinkage, with ranges shown |
| above 0.6 | Usable |

- **Drift:** if r_chrono − r_random has an interval entirely below 0, there is meta drift within 2025. The engine then needs to weight recent games more.
- **Composition:** a score is "stable" if its sign agrees in at least 80% of random splits and its two chronological-half intervals overlap.

## What each outcome would change

- **Champion effects reliable (ρ ≥ 0.3):** the engine can show per-champion contributions with ranges, shrunk toward the labels.
- **Not reliable (ρ < 0.3):** per-champion contributions are hidden or folded into the label scores. Coaches see composition-level explanations, consistent with C0.
- **Drift found:** the engine weights recent games, and B4/B5's per-season results are read with that in mind.
- **Composition scores stable:** supports building the explanations on them.

## Expected outputs

`derived/research/A6/summary.json` (aggregates only). The notebook `research/A6_champion_stability/A6_stability.ipynb`, which the owner runs in PyCharm, shows:

- the distribution of r over random splits, for G15 and the win, against the simulated curve;
- random vs. chronological r with intervals;
- the composition coefficients by half, with intervals;
- the implied effect size.

Code: `src/research/stability.py` + `src/research/test_stability.py`.

## Deviations

- 2026-12-30 (after the run): the sign-agreement share turned out to be almost a function of the full-sample t-statistic, not an independent stability test, and the bootstrap interval for r runs somewhat low (resamples hold fewer distinct series). Both are reported in `RESULT.md` with a permutation check; no analysis was changed.
