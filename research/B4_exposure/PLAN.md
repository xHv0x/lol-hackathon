# B4: Does the draft predict the early game? (exposure go/no-go) — plan

Written: 2026-12-30, by Claude (D-019: Claude writes the code; the owner runs it in PyCharm). Commit this file before running anything. Design: `ADDENDUM_2026-12-28_BITTER_LESSON.md` §2, `DECISIONS.md` D-015, D-016, D-018, and the new D-022 proposed below.

## Question

Given team strength, does the draft predict the gold lead at 15 minutes (G15) out of sample? Specifically: do compositions with more scaling fall behind early (H1)? And do the owner's labels (F1) or labels-plus-data (F4) predict G15 better than team strength alone (F0)?

## Hypotheses

| ID | Claim | Null |
|---|---|---|
| **B4-1** | F1 (four label scores) predicts G15 better than F0 (context only) | No difference in CRPS |
| **B4-2** | F4 (labels as prior mean for champion effects, ridge residual) predicts G15 better than F0 | No difference |
| **B4-3** | F1 predicts G15 better than F2 (champion effects learned from scratch) | F2 at least as good. Verdict only in F1's direction (D-018): if F2 wins, that is descriptive |
| **B4-H1** | The scaling coefficient is negative: a composition with more scaling than its opponent is behind at 15, given team strength (H1) | Coefficient 0 or positive |

**Disclosure:** A6 already showed a negative scaling coefficient on blocks 1–5, 2025 training games (−917 gold per label point, [−1,350, −483]). That is why B4-H1 is scored **only on blocks 6–9**, which no analysis has used for the draft–G15 relationship. H1 itself was set by the owner on 2026-12-28, before any data was seen.

## Data

- **Draft universe**, development games (blocks 1–9; 1,330 games). **Vault never read.**
- **Outcome:** raw G15, blue minus red (D-016). Secondary, descriptive only: G10 and G20.
- **Context:** intercept + A5 M4 lineup-rating difference (D-014), re-estimated in every fit.
- **Draft:** picks only (`draft_models.build_draft_design`). Labels frozen (D-017, SHA-256 checked); label centers and the champion vocabulary come from all development drafts (no outcomes), as in C0.
- Flagged-clock games included (D-009). Game level, blue's perspective.
- **Folds (`PROTOCOL.md` §4):** each scored block b is predicted by a model fitted on all blocks < b. Tuning: blocks 3–5 (447 games, all 2025). Confirmation: blocks 6–9 (580 games, 258 series; 2025: 291 games, 2026: 289).

## Method

**Families** (`src/research/draft_models.py`, reused unchanged):

| Family | G15 location model | Penalty |
|---|---|---|
| F0 | intercept + rating | none |
| F1 | F0 + 4 label differences (team-average scaling, engage, hard CC, centered engage × hard CC) | none |
| F2 | F0 + one ridge column per champion (+1 blue, −1 red) | tuned |
| F4 | F1's terms unpenalized + champion columns ridge-penalized (champion effects shrink toward the label prediction) | tuned |

F3 is dropped (D-018). Every family predicts a Gaussian: mean from the model, SD from the training residuals.

**Tuning.** For F2 and F4, the penalty is chosen from {0.3, 1, 3, 10, 30, 100, 300, 1000} by the lowest pooled CRPS over tuning blocks 3–5 (rolling fits), then frozen for confirmation. F0 and F1 have nothing to tune.

**H1 coefficient (B4-H1).** A focused linear model on the **580 confirmation games only**: G15 ~ intercept + rating + scaling difference. The scaling coefficient, with a 95% interval from a 2,000-resample series bootstrap (seed 42). Also reported with the other three label scores added (descriptive), and per season.

**Spread (descriptive only, D-018).** F1-S (log SD depending on blue + red label sums) against F0-S (constant SD), both with F0's mean, scored by CRPS on confirmation.

**Shuffled-champion control (`PROTOCOL.md` §8).** F2 and F4 refitted with champions permuted across games within each training set (10 permutations, seed 20261233). Real gains must exceed the control's.

**Uncertainty.** Metric differences: paired series bootstrap, 2,000 resamples, seed 42. Stability: metrics per confirmation block and per season. The addendum's 200 bootstrap refits for prediction intervals are cut (addendum §5, item 2); the fold-to-fold spread is shown instead.

## Metrics and decision rules

- **Primary:** CRPS (gold) on confirmation blocks 6–9. Gain = CRPS(baseline) − CRPS(candidate), positive = candidate better.
- **Secondary:** 80% interval coverage, MAE, out-of-fold R² of the mean, mean-calibration slope (regression of observed G15 on predicted mean; ideal 1). All per season and per league group.
- **Benchmarks:** F0, plus a constant predictor (training mean and SD). The win benchmarks of `PROTOCOL.md` §6 (50%, blue-side rate, v0) don't apply to G15. v0 doesn't predict G15.

| Claim | Supported | Not supported | Inconclusive |
|---|---|---|---|
| B4-1, B4-2, B4-3 | 95% interval of the CRPS gain excludes 0 in the hypothesized direction **and** the candidate's mean-calibration slope is within 0.8–1.2 | interval excludes 0 the other way, or point estimate on the wrong side | anything else |
| B4-H1 | 95% interval of the scaling coefficient is entirely below 0 | interval entirely above 0, or point estimate ≥ 0 | point estimate < 0 but interval reaches 0 |

**Expected power** (C0, D-018): F1 detected a 500-gold-per-SD effect 74% of the time, and an effect of A6's size (about 320 gold per SD) perhaps 30%. B4-1 may well come out inconclusive even if H1 is true. B4-H1 is the sharper test: on blocks 1–5, the same model gave t ≈ 4.

**Comparisons added to the running count:** 4 (B4-1, B4-2, B4-3, B4-H1).

## What each outcome changes (D-021 evidence tags on the board)

- **B4-H1 supported:** the board's exposure line for scaling is tagged **confirmed**. "This composition is expected to be about X gold behind at 15" is shown with its range.
- **B4-H1 inconclusive:** tagged **suggestive**.
- **B4-H1 not supported:** tagged **not detected**; the scaling exposure line is dropped from the headline.
- **B4-1 or B4-2 supported:** the board uses F1 or F4 for the predicted G15 distribution. Otherwise it uses F1 (as the label-based view), tagged suggestive or not detected. Per-champion contributions stay shrunk (A6).
- **B4-3:** if F1 beats F2, that confirms labels over champion-by-champion learning at this sample size. If F2 does as well or better, it's reported descriptively.
- **Exposure on the board:** P(behind by 2,000 or more at 15) from the chosen family's predicted distribution, with its range.

## Expected outputs

- `derived/research/B4/summary.json` (aggregates only).
- Notebook `research/B4_exposure/B4_exposure.ipynb`, run by the owner in PyCharm: claims table, CRPS gains with intervals by block and season, H1 coefficient chart, calibration, spread result, shuffled control.
- Code: `src/research/exposure.py` + `src/research/test_exposure.py`.

## Decision to record before the run

**D-022 (proposed):** B4 adds B4-H1, a pre-registered focused coefficient test of H1 on confirmation blocks 6–9, alongside D-018's out-of-fold comparisons. Reason: C0 showed a focused coefficient has much more power than a whole-family CRPS comparison, and D-018 chose that route for H2. Unlike H2, H1 is fitted on confirmation games only, because A6 has already seen the training games.

## Deviations

Added after the run starts, with date and reason. Leave empty until then.
