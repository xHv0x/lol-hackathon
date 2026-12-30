# B5: Does the draft change recovery from a bad early game? (recovery go/no-go) — plan

Written: 2026-12-30, by Claude (D-019: Claude writes the code; the owner runs it in PyCharm). Commit this file before running anything. Design: `ADDENDUM_2026-12-28_BITTER_LESSON.md` §2 and §4, `DECISIONS.md` D-012, D-016, D-018.

## Question

When a team is behind at 15 minutes, does its draft change how often it still wins, beyond team strength and the size of the deficit? Specifically, H2: do compositions with more engage lose less when they are behind?

These are **conditional models** of the win given the gold lead at 15 (G15). They describe association, not the causal effect of a draft: teams choose drafts knowing their strengths (D-012).

## Hypotheses

| ID | Claim | Null |
|---|---|---|
| **B5-H2** (primary) | The engage tilt is positive: the more engage a team's composition has, the less a deficit at 15 costs it | Coefficient 0 or negative |
| **B5-H3** (secondary) | The engage × hard-CC tilt is positive | Coefficient 0 or negative |

**The tilt, in plain terms.** For each team, its deficit d = how far behind it is at 15 (0 if ahead), in thousands of gold. Its tilt term is (team-average engage, centered) × d. The game-level column is blue's term minus red's (`draft_models.DraftDesign.label_tilt_matrix`). A positive coefficient means more engage softens the cost of being behind, and does nothing when the team is ahead.

**Disclosure.** No earlier analysis estimated an engage tilt. A2a and A2b looked at the win given G15 without draft terms. A6 looked at engage's effect on the pregame win on blocks 1–5 (+0.15 log-odds, interval crossing 0), which is the engage intercept, not the tilt.

## Data

- **Draft universe**, development games, blocks 1–9: **1,330 games, 615 series. Vault never read.**
- Outcome: blue won. State: raw G15, blue minus red (D-016). Context: intercept + A5 M4 lineup-rating difference (D-014).
- Labels frozen (D-017, SHA-256 checked); label centers from all development drafts.
- **Support:** teams behind by 1,500–3,000 at 15 carry the recovery estimates (addendum §4); coach summaries use a 2,000-gold deficit.

## Method

**H2 model (D-018), fitted once on all 1,330 development games; no tuning parameter:**

logit P(blue wins) = a + b₁ · rating difference + b₂ · G15/1000 + c · engage difference + **θ · engage tilt**

- **Primary interval:** 95% Wald interval with standard errors clustered by series (statsmodels `Logit`, `cov_type="cluster"`).
- **Check:** 95% series-bootstrap percentile interval (2,000 resamples, seed 42).
- **H3:** the same model plus the engage × hard-CC difference and its tilt. The coefficient on the engage × hard-CC tilt.
- **Per season** (2025: 1,041 games; 2026: 289), descriptive.

**Verdict rule (same form as B4-H1):** supported if the clustered 95% interval for θ lies entirely above 0. Not supported if it lies entirely below 0 or the estimate is ≤ 0. Inconclusive otherwise. The bootstrap interval is reported next to it; if the two disagree on the verdict, the result is reported as **borderline**, with both.

**In coach terms (descriptive, from the H2 model):** the win probability of a team behind by 1,500 / 2,000 / 2,500 / 3,000 gold at 15, at even team strength, with engage at its average and at +1 and −1 SD of team-average engage. Ranges from the bootstrap. The difference at a 2,000-gold deficit is the headline number.

**Team strength and recovery (H7, descriptive):**

- H2 model with a rating × deficit term added: (rating difference) × |G15|/1000, signed so that a positive coefficient means a stronger team behind recovers more than its overall advantage implies.
- The engage tilt with and without this term, and without the rating at all. Is the engage tilt robust to team strength?

**Family comparison (descriptive only, D-018).** Rolling origin as in B4: each block predicted from earlier blocks, out-of-fold log loss on confirmation blocks 6–9 (580 games). Families: F0 (rating + G15), F1 without tilts (labels as intercepts), F1 with tilts, F2 (champion intercepts, ridge), F2 with the champion slope index, and F4. Penalties chosen on tuning blocks 3–5 by pooled log loss: the intercept penalty first (from {0.3, 1, 3, 10, 30, 100, 300, 1000}), then the slope penalty (from {3, 10, …, 10,000}). Gains with 2,000-resample paired series-bootstrap intervals, and calibration slopes. **No verdicts:** C0 showed these comparisons can't detect a recovery effect of plausible size.

**Recovery at matched pregame win probability (D-012, descriptive).** Engage at +1 SD vs. −1 SD, at the same pregame team strength, under the common reference distribution π_ref of G15 (blocks 1–9 development games): each draft's average win probability conditional on being behind, Σ over the behind range of π_ref(G15) · q(G15). The same draft difference evaluated over the same bad scenarios: recovery alone, exposure held fixed.

## Metrics

- θ (H2), the H3 coefficient, and their intervals (log-odds per 1,000 gold of deficit per +1.0 team-average label point).
- Win probabilities at fixed deficits (above).
- Out-of-fold log loss, Brier and calibration slope for the families (descriptive).
- **Expected power (C0):** a 7.5-point recovery effect gave a positive engage-tilt interval 54% of the time with 750 games, and 92% at 10 points. With 1,330 games, power is higher.

**Comparisons added to the running count:** 2 (B5-H2, B5-H3).

## What each outcome changes (D-021 evidence tags)

- **B5-H2 supported:** the board's recovery line for engage is tagged **confirmed**: "behind by 2,000 at 15, this composition still wins about X% (vs. Y% for an average one)", with its range.
- **Inconclusive:** tagged **suggestive**.
- **Not supported:** tagged **not detected**; the recovery line shows only the shared curve and team strength.
- **H3:** a secondary line, tagged the same way.
- **Together with B4:** the board can show, for a draft, its exposure (B4-H1, scaling) and its recovery (B5-H2, engage) separately: the risk-pricing frontier of D-012.

## Expected outputs

- `derived/research/B5/summary.json` (aggregates only).
- Notebook `research/B5_recovery/B5_recovery.ipynb`, run by the owner in PyCharm: H2/H3 table, win-probability-when-behind chart by engage level, team-strength robustness, family comparison, matched-p resilience.
- Code: `src/research/recovery.py` + `src/research/test_recovery.py`.

## Deviations

Added after the run starts, with date and reason. Leave empty until then.
