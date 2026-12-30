# B5: Does the draft change recovery from a bad early game? — result

Run: 2026-12-30, by the owner in PyCharm (`B5_recovery.ipynb`) · Code: `src/research/recovery.py`, `src/research/test_recovery.py` (Claude, D-019) · Plan: `PLAN.md` (committed `1686fc7` before the run) · Seeds: bootstrap 42 (2,000 whole-series resamples) · Status: **done. B5-H2 not supported; B5-H3 not supported.**

> **Conditional models:** the win *given* the gold lead at 15. Associations, not causal draft effects.
>
> **Scope:** Draft universe, development games, 1,330 games / 615 series (2025: 1,041; 2026: 289). **0 vault games.** Game level, blue's perspective. Support at 15: a team is behind by ≥ 1,500 in 592 games, ≥ 2,000 in 428, ≥ 2,500 in 294, ≥ 3,000 in 190; by 1,500–3,000 in 402.

## 1. Pre-registered claims

Fitted once on all 1,330 development games (D-018). Units: log-odds per 1,000 gold of deficit per +1.0 point of team-average label.

| Claim | Term | Estimate | Clustered 95% interval | Bootstrap 95% interval | Verdict |
|---|---|---:|---|---|---|
| **B5-H2** | engage tilt | **−0.05** | [−0.40, +0.31] | [−0.38, +0.30] | **not supported** (point estimate below 0; both intervals agree) |
| **B5-H3** | engage × hard-CC tilt | −1.27 | [−2.82, +0.28] | [−2.83, +0.17] | **not supported** (wrong sign) |

**What the null rules out (read against C0).** At a 2,000-gold deficit, the upper end of H2's interval corresponds to engage 1 SD above average (SD of team-average engage 0.295) adding at most **about 3.6 points** of win probability through the tilt. C0's decision size, 7.5 points, lies **outside** the interval. This is an informative null, not just a lack of power: a recovery effect of engage as large as C0 planted is ruled out. A small one, up to about 3–4 points, is not.

**By season (descriptive):** 2025 −0.02 [−0.43, +0.40] (1,041 games); 2026 −0.10 [−0.79, +0.58] (289 games).

## 2. The rest of the H2 model, and one unplanned finding

| Term | Estimate [clustered 95% interval] |
|---|---|
| Rating (per 400 Elo) | +2.61 [+2.05, +3.18] |
| G15 (per 1,000 gold) | +0.60 [+0.52, +0.68] |
| **Engage difference (given G15)** | **+0.42 [+0.03, +0.80]** |
| Engage tilt | −0.05 [−0.40, +0.31] |

**Engage helps at every gold lead, not specifically when behind.** Given team strength and the gold at 15, the side with more engage wins more often, whether it is ahead or behind. This term was in the model as a control, not as a pre-registered claim, so it is **exploratory**. It was one of several coefficients looked at, and its interval only just clears 0. A6 saw a positive but non-significant engage effect on the pregame win on blocks 1–5 (+0.15 [−0.26, +0.57]). The D-023 follow-up examines it with scaling, jointly.

## 3. In coach terms (H2 model, even strength, side-averaged)

Win probability when behind at 15, by engage (ranges from 2,000 bootstrap refits):

| Behind by | Engage −1 SD | Average | Engage +1 SD | +1 SD vs. average |
|---:|---|---|---|---|
| 1,500 | 26.9% [23.2, 30.6] | 29.0% [26.3, 31.4] | 31.1% [27.2, 34.9] | +2.1 [−0.7, +5.2] |
| **2,000** | 21.6% [17.5, 25.6] | **23.2% [20.2, 26.0]** | 25.0% [20.5, 29.5] | **+1.7 [−1.5, +5.2]** |
| 2,500 | 17.0% [12.9, 21.3] | 18.3% [15.3, 21.3] | 19.7% [15.1, 24.7] | +1.4 [−1.9, +5.1] |
| 3,000 | 13.3% [9.4, 17.7] | 14.3% [11.3, 17.3] | 15.3% [10.9, 20.5] | +1.0 [−2.1, +4.8] |

The differences come almost entirely from the engage intercept (§2), not the tilt: they shrink as the deficit grows, which is the opposite of what a recovery tilt would do.

**Recovery with exposure held fixed (π_ref, D-012):** over all 1,329 deficits the behind team actually faced, engage +1 SD averages a 31.9% win chance against 27.8% for −1 SD: **+4.1 points [−0.8, +8.7]** (400 bootstrap draws). Not significant, and it reflects the same intercept.

## 4. Team strength and recovery (H7, descriptive)

- **Rating × deficit:** −0.33 [−0.84, +0.18]. No evidence that stronger teams recover *more* than their overall edge implies; if anything, the point estimate goes the other way. Team strength helps everywhere, as A2a found, not specifically from behind.
- **The engage tilt is the same under every control:** −0.05 (main), −0.06 (with rating × deficit), −0.05 (no rating at all). The null isn't an artifact of the team-strength control.

## 5. Model families out of sample (descriptive only; confirmation blocks 6–9, 580 games)

| Family | Log loss | Brier | Calibration slope | Log-loss gain vs. F0 [95%] |
|---|---:|---:|---:|---|
| F0 (rating + G15) | 0.5268 | 0.1758 | 0.95 | — |
| F1 without tilts | 0.5219 | 0.1735 | 0.93 | +0.0049 [−0.0034, +0.0133] |
| F1 with tilts | 0.5233 | 0.1745 | 0.91 | +0.0035 [−0.0061, +0.0127] |
| F2 without slope | 0.5260 | 0.1752 | 0.91 | +0.0008 [−0.0089, +0.0107] |
| F2 with slope index | 0.5316 | 0.1748 | 0.83 | −0.0048 [−0.0214, +0.0109] |
| F4 | 0.5318 | 0.1745 | 0.80 | −0.0050 [−0.0244, +0.0139] |

Penalties from tuning blocks: F2 and F4 intercept 30, slope 30. The labels as intercepts do best; adding tilts doesn't help (−0.0014 [−0.0065, +0.0036]), and learned slope indexes overfit. No family clears 0, as C0 predicted.

## Checks

- Claude's independent recomputation (data rebuilt from the tables, own tilt construction, statsmodels Logit with series-clustered errors): every H2 coefficient and interval identical to four decimals.
- **Symmetry on real data (D-023 diagnostic, done here):** swapping the teams in every game negates the model's linear predictor apart from the intercept exactly (maximum difference 0.0).
- 173 tests pass (8 new). The notebook ran cleanly; outputs cleared before commit.

## What this changes (D-021 / D-023 evidence dimensions)

| Item | Estimability (C0) | Inferential | Predictive | Board |
|---|---|---|---|---|
| Engage recovery tilt (H2) | estimable at 7.5 points | not supported; 7.5 points ruled out | none (tilts don't add) | **not detected**; the recovery line uses the shared curve |
| Engage × hard-CC tilt (H3) | not checked separately | not supported | none | not detected |
| Engage at any gold lead (intercept) | n/a | exploratory: +0.42 [+0.03, +0.80] | F1 intercepts best of the families, not significant | **suggestive**, pending the D-023 follow-up |

- **Recovery, as a draft-specific slope, is not where the draft shows up.** The cost of a deficit is the same for every composition, as far as this data can tell (within about ±4 points at 2,000 behind). The board's recovery view is therefore the shared curve plus team strength, with any engage effect shown as a level shift, tagged suggestive.
- **Together with B4:** the draft's measurable footprint is a small exposure tilt (scaling, confirmed) and possibly a small level shift in the conditional win (engage, exploratory). Not a draft-dependent recovery slope.
- **Comparisons count:** +2 (B5-H2, B5-H3), 14 in total.

## JetBrains tools used

The notebook was run by the owner in PyCharm's Jupyter (`.venv`, Python 3.13.5). Code by Claude (D-019).
