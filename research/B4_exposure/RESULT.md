# B4: Does the draft predict the early game? — result

Run: 2026-12-30, by the owner in PyCharm (`B4_exposure.ipynb`) · Code: `src/research/exposure.py`, `src/research/test_exposure.py` (Claude, D-019) · Plan: `PLAN.md` (committed `edae329` before the run, with D-022) · Seeds: bootstrap 42 (2,000 whole-series resamples), shuffle 20261233 · Status: **done. B4-H1 supported; B4-1 and B4-2 inconclusive; B4-3 not supported (descriptive).**

> **Scope:** Draft universe, development games, 1,330 games / 615 series; **0 vault games**. Rolling origin: each block predicted from earlier blocks only. Penalties tuned on blocks 3–5 (447 games): F2 300, F4 300. Verdicts on **confirmation blocks 6–9: 580 games, 258 series** (2025: 291; 2026: 289; LCK 112, LCS 166, LEC 206, LTA 96). Game level, blue minus red, G15 in gold.

## 1. Pre-registered claims

| Claim | Comparison | Estimate [95% interval] | Candidate calibration slope | Verdict |
|---|---|---|---:|---|
| **B4-1** | F1 (labels) vs. F0 (team strength), CRPS gain | +2.7 gold [−9.8, +15.0] | 0.78 | **inconclusive** |
| **B4-2** | F4 (labels + data) vs. F0, CRPS gain | +5.0 gold [−10.0, +19.6] | 0.80 | **inconclusive** |
| **B4-3** | F1 vs. F2 (champions from scratch), CRPS gain | −2.3 gold [−15.3, +10.5] | 0.78 | **not supported** (F2 at least as good; descriptive only, D-018) |
| **B4-H1** | Scaling coefficient, confirmation only | **−509 gold per label point [−961, −55]** | — | **supported** |

**B4-H1 in plain terms:** on games no earlier analysis had used for this question, a draft 1 SD more scaling-heavy than its opponent (SD of the difference 0.34 label points) is **173 gold behind at 15 [−326, −19]**, team strength held fixed. By season: 2025 −293 [−855, +272] (291 games), 2026 −673 [−1,381, −2] (289 games). With the other three label scores in the model, scaling is −408 [−858, +63]; that version is descriptive, and it shares some signal with engage (+344 [−190, +879]). A6's estimate on the 2025 training games was larger (−917, about 320 gold per SD). Both intervals overlap.

## 2. Model quality on confirmation (580 games)

| Model | CRPS (gold) | MAE | 80% coverage | R² (out of sample) | Calibration slope |
|---|---:|---:|---:|---:|---:|
| Constant (training mean/SD) | 1,173.3 | 1,640.9 | 0.805 | −0.001 | — |
| F0 team strength | 1,149.6 | 1,612.1 | 0.810 | 0.046 | 0.81 |
| F1 labels | 1,146.9 | 1,603.6 | 0.812 | 0.048 | 0.78 |
| F2 champions | 1,144.6 | 1,603.9 | 0.805 | 0.058 | 0.86 |
| F4 labels + champions | 1,144.6 | 1,599.2 | 0.802 | 0.056 | 0.80 |

- **The draft adds about 1 point of R² at most.** Team strength explains about 5% of the variance in G15; with the draft it's about 6%. The rest is the game itself.
- Team strength is a little overconfident about G15 on confirmation (slope 0.81), echoing A5's 2026 issue.
- F0 vs. the constant: +23.7 [−3.5, +51.2].

## 3. Consistency (CRPS gain over F0, confirmation slices)

| Slice (games) | F1 vs. F0 | F4 vs. F0 | F2 vs. F0 |
|---|---|---|---|
| Season 2025 (291) | −2.5 [−19.2, +14.1] | −9.6 [−30.6, +10.1] | −3.9 [−14.7, +7.0] |
| Season 2026 (289) | +8.0 [−8.9, +25.7] | +19.7 [−2.2, +41.5] | +14.0 [+1.6, +26.0] |
| LCK (112) | +3.4 | −2.0 | −1.5 |
| LCS (166) | +20.0 [−4.8, +44.1] | +35.2 [+7.8, +61.6] | +19.4 [+6.5, +32.5] |
| LEC (206) | −4.1 | −1.8 | +4.6 |
| LTA (96) | −13.2 | −24.5 | −11.2 |
| Block 6 / 7 / 8 / 9 | −12.3 / +6.2 / +3.6 / +14.3 | −25.2 / +6.6 / +8.0 / +32.6 | −9.9 / +3.3 / +6.9 / +21.1 |

The draft models help in 2026 (especially LCS and block 9) and not in 2025. With 11 slices, a couple of significant ones are expected by chance. This is a descriptive pattern, not a claim. It fits two readings: more training data by the later blocks, or a 2026 game in which the draft matters more early. B4 can't tell them apart.

## 4. Controls and descriptive results

- **Shuffled-champion control:** with drafts scrambled across training games, F2 and F4 lose to F0 in all 10 shuffles (mean −5.2 and −6.2 gold; best −1.2 and −2.1). The real gains (+5.0 each) beat every shuffle. That is supporting evidence of some draft signal, not confirmation: with 10 shuffles the best possible resolution is about 1 in 11 (D-023).
- **Spread (F1-S vs. F0-S):** −0.01 [−1.0, +1.0]. The labels say nothing about how wild the gold lead gets.
- **F2 vs. F0:** +5.0 [−3.3, +13.4]. **F4 vs. F1:** +2.3 [−6.2, +10.7].
- **Other minutes (same frozen penalties):** at minute 10, F4 vs. F0 +7.1 [−0.4, +14.3] and F1 +4.9 [−1.6, +11.0]; R² rises from 0.039 (F0) to 0.062 (F4). At minute 20 there is no gain (F1 −0.3, F4 +7.7, intervals wide). The draft's footprint is clearest early and fades by 20.

## Checks

- Claude's independent recomputation (tables rebuilt separately, statsmodels OLS): H1 coefficient −508.9, series-clustered interval [−957, −61] (bootstrap [−961, −55]). Rolling F0 and F1 confirmation CRPS 1,149.60 and 1,146.87, identical. On 2026 alone the clustered interval for H1 reaches +34, while the bootstrap ends at −2: the season-level result is borderline either way.
- 165 tests pass (7 new). The notebook ran cleanly; outputs cleared before commit.

## What this changes (D-021 evidence tags)

- **The scaling exposure line is confirmed.** The board can say "this composition is expected to be about X gold behind at 15", with its range, from the H1 model (about 173 gold per SD of scaling difference on confirmation; the estimate to use is the one fitted on all development games, still blocks 1–9 only).
- **The board's predicted G15 distribution is suggestive.** It uses the label-based model (F1, as the plan says when B4-1 and B4-2 aren't supported), shown with wide ranges. The honest headline is that the draft moves the expected gold at 15 a little, and the game itself dominates.
- **Exposure is a composition story,** not a per-champion one (A6, and B4-3 can't favor the labels). Per-champion contributions stay shrunk.
- **Spread:** not detected. The board doesn't claim that a draft makes a game more volatile.
- **Comparisons count:** +4 (B4-1, B4-2, B4-3, B4-H1), 12 in total.

## JetBrains tools used

The notebook was run by the owner in PyCharm's Jupyter (`.venv`, Python 3.13.5). Code by Claude (D-019).
