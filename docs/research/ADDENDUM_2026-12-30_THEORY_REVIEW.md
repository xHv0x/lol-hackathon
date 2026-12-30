# Addendum: theory review after B4 (2026-12-30)

Status: **agreed by the owner on 2026-12-30** (`DECISIONS.md` D-023). This is the owner's theory-AI review of the third progress update (`notes/`, local), with Claude's implementation notes. It adds work after B5; it doesn't change B5's pre-registered specification or decision rule. B5 runs and is recorded first. Everything below is labeled sensitivity or exploratory.

**Principle kept:** estimability, inferential evidence and out-of-sample predictive value are separate questions, and none overrides another. The architecture is unchanged: a risk-adjusted drafting engine that separates exposure from recovery, with the coaching decision layer separate from the statistical engine.

## 1. Scaling as an exposure–recovery trade-off (hypothesis, exploratory)

B4 shows scaling drafts reach worse early states. A6 shows no clear overall win penalty. Together they don't show that scaling improves *recovery*. After B5, on one consistent sample (all development games), with the same pregame context:

- **Exposure:** the scaling effect on the G15 distribution (B4's location model, shared spread).
- **Conditional win:** the scaling effect on the win at a given G15. The model allows a scaling intercept given G15 (relative strength later in the game), a scaling tilt when behind, and a scaling tilt when ahead, so compensation isn't forced to run through recovery.
- **Net:** integrate the conditional win over each draft's G15 distribution, and report the contributions of the behind (G15 < −1,500), even (−1,500 to +1,500) and ahead (> +1,500) states.
- **Joint specification:** scaling and engage enter together. The hypotheses differ: scaling may raise a composition's relative strength over time; engage may help it create chances from behind.
- These are predictive associations, not causal claims. Labeled exploratory: A6 and B4 have already looked at scaling.

## 2. Pricing the exposure effect (engine)

- The confirmed scaling effect stays in the engine, despite its small size and inconclusive predictive value.
- It enters **only through the G15 distribution**, then through the integration of conditional win probabilities (p = Σ π_s q_s). There is no separate win-probability penalty for scaling, which would double-count it.
- −173 gold per SD is an expected shift, not a statement that scaling drafts are likely to fall behind. The board says "expected shift".

## 3. Shared spread and a dispersion sensitivity check (engine build)

- Working specification: a **shared, draft-independent residual spread** of G15 (B4: no draft-driven spread detected).
- Downside measures still differ between drafts through the location of the G15 distribution and through draft-dependent conditional win probabilities.
- **Sensitivity check:** add draft-dependent spreads of a size C0 says we couldn't detect (±10–15% per SD of the composition score) and check whether the risk frontier or the ranking of candidate picks changes. If rankings flip, the board says so.
- Scenario-dependent resilience is not the variance of the binary result: at the same overall win probability, that variance is identical.

## 4. Three evidence dimensions (refines D-021)

Each estimate records three separate dimensions:

| Dimension | Question | Source |
|---|---|---|
| **Estimability** | Can this sample recover an effect of plausible size? | C0 |
| **Inferential evidence** | Is the pre-specified relationship statistically supported? | Pre-registered tests (B4-H1, B5-H2, …) |
| **Predictive value** | Does including it improve out-of-sample forecasts? | Rolling-origin comparisons |

- A confirmed coefficient with inconclusive predictive gain is a coherent result. On the board, the coach sees one compact tag, derived from the three dimensions, with the three shown on request.
- **Two kinds of uncertainty are shown differently:** uncertainty about the estimated effect (an interval on the estimate) and uncertainty about the game itself (the spread of outcomes). Estimation uncertainty is not presented as composition risk.
- **Shuffled-draft controls** (10 in B4) are supporting, not confirmatory, evidence: with 10 shuffles the best possible resolution is about 1 in 11.

## 5. Temporal heterogeneity (future research, Tier 2)

- No extra weight on 2026 just because its draft signal looks stronger.
- Future comparison, by rolling-origin validation with parameters chosen only from earlier observations:
  - equal weighting;
  - exponential time decay;
  - season-dependent effects;
  - patch-dependent effects, where estimable.
- Not scheduled before the deadline.

## 6. B5 diagnostics (after the pre-registered result, exploratory)

- **Symmetry on real data:** swap the teams in every game, and the H2 model's logit must flip sign apart from the side intercept.
- **Common support:** team-game counts for combinations of engage, scaling and pregame strength (terciles) within the −1,500 to −3,000 range at 15.
- **Extrapolation flags:** conditional estimates in cells with thin support are flagged.
- **The scaling tilt** next to the engage tilt (joint model, point 1).
- **Effect sizes and intervals** are reported even when not significant, and read against C0's detection power.

## 7. Execution

B5's primary specification and decision rule stay as committed (`1686fc7`). The pre-registered result is recorded first. Then points 1 and 6 run as one exploratory follow-up (about half a day); point 3 is part of the engine build; points 4 and 5 are documentation.
