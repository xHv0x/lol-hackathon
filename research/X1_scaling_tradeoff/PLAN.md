# X1: Scaling and engage across game states — exposure, conditional win, net effect (exploratory) — plan

Written: 2026-12-30, by Claude (D-019). Commit this file before running anything. Design: `ADDENDUM_2026-12-30_THEORY_REVIEW.md` §1 and §6 (`DECISIONS.md` D-023). It uses the "X" slot of D-013 (open exploration).

**Status: exploratory.** No verdicts, and nothing here counts as a pre-registered claim. A6, B4 and B5 have already looked at scaling and engage, so every result is a hypothesis for later work, reported with intervals. Associations, not causal draft effects.

## Questions

1. **Exposure:** how do scaling and engage, jointly, shift the distribution of G15?
2. **Conditional win:** how do they change the win probability *at a given* G15, separately when the team is behind, level and ahead?
3. **Net effect:** once the conditional win is integrated over each draft's own G15 distribution, do exposure and the conditional win offset each other? Which game states (behind / level / ahead) carry the difference?
4. **Diagnostics (D-023 §6):** common support in the recovery range, and which estimates lean on extrapolation.

The underlying ideas differ: scaling may raise a composition's relative strength as the game goes on; engage may help it create chances from behind. B5 suggests engage acts at every gold lead.

## Data

- **Draft universe**, all 1,330 development games (615 series), one consistent sample for every model. **Vault never read.**
- G15 raw, blue minus red (D-016). Context: intercept + A5 M4 rating difference (D-014). Labels frozen (D-017), centered on development team-games.
- Game level, blue's perspective. Results are turned into a team's view by averaging the team-as-blue and team-as-red cases (side-averaged), at even rating, against an average opponent.

## Method

**A. Exposure model.** Linear regression: G15 ~ intercept + rating + scaling difference + engage difference. Residual spread shared and draft-independent (D-023 §3).

**B. Conditional win model.** Logistic regression, series-clustered errors:

win ~ intercept + rating + G15/1000 + scaling difference + engage difference + scaling tilt (behind) + scaling tilt (ahead) + engage tilt (behind) + engage tilt (ahead)

- The **behind tilt** is B5's: (team score, centered) × own deficit. The **ahead tilt** is (team score, centered) × own lead. Blue's term minus red's in both cases.
- So a composition can differ at the same gold lead in three ways: everywhere (the difference term), when behind, and when ahead.

**C. Net effect.** For a team with scaling +1 SD (engage average), and separately engage +1 SD (scaling average), against an average opponent at even rating:

- p(D) = ∫ q(g; D) · π(g; D) dg, where π is the exposure model's normal distribution of G15 and q the conditional win model. Numerical integration on a 50-gold grid from −10,000 to +10,000.
- **Decomposition of Δp against the average draft:**
  - exposure part: ∫ q₀ (π_D − π₀);
  - conditional-win part: ∫ (q_D − q₀) π₀;
  - interaction: the remainder.
- **By state:** the contributions of behind (team's G15 below −1,500), level (−1,500 to +1,500) and ahead (above +1,500) to p and to Δp.
- **Coherence check:** compare the integrated Δp with a direct pregame logistic model (win ~ rating + scaling difference + engage difference, no G15). They should agree within their intervals; a large gap would point to model misfit.
- **Sensitivity:** repeat with the empirical residual distribution of model A in place of the normal (A2a: G15 tails are moderately heavy, t df ≈ 15).
- **Intervals:** 1,000 whole-series bootstrap resamples, refitting A and B jointly in each (seed 42).

**D. Common support and extrapolation flags.**

- Team-games behind by 1,500–3,000 at 15, cross-tabulated by the behind team's engage tercile × scaling tercile × rating gap tercile (relative to the opponent). Team-game counts, with cells under 20 flagged.
- For each coach-facing number (win chance when behind by 1,500 / 2,000 / 2,500 / 3,000 at engage or scaling −1 / 0 / +1 SD): the number of team-games within ±500 gold of that deficit and within ±0.5 SD of that score. Numbers resting on fewer than 30 are flagged "extrapolated".

**E. Reporting.** Every effect with its 95% interval, whether or not it excludes 0. Read against C0's detection power where C0 covers it (location 500 gold per SD: 74% for labels; recovery 7.5 points: coefficient test 54% at 750 games).

## What it informs (no verdicts)

- **The engine's q(g; D) specification:** whether to carry scaling and engage as terms in the conditional win curve, and in which form (everywhere, behind or ahead), each tagged by its evidence (D-023 §4).
- **The theory's trade-off question:** is scaling's early exposure paid back later, and where?
- **The flags** go straight to the board: extrapolated numbers are shown as such.

## Expected outputs

- `derived/research/X1/summary.json` (aggregates only).
- Notebook `research/X1_scaling_tradeoff/X1_tradeoff.ipynb`, run by the owner in PyCharm: the joint coefficients; the net-effect decomposition chart by state; the coherence check; the support table and flags.
- Code: `src/research/tradeoff.py` + `src/research/test_tradeoff.py`.

## Deviations

Added after the run starts, with date and reason. Leave empty until then.
