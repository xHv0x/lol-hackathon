# X1: Scaling and engage across game states — result (exploratory)

Run: 2026-12-30, by the owner in PyCharm (`X1_tradeoff.ipynb`) · Code: `src/research/tradeoff.py`, `src/research/test_tradeoff.py` (Claude, D-019) · Plan: `PLAN.md` (committed `f89c568` before the run) · Bootstrap: 1,000 whole-series resamples, models A and B refitted jointly, seed 42 · Status: **done, exploratory (D-023): no verdicts.**

> **Scope:** Draft universe, all 1,330 development games / 615 series, one sample for every model. **0 vault games.** Associations, not causal draft effects. "Team view" = side-averaged, even team strength, against an average opponent. 1 SD of team-average scaling = 0.243 label points, of engage = 0.295. Scaling and engage correlate −0.11 at team level.

## 1. The two models

**A, exposure (G15 in gold; residual SD 2,018, shared by all drafts):** scaling difference **−744 per label point [−1,053, −436]**; engage difference +35 [−248, +318]; rating +1,738 per 400 Elo.

**B, conditional win (log-odds, series-clustered):**

| Term | Estimate [95%] |
|---|---|
| G15 (per 1,000) | +0.61 [+0.53, +0.70] |
| **Scaling difference (at every gold lead)** | **+0.79 [+0.18, +1.39]** |
| Engage difference (at every gold lead) | +0.37 [−0.15, +0.89] |
| Scaling tilt when behind / when ahead | −0.19 [−0.65, +0.27] / −0.14 [−0.56, +0.29] |
| Engage tilt when behind / when ahead | −0.01 [−0.41, +0.40] / +0.09 [−0.29, +0.48] |

No tilt in either direction for either label. The draft terms act as **level shifts** in the conditional win, not as changes in how much a deficit or a lead is worth.

**Direct pregame model (no G15), for the coherence check:** scaling +0.09 [−0.25, +0.44]; **engage +0.35 [+0.05, +0.65]**.

## 2. Net effect (team view, vs. an average draft)

| Draft | Mean gold shift at 15 | Δp (points) | Exposure part | Conditional part | Interaction | Direct model Δp |
|---|---|---|---|---|---|---|
| **Scaling +1 SD** | −181 [−256, −104] | **+0.6 [−1.5, +2.6]** | **−2.1 [−3.1, −1.2]** | **+2.7 [+0.8, +4.5]** | −0.0 | +0.6 [−1.5, +2.6] |
| **Engage +1 SD** | +10 [−68, +93] | **+2.5 [+0.4, +4.5]** | +0.1 [−0.8, +1.1] | **+2.4 [+0.5, +4.2]** | 0.0 | +2.5 [+0.5, +4.7] |

(−1 SD drafts mirror these.) The empirical gold-swing distribution gives the same numbers to within 0.1 point.

- **Scaling trades early gold for later strength, and the trade roughly cancels.** A 1-SD more scaling-heavy draft is about 180 gold behind at 15, which costs it 2.1 points of win chance. At the same gold lead, though, it wins 2.7 points more. Net: about 0, matching A6's "no clear win penalty". The theory review's hypothesis that scaling raises a composition's relative strength over time fits. **The payback does not run through recovery** (no behind-tilt): it is a level shift at every gold lead.
- **Engage is a plain edge, not a recovery mechanism.** No effect on the early gold. At the same gold lead it wins about 2.4 points more, and the total is about +2.5 points per SD. That fits B5: engage doesn't soften a deficit, it helps everywhere.
- **Coherence:** the two-step calculation (state distribution × conditional win) matches the direct pregame model almost exactly (+0.58 vs. +0.57; +2.49 vs. +2.55). The decomposition is internally consistent.

## 3. By game state (team's view at 15: behind < −1,500, ahead > +1,500)

| Draft | State | Share of games (draft / average) | Contribution to Δp (points) |
|---|---|---|---|
| Scaling +1 SD | behind | 25.4% / 22.6% | +0.71 [−0.03, +1.50] |
| | level | 54.7% / 54.8% | +1.75 [+0.37, +3.07] |
| | ahead | 20.0% / 22.6% | −1.88 [−2.89, −0.83] |
| Engage +1 SD | behind | 22.4% / 22.6% | +0.32 [−0.35, +1.13] |
| | level | 54.8% / 54.8% | +1.52 [+0.12, +2.89] |
| | ahead | 22.7% / 22.6% | +0.65 [−0.57, +1.88] |

**This is the "same p, different ways to win" pattern the project is built on.** The scaling draft wins as often as an average draft, but its games are distributed differently: it is behind at 15 in about 1 game in 4 instead of 1 in 4.4, ahead less often, and makes up the difference in level and behind games. Engage changes nothing about where games stand at 15; it just wins more of them, mostly from level positions.

## 4. Win chance when behind, with support

Side-averaged, even strength (model B). Support = team-games within ±500 gold of that deficit and ±0.5 SD of that label level; under 30 is flagged.

| Behind by | Average | Scaling −1 / +1 SD | Engage −1 / +1 SD |
|---:|---|---|---|
| 1,500 | 28.5% [25.7, 30.9] | 26.1% (n = 74) / 31.1% (n = 158) | 26.4% (n = 64) / 30.8% (n = 74) |
| 2,000 | 22.7% [19.5, 25.5] | 21.0% (50) / 24.5% (120) | 20.9% (49) / 24.6% (54) |
| 2,500 | 17.8% [14.5, 20.7] | 16.7% (34) / 19.0% (109) | 16.3% (35) / 19.4% (45) |
| 3,000 | 13.8% [10.7, 16.7] | **13.1% (27, extrapolated)** / 14.4% (77) | **12.6% (28, extrapolated)** / 15.0% (34) |

Every label-level difference here has an interval crossing 0 (see the notebook). Low-scaling and low-engage teams are rarely 3,000 behind, so those two numbers are flagged.

## 5. Common support in the recovery range

402 team-games behind by 1,500–3,000 at 15, split by tercile of engage × scaling × rating gap: **21 of 27 cells hold fewer than 20 team-games** (smallest 3, largest 34). Three-way conditional statements ("a weaker, low-engage, high-scaling team that falls behind…") rest on very few games. The engine should make only one-dimensional statements in that range, or flag them.

## Checks

- Claude's independent recomputation (tables rebuilt separately, statsmodels Logit/OLS, net effect by Monte Carlo with 400,000 draws instead of a grid): scaling coefficient in B +0.788, in A −744.4, identical; net effects +0.57 (scaling) and +2.49 (engage) points against +0.58 and +2.49.
- 182 tests pass (9 new). The notebook ran cleanly; outputs cleared before commit.

## What this informs (exploratory; the engine's specification, D-023)

- **π(g; D):** normal, shared spread (2,018), mean shifted by scaling (B4-H1 confirmed; −744 per label point on all development games). Engage leaves the mean alone.
- **q(g; D):** the shared G15 curve plus level shifts for scaling and engage. **No tilts:** none were found in any form (B5, X1).
- **Evidence dimensions:**
  - scaling exposure: confirmed (B4-H1);
  - scaling conditional level shift and engage level shift: exploratory, so **suggestive**;
  - net effects: coherent with direct pregame models.
- **The board's message for a scaling pick:** "Expected to be about 180 gold behind at 15, and to win the same share of games: this draft wins later." That is exposure without a price, and the risk-pricing frontier should show it as such.
- **Support:** one-dimensional statements only in the recovery range; flagged numbers are shown as extrapolated.

## JetBrains tools used

The notebook was run by the owner in PyCharm's Jupyter (`.venv`, Python 3.13.5). Code by Claude (D-019).
