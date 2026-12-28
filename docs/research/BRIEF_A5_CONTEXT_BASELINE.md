# Brief for Junie: A5, context baseline (team strength)

Written by Claude on 2026-12-28. Branch **`v0.1`**. First experiment of the revised sequence (`docs/research/PROPOSAL_2026-12-28.md` §4, `DECISIONS.md` D-013). This is the first experiment that models **who won**, so the evaluation rules matter more than before.

## How to use this brief (owner)

> Read docs/research/BRIEF_A5_CONTEXT_BASELINE.md and run A5. Stop when the result is written, and don't commit.

## Rules (Junie)

- Read `CLAUDE.md`, `.junie/AGENTS.md`, `docs/research/PROTOCOL.md` (all of it), `docs/research/PROPOSAL_2026-12-28.md` §4 (A5), `research/README.md` and `src/research/` (`splits.py`, `asof.py`, `metrics.py`, `benchmarks.py`).
- **The vault is never read for outcomes.** Score tuning blocks (3–5) and confirmation blocks (6–9) only. Choose every tuning constant on the tuning blocks, then score the confirmation blocks **once**, with the constants frozen.
- **As-of rule (PROTOCOL §2):** a game's pregame features use only series that started before that game's series. Ratings therefore update **once per series, after the series**, with all its games. Game 2 of a series never sees game 1's result. Ratings do keep updating through the scored blocks, using earlier series only, which the as-of rule allows.
- Logic goes in tested `src/research/` modules: a new `src/research/ratings.py` with `test_ratings.py` on made-up data. **Add the ratings to the future-shuffle leakage test** (PROTOCOL §2).
- Don't change `src/pricing_v0.py`, `src/app.py` or the tables in `derived/`. Don't install anything without the owner's yes. Outputs in `derived/research/A5/` (git-ignored). Aggregates only in committed files. Clear notebook outputs.
- Write `research/A5_context_baseline/PLAN.md` **before running anything**, by copying the pre-registration below. Then `RESULT.md` from the template, and update the A5 row in `research/README.md`.

## Pre-registration (copy into PLAN.md)

**Question.** How much of winning does pregame context explain? The answer is the baseline every later draft model must beat.

**Hypothesis H-A5.** The best context model, chosen on the tuning blocks, beats constant 50% on the confirmation blocks.

**Universe and level.** Draft universe (1,680 games), game level, predicting P(blue wins). Same scored games as F4, so the results line up with its benchmarks. The State universe (1,697 games) is a secondary check.

**Models.** Each is fitted per scored block on that block's training games, as in `benchmarks.evaluate_model_on_folds`, plus the online rating updates described above.

| ID | Model | Tuning constants |
|---|---|---|
| M0 | Constant 50% (the bar, from F4) | none |
| M1 | Blue-side rate (from F4) | none |
| M2 | Side term shrunk toward 50% and allowed to vary by league group and season (empirical-Bayes / partial pooling) | shrinkage strength |
| M3 | **Team Elo.** Rating per team. A new team starts at its league's mean. Between tournament splits (`games.split`), ratings regress toward the league mean by a factor r. P(blue) = logistic(α + β · (R_blue − R_red)), with α and β fitted on the block's training games | K, r |
| M4 | **Lineup Elo.** Rating per player; a team's rating is the mean of its five active players. Starting lineups are announced before the draft, so this is pregame information. A new player starts at the current mean of the team they join. Same regression, recalibration and update rule as M3 (each player in the lineup gets the team's update) | K, r |
| M5 | Best of M3/M4 + M2's side term + game number in series (categorical 1 / 2 / 3+) | from its parts |

- **Tuning grid:** K ∈ {8, 16, 24, 32, 48, 64} in rating points per series on a 400-point logistic scale, scaled by the number of games in the series; r ∈ {0, 0.25, 0.5, 0.75}; M2's shrinkage chosen from a small grid.
- **Selection rule:** for each model, choose the constants with the lowest mean log loss across tuning blocks 3–5. Choose the best model the same way. Freeze everything, then score confirmation blocks 6–9 once.

**Metrics** (PROTOCOL §4):

- log loss (primary), Brier, calibration intercept and slope;
- paired series bootstrap (2,000 resamples, seed 42) for:
  - the best model vs. M0;
  - the best model vs. M1;
  - M4 vs. M3;
  - M5 vs. its base;
- each reported overall, per league group and per season;
- the **share of games where the best model's prediction lies outside 40–60%**: how often context says anything confident.

**Verdict rule** (PROTOCOL §5):

- **Supported** if, on the confirmation blocks, the 95% interval for the log-loss gain of the best model over M0 excludes 0 **and** its calibration slope lies within 0.8–1.2.
- **Not supported** if the interval includes 0.
- **Inconclusive** if the interval excludes 0 but the slope is outside 0.8–1.2.
- Secondary comparisons (M4 vs. M3, side term, game number) are reported with intervals but carry no verdict.

**Known limitations, to state in RESULT.md:**

- No league plays another in this data, so ratings compare teams only within a league. Every game is within a league, so this does not bias the predictions.
- LCS exists only in 2026, so its ratings start cold in confirmation blocks.
- All tuning blocks are 2025.

## Deliverables

1. `src/research/ratings.py` + `test_ratings.py`. The tests cover:
   - ratings unchanged when later series are shuffled (future-shuffle);
   - game 2 of a series gets the same pre-series ratings as game 1;
   - a new team or player starting where specified;
   - regression between splits;
   - the lineup mean.
2. A function returning, per game, the as-of pre-series ratings (team and lineup) for blue and red and their differences. Save them for the whole development set to `derived/research/A5/ratings_asof.parquet` (git-ignored); later experiments use this as their context feature. For vault games, compute the as-of ratings too, without reading or scoring their outcomes, since the final vault test needs the features.
3. `research/A5_context_baseline/run.py`, which writes `derived/research/A5/summary.json`.
4. A short notebook, `research/A5_context_baseline/A5_context.ipynb`, for the owner to look at. It shows:
   - the tuning surface (log loss over K × r for M3 and M4);
   - confirmation log loss of M0–M5 with intervals;
   - the calibration plot of the best model, with counts per bin;
   - the distribution of predictions;
   - rating trajectories over time for the teams of one league group, as an illustration.

   No raw rows. Clear the outputs.
5. `PLAN.md` (written first), `RESULT.md`, the README row.
6. `python -m pytest src` passes.

**Done when:** PLAN.md exists and its date is earlier than the run's; the tests pass, including the leakage test; RESULT.md gives the verdict with numbers, counts and intervals. **Stop there.** Claude checks the result before anyone uses the ratings downstream.
