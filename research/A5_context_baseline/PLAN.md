# A5: Context baseline (team strength) — plan

Written: 2026-12-28 (pre-run, before executing A5) · Pre-registration copied from `docs/research/BRIEF_A5_CONTEXT_BASELINE.md`.

## Question

How much of winning does pregame context explain? The answer is the baseline every later draft model must beat.

## Hypothesis

**Hypothesis H-A5.** The best context model, chosen on the tuning blocks (Blocks 3–5), beats constant 50% (M0) on the confirmation blocks (Blocks 6–9).

**Null hypothesis.** Pregame context models do not improve out-of-fold log loss over constant 50% on the confirmation blocks.

## Data

- **Primary universe:** Draft universe (`draft_eligible == True`, 1,680 games: 303 train-only, 447 tuning, 580 confirmation, 350 vault), game level, predicting `P(blue wins)`. Same scored games as F4 so the results line up directly with its benchmarks.
- **Secondary check:** State universe (`analysis_eligible == True`, 1,697 games: 307 train-only, 451 tuning, 588 confirmation, 351 vault).
- **Flagged-clock games:** Included (pregame context does not depend on in-game clock; matches F4 and `PROTOCOL.md` §1).
- **Vault rule (`PROTOCOL.md` §3):** The vault is **never** read for outcomes and **never** scored. As-of pre-series ratings are computed for vault games too (so the final vault test has the feature), strictly using non-vault games whose series started before each league group's vault window start (`series_start_date < window_start[league_group]`), without reading vault outcomes.
- **Folds:** Tuning blocks 3–5 (all 2025) are used to select tuning constants and the winning model. Confirmation blocks 6–9 (2025–2026) are scored **once** with all constants and model selection frozen.

## Method

### As-of rating rule (`PROTOCOL.md` §5)

A game's pregame features use only non-vault series whose `series_start_date` is strictly before that game's `series_start_date`. Ratings therefore update **once per series, after the series** (batched by `series_start_date`), using all games of the series. Game 2 (or later) of a series never sees game 1's result. Ratings keep updating through the scored blocks using earlier non-vault series only. All non-vault State-universe games (1,346 games) form the chronological rating history so real completed matches with incomplete draft feeds still update team and player ratings.

### Models

Each model is fitted per scored block on that block's training games (`get_training_games_for_block`), as in `benchmarks.evaluate_model_on_folds`, plus the online as-of rating updates described above:

| ID | Model | Specification | Tuning constants |
|---|---|---|---|
| M0 | Constant 50% | `ConstantHalfModel` (the bar, from F4) | none |
| M1 | Blue-side rate | `BlueSideRateModel` (empirical training blue win rate, from F4) | none |
| M2 | Shrunk side term | Empirical-Bayes / partial-pooling blue-side rate shrunk toward 50% and varying by `(league_group, season)`: global shrunk rate `p0 = (W + 0.5*m) / (N + m)`, cell rate `p_g = (w_g + m*p0) / (n_g + m)` (unseen cells receive `p0`; `m = inf` recovers 0.5) | shrinkage `m` |
| M3 | **Team Elo** | Rating per `team_id` (base 1500, 400-point logistic scale). A new team starts at its league's current mean (1500 if none yet). Between tournament splits (`games.split`), a team's rating regresses toward its league mean by factor `r`: `R <- (1 - r)*R + r*mu_L`. After each series of `G` games, Team A updates by `K * (W_A - G * E_A)` (scaled by `G`, zero-sum with Team B). Recalibration per block: `P(blue) = logistic(alpha + beta * (R_blue - R_red))` fitted on the block's training games | `K`, `r` |
| M4 | **Lineup Elo** | Rating per `player_id` (base 1500, 400-point logistic scale); a team's game rating is the mean of its 5 active starting players (identified by `participants.realized_role.notna()`, using no role labels). Starting lineups are announced before the draft, so this is pregame information. Between tournament splits, returning players regress toward the league mean by factor `r`. A new player starts at the current mean of the team they join (mean of already-known starters in that team's lineup, falling back to the team's prior regressed mean or league mean if all 5 are new). Same series update (each active player receives their team's per-game residuals summed across the series) and block logistic recalibration as M3 | `K`, `r` |
| M5 | Combined context | Best of M3/M4 (from tuning) + M2's side term (frozen `m*`, entered as logit offset `logit(p_g^M2)`) + game number in series (categorical `1` / `2` / `3+`, mean-centered on training shares so the side offset stays centered at M2's shrunk baseline), with `(beta, theta_2, theta_3+)` fitted by logistic regression on each block's training games | from its parts |

### Tuning grid and selection rule

- **M3 and M4 grid:** `K ∈ {8, 16, 24, 32, 48, 64}` in rating points per series on a 400-point logistic scale, scaled by the number of games in the series; `r ∈ {0, 0.25, 0.5, 0.75}` (24 combinations each).
- **M2 grid:** `m ∈ {10, 25, 50, 100, 200, 500, 1000, inf}` (8 shrinkage strengths, from light pooling to full shrinkage to 50%).
- **Selection rule:** For each model, choose the tuning constants with the lowest pooled game-level log loss across tuning blocks 3–5 (Draft universe). Choose the best context model overall (among M1–M5) the same way. Freeze all constants and model choice, then score confirmation blocks 6–9 **once**.

## Metrics and decision rule

### Metrics (`PROTOCOL.md` §6–7)

- Log loss (primary), Brier score, calibration intercept and slope;
- Paired series bootstrap (`2,000` resamples, seed `42`, resampling whole series) for:
  - best model vs. M0 (primary hypothesis);
  - best model vs. M1;
  - M4 vs. M3;
  - M5 vs. its base (best of M3/M4);
- Each reported overall, per league group (`LCK`, `LEC`, `LCS`, `LTA`), and per season (`2025`, `2026`);
- Share of games where the best model's prediction lies outside `40–60%` (`p < 0.40` or `p > 0.60`), showing how often context says anything confident.
- F4 `v0_retrained` reported alongside M0–M5 as a reference benchmark (`PROTOCOL.md` §6).

### Verdict rule (`PROTOCOL.md` §7)

- **Supported** if, on the confirmation blocks (Draft universe), the 95% paired series-bootstrap interval for the log-loss gain of the best model over M0 excludes 0 in the hypothesized direction (`ci_high < 0` for `best - M0`) **and** its calibration slope lies within `0.8–1.2`.
- **Not supported** if the 95% interval includes 0 (or is in the wrong direction).
- **Inconclusive** if the 95% interval excludes 0 in the hypothesized direction, **but** the calibration slope is outside `0.8–1.2`.
- Secondary comparisons (M4 vs. M3, M5 vs. its base, best vs. M1) are reported with 95% intervals but carry no verdict.

### Known limitations (to restate in `RESULT.md`)

- No league plays another in this data, so ratings compare teams only within a league. Every game is within a league, so this does not bias predictions.
- LCS exists only in 2026 (confirmation blocks); teams/players new to the dataset in LCS 2026 start cold at the league/team mean (while the 7 franchises and 36 players carrying shared IDs from LTA 2025 enter with split-regressed ratings).
- All tuning blocks (Blocks 3–5) are 2025 games.

## What each outcome would change

- **If supported:** Freeze the winning A5 context model and `derived/research/A5/ratings_asof.parquet` as the pregame context baseline that all later Track A/B/C experiments (A2b, A6, C0, B1, B4, B5) control for and must beat.
- **If not supported:** Context ratings do not add reliable out-of-fold signal over 50%; later models still record A5's ratings as a control check while investigating why team strength failed to generalize (e.g., short splits, roster churn, or cold-start LCS 2026).
- **If inconclusive:** Context has predictive signal over 50% but miscalibrated probabilities; inspect recalibration / league-season drift before freezing the baseline for downstream models.

## Expected outputs

- Tested modules: `src/research/ratings.py`, `src/research/test_ratings.py`, and future-shuffle leakage integration in `src/research/asof.py` / `src/research/test_asof.py`.
- Git-ignored outputs in `derived/research/A5/`:
  - `ratings_asof.parquet` (per-game pre-series team and lineup Elo ratings for all 1,697 State games, including vault games computed without reading vault outcomes);
  - `summary.json` (all tuning grids, confirmation metrics, subgroup breakdowns, bootstrap CIs, verdict);
  - `predictions_<model>.parquet` (out-of-fold predictions for tuning and confirmation blocks only; never vault).
- Runner: `research/A5_context_baseline/run.py`.
- Review notebook: `research/A5_context_baseline/A5_context.ipynb` (outputs cleared; aggregates only).
- Write-up: `research/A5_context_baseline/RESULT.md` and updated A5 row in `research/README.md`.

## Deviations

*(None yet.)*
