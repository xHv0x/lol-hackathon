# A2b: Early-state information scorecard — plan

Written: 2026-12-28 (pre-run, before implementing or running A2b) · Source brief: `docs/research/BRIEF_A2B_STATE_SCORECARD.md` · Branch: `v0.1` · Design: `docs/research/ADDENDUM_2026-12-28_BITTER_LESSON.md` §1, §4 (`DECISIONS.md` D-014, D-015).

> **Conditional-model notice:** Every model in A2b is a **conditional model** of the game outcome given an in-game state at minute *t* ∈ {10, 15, 20}. No state variable is ever a pregame feature, and all associations are predictive, not causal.

## Pre-registration

### Question

Which early-game state variables carry information about the win, given pregame context? How much does each add beyond the gold difference? Is the gold slope shared across league-seasons?

### Universe and level

- **Universe:** State universe (`analysis_eligible == True`), development games only (**1,346** games; **vault is never read and never scored**).
- **Level:** **Game level**, blue's perspective: `P(blue wins)` from blue-minus-red variables.
- **Comparable samples:** Every model at a given checkpoint uses **exactly the same games**. All 1,346 development games reach minute 21.87+, so no game has ended by any checkpoint (10, 15, or 20 minutes).
- **Flagged-clock games:** Kept in per `DECISIONS.md` D-009.

### Folds

As in A5 (`src/research/splits.py`). For each scored block `b`, fit on the games of blocks `< b`, predict block `b`:

- **Train-only:** blocks 1–2 (307 games, all 2025).
- **Tuning:** blocks 3–5 (451 games, all 2025). All model choices (gold representation `g*`, extra variables, ridge penalties) are made strictly on tuning blocks 3–5 at minute 15, then frozen.
- **Confirmation:** blocks 6–9 (588 games, late 2025 and 2026). Scored **once** after all choices are frozen. Because tuning is all 2025, stability across seasons can be seen only on confirmation.

### Pregame context (`DECISIONS.md` D-014)

- Context = the M4 lineup-rating difference (`lineup_elo_diff`, `K = 24, r = 0`, frozen on tuning) from `derived/research/A5/ratings_asof.parquet` plus an intercept.
- Both intercept and rating coefficient are re-estimated on each block's training games (`blocks < b`), and left **unpenalized** in all models (including S3 and H).
- Side and game number are left out (they added nothing in A5).

### Variables at minute `t ∈ {10, 15, 20}` (blue minus red)

| Code | Variable | Source |
|---|---|---|
| `gold_raw` | Gold difference, per 1,000 | `state_grid.gold` |
| `gold_rel` | Gold difference / both teams' total gold, in % | `state_grid.gold` |
| `xp` | XP difference, per 1,000 | `state_grid.xp` |
| `towers` | Towers destroyed difference | `state_grid.towers` |
| `structures` | Structures destroyed difference | `state_grid.structures_destroyed` |
| `kills` | Kills difference | `state_grid.kills` (flagged: kill totals disagree in 69 games across full dataset / 53 dev games) |
| `kills_recent` | Kills in the last 3 minutes `(t−3, t]`, difference (`(t−3)*60 < effective_clock_seconds <= t*60`) | `objectives` rows of type `kill` by `team_id`, using `effective_clock_seconds` |
| `dragons` | Dragons taken by `t` (`effective_clock_seconds <= t*60`), difference | `objectives` type `dragon`, **excluding `subtype == "Dragon"`** (duplicates) |
| `grubs` | Void Grubs taken by `t` (`effective_clock_seconds <= t*60`), difference | `objectives` type `void_grub` |
| `heralds` | Heralds taken by `t` (`effective_clock_seconds <= t*60`), difference | `objectives` type `herald` |

Levels and vision score are excluded (`DECISIONS.md` D-015).

### Ladder at each checkpoint (logistic regression; context always included)

| Step | Model | Specification |
|---|---|---|
| `S0` | Context only | `logit P(blue wins) = α + β_ctx · lineup_elo_diff` |
| `S1r` | Context + `gold_raw` | Unpenalized logistic regression |
| `S1q` | Context + `gold_rel` | Unpenalized logistic regression |
| `S1` | Context + chosen gold representation `g*` | Equal to `S1r` or `S1q` per Choice Rule 1 |
| `S2-x` | `S1` + one other variable `x` | For each of the 8 non-gold variables `x` (constant training columns receive coefficient 0) |
| `S2*` | `S1` + chosen extra variables (at most two) | Per Choice Rule 2; if none qualifies, `S2* = S1` |
| `S3` | Context + all variables (`g*` + all 8 non-gold variables), ridge-penalized | Inside each training fold, standardize each state variable `(x - mean) / sd` (0 if constant); minimize `NLL + 0.5 * λ * ||w_state||²` leaving intercept and context unpenalized |
| `H` | `S1` with partially pooled league-season gold slopes | `logit P(blue wins) = α + β_ctx · lineup_elo_diff + (β_g + δ_{ls}) · (g* / sd_train(g*))`, minimizing `NLL + 0.5 * λ * Σ δ_{ls}²` with `α, β_ctx, β_g` unpenalized; unseen league-seasons receive `δ_{ls} = 0` (the shared slope `β_g`) |

### Choices made on tuning blocks 3–5 only, at minute 15, then applied unchanged to minutes 10 and 20

1. **`g*`:** Whichever of `S1r` and `S1q` has the lower pooled tuning log loss at minute 15. If `|LL(S1r) - LL(S1q)| < 0.0005`, take `gold_raw`.
2. **Extra variables (`S2*`):** Rank the 8 `S2-x` models by tuning log-loss gain over `S1` (`LL(S1) - LL(S2-x)`, descending). Keep at most two variables, each with a positive gain of at least `0.0010`, adding them in that ranked order:
   - First, take the highest-ranked `x1` if `LL(S1) - LL(S2-x1) >= 0.0010`.
   - Second, among the remaining candidates whose marginal `S2-x` gain is `>= 0.0010`, test them in their `S2-x` ranked order on top of `S1 + x1`, keeping the first `x2` whose incremental tuning gain `LL(S1 + x1) - LL(S1 + x1 + x2) >= 0.0010`.
   - `S2*` is `S1` plus the kept variables (0, 1, or 2). If none qualifies, `S2* = S1`.
3. **Penalties for `S3` and `H`:** From the 8-value log-scale grid `λ ∈ {0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0}`, choose the `λ` with the lowest pooled tuning log loss at minute 15 (independently for `S3` and `H`), then apply unchanged to minutes 10 and 20.

### Metrics

- Log loss (primary), Brier score, calibration intercept and slope (`src/research/metrics.py`);
- Paired series bootstrap (**2,000 resamples**, **seed 42**) for all log-loss and Brier differences;
- Each reported **overall**, **per season** (`2025`, `2026`), and **per league group** (`LCK`, `LEC`, `LCS`, `LTA`);
- Per checkpoint, the **information share** `(LL_S0 − LL_S1) / (LL_S0 − LL_S1 at minute 20)`, with 95% series-bootstrap intervals.

### Pre-registered claims, scored once on confirmation (blocks 6–9) at minute 15

| Claim | Comparison | Verdict rule (`PROTOCOL.md` §5, §7) |
|---|---|---|
| **C1** | `S1` vs. `S0`: gold adds information beyond context | **Supported** if the 95% paired series-bootstrap CI for log-loss gain (`LL_S0 − LL_S1`) excludes 0 on the positive side (`LL_S1 − LL_S0` upper CI `< 0`) **and** `S1`'s confirmation calibration slope is within `0.8–1.2`; **inconclusive** if the CI excludes 0 in the hypothesized direction but the slope is outside `0.8–1.2`; **not supported** otherwise |
| **C2** | `S2*` vs. `S1`: other variables add beyond gold | Same rule. If `S2* = S1`, C2 is **"not supported (no variable qualified on tuning)"** |
| **C3** | `S3` vs. `S1`: all variables together add beyond gold | Same rule |
| **C4** | `H` vs. `S1`: league-season-specific slopes beat a shared slope | Same rule |

### Descriptive checks (with 95% intervals, no verdict)

- `S1r` vs. `S1q` on confirmation, overall and by season (`2025` vs. `2026`): does the 2026 tempo shift favour relative gold?
- The estimated spread of league-season slopes in `H`, for `gold_raw` and for `gold_rel`: does relative gold reduce the heterogeneity?
- The full ladder at minutes 10 and 20, and the information shares.
- The kill sensitivity check: C2 and C3 rerun without the 53 development games whose kill totals disagree (`~player_kill_sum_matches_team | ~kill_events_match_final_team_kills`).

### Not in scope

- Choosing the checkpoint. Minute 15 is primary by decision (`DECISIONS.md` D-015).
- Predictability of early states from the draft (that is B4's question).

## Expected outputs

1. Tested module `src/research/state_features.py` and synthetic-data test suite `src/research/test_state_features.py` covering checkpoint variables from `state_grid` and `objectives` (generic `Dragon` exclusion, `(t−3, t]` window), blue-minus-red signs, identical game sets across the ladder, choice rules for `g*` and extra variables, and strict vault exclusion.
2. Runner `research/A2b_state_scorecard/run.py`, writing git-ignored `derived/research/A2b/summary.json` and per-model out-of-fold predictions (`predictions_m10.parquet`, `predictions_m15.parquet`, `predictions_m20.parquet`).
3. Review notebook `research/A2b_state_scorecard/A2b_scorecard.ipynb` (outputs cleared) showing the scorecard table & log-loss gain chart with intervals, calibration of `S1` at minute 15 with bin counts, and league-season slopes from `H` (raw vs. relative).
4. Write-up `research/A2b_state_scorecard/RESULT.md` and updated A2b row + comparison count in `research/README.md`.

## Deviations

*(None yet.)*
