# Brief for Junie: A2b, early-state information scorecard

Written by Claude on 2026-12-28. Branch **`v0.1`**. Design: `docs/research/ADDENDUM_2026-12-28_BITTER_LESSON.md` §1 (`DECISIONS.md` D-015), with §4 for league heterogeneity. A2b is pre-registered, and it is the first early-game analysis that scores the **confirmation blocks, including 2026**. Every choice is made on the tuning blocks first.

## How to use this brief (owner)

> Read docs/research/BRIEF_A2B_STATE_SCORECARD.md and run A2b. Stop when the result is written, and don't commit.

## Rules (Junie)

- Read `CLAUDE.md`, `.junie/AGENTS.md`, `docs/research/PROTOCOL.md`, the addendum (§1, §4), `docs/research/TABLES.md`, `research/A2a_early_game/RESULT.md`, and `src/research/` (`splits.py`, `metrics.py`, `benchmarks.py`, `ratings.py`, `early_game.py`). Reuse them.
- **The vault is never read.** Score tuning blocks 3–5 and confirmation blocks 6–9 only. Make every choice (gold representation, extra variables, penalties) on tuning, then freeze, then score confirmation **once**.
- These are **conditional models** (win given an in-game state). Label them as such in every output. No state variable is ever a pregame feature.
- Context = the M4 lineup-rating difference from `derived/research/A5/ratings_asof.parquet` plus an intercept. Re-estimate both on each block's training games (D-014). Side and game number are left out: they added nothing in A5.
- New logic goes in `src/research/state_features.py` + `test_state_features.py` (made-up data). No change to `derived/` tables, `pricing_v0.py`, `app.py` or `ratings.py`. No installs without the owner's yes. Outputs go to `derived/research/A2b/` (git-ignored). Aggregates only in committed files.
- Write `research/A2b_state_scorecard/PLAN.md` **first**, by copying the pre-registration below. Then `RESULT.md` and the README row.

## Pre-registration (copy into PLAN.md)

**Question.** Which early-game state variables carry information about the win, given pregame context? How much does each add beyond the gold difference? Is the gold slope shared across league-seasons?

**Universe and level.** State universe, development games only (1,346). **Game level**, blue's perspective: P(blue wins) from blue-minus-red variables. Every model at a given checkpoint uses exactly the same games. All development games reach minute 22, so no game has ended by any checkpoint.

**Folds.** As in A5. For each scored block b, fit on the games of blocks < b, predict block b. Tuning: blocks 3–5 (all 2025). Confirmation: blocks 6–9 (late 2025 and 2026).

**Variables at minute t ∈ {10, 15, 20}** (blue minus red):

| Code | Variable | Source |
|---|---|---|
| `gold_raw` | Gold difference, per 1,000 | `state_grid.gold` |
| `gold_rel` | Gold difference / both teams' total gold, in % | `state_grid.gold` |
| `xp` | XP difference, per 1,000 | `state_grid.xp` |
| `towers` | Towers destroyed difference | `state_grid.towers` |
| `structures` | Structures destroyed difference | `state_grid.structures_destroyed` |
| `kills` | Kills difference | `state_grid.kills` (flagged: kill totals disagree in 69 games) |
| `kills_recent` | Kills in the last 3 minutes (t−3, t], difference | `objectives` rows of type `kill` by `team_id`, using `effective_clock_seconds` |
| `dragons` | Dragons taken by t, difference | `objectives` type `dragon`, **excluding `subtype == "Dragon"`** (duplicates) |
| `grubs` | Void Grubs taken by t, difference | `objectives` type `void_grub` |
| `heralds` | Heralds taken by t, difference | `objectives` type `herald` |

Levels and vision score are excluded (D-015).

**Ladder at each checkpoint** (logistic regression; context always included):

| Step | Model |
|---|---|
| S0 | Context only |
| S1r | Context + `gold_raw` |
| S1q | Context + `gold_rel` |
| S1 | Context + the chosen gold representation g* |
| S2-x | S1 + one other variable x, for each x in the table |
| S2* | S1 + the chosen extra variables (at most two) |
| S3 | Context + all variables (g* only), ridge-penalized |
| H | S1 with partially pooled league-season gold slopes (ridge on g* × league-season terms) |

**Choices made on tuning blocks 3–5 only, at minute 15,** then applied unchanged to 10 and 20:

1. **g\*** = whichever of S1r and S1q has the lower pooled tuning log loss. If they differ by less than 0.0005, take `gold_raw`.
2. **Extra variables:** rank the S2-x models by tuning log-loss gain over S1. Keep at most two variables, each with a positive gain of at least 0.0010, adding them in order. S2* is S1 plus those variables. If none qualifies, S2* = S1.
3. **Penalties** for S3 and H: from a grid of 8 values on a log scale, the one with the lowest pooled tuning log loss.

**Metrics:**

- log loss (primary), Brier, calibration intercept and slope;
- paired series bootstrap (2,000 resamples, seed 42) for differences;
- each reported overall, per season and per league group;
- per checkpoint, the **information share** (LL_S0 − LL_S1) / (LL_S0 − LL_S1 at minute 20).

**Pre-registered claims, scored once on confirmation at minute 15:**

| Claim | Comparison | Verdict rule |
|---|---|---|
| C1 | S1 vs. S0: gold adds information beyond context | PROTOCOL §5: supported if the 95% interval for the log-loss gain excludes 0 and S1's calibration slope is within 0.8–1.2; inconclusive if the interval excludes 0 but the slope is outside; not supported otherwise |
| C2 | S2* vs. S1: other variables add beyond gold | Same rule. If S2* = S1, C2 is "not supported (no variable qualified on tuning)" |
| C3 | S3 vs. S1: all variables together add beyond gold | Same rule |
| C4 | H vs. S1: league-season-specific slopes beat a shared slope | Same rule |

**Descriptive, with intervals, no verdict:**

- S1r vs. S1q on confirmation, by season: does the 2026 tempo shift favour relative gold?
- The estimated spread of league-season slopes in H, for raw and for relative gold: does relative gold reduce the heterogeneity?
- The full ladder at minutes 10 and 20, and the information shares.
- The kill sensitivity check: C2 and C3 rerun without the 53 development games whose kill totals disagree.

**Not in scope:** choosing the checkpoint. Minute 15 is primary by decision (D-015). Predictability from the draft is B4's question.

## Deliverables

1. `src/research/state_features.py` + `test_state_features.py`. Tests:
   - checkpoint variables computed from `state_grid` and `objectives` on made-up games (including the generic `Dragon` exclusion and the (t−3, t] window);
   - blue-minus-red signs;
   - identical game sets across the ladder;
   - the choice rules for g* and the extra variables;
   - no vault rows.
2. `research/A2b_state_scorecard/run.py`, writing `derived/research/A2b/summary.json` and per-model predictions.
3. A short notebook, `research/A2b_state_scorecard/A2b_scorecard.ipynb`, for the owner. It shows:
   - the scorecard table and a chart of log-loss gain by step and checkpoint, with intervals;
   - calibration of S1 at minute 15, with counts per bin;
   - league-season slopes from H, raw against relative.

   Outputs cleared.
4. `PLAN.md` (written first, with an earlier timestamp than the run), `RESULT.md` (claims C1–C4 with verdicts, numbers, counts and intervals; the descriptive results), the README row.
5. `python -m pytest src` passes.

**Done when** the above holds. **Stop there.** Claude checks the result.
