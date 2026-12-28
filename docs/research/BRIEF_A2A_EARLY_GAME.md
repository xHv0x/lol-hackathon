# Brief for Junie: A2a, early-game dynamics notebook

Written by Claude on 2026-12-28. Branch **`v0.1`**. Second step of the revised sequence (`docs/research/PROPOSAL_2026-12-28.md` §4, A2a; `DECISIONS.md` D-013). It is descriptive: no verdict, no model selection. The owner explores the notebook, then we discuss and write A2b's pre-registration from what we saw.

## How to use this brief (owner)

> Read docs/research/BRIEF_A2A_EARLY_GAME.md and build the A2a notebook. Then show me how to run it, and stop. Don't commit.

## About A5 (for Junie)

A5 was reviewed and committed (`5af61bd`). Claude's independent recomputation matched your M3 numbers. Per `DECISIONS.md` D-014, later experiments use the **M4 lineup-Elo rating difference** from `derived/research/A5/ratings_asof.parquet` as the team-strength control. Re-estimate its coefficient on whatever games a view uses, and report 2025 and 2026 separately. Don't change `ratings.py` or its frozen constants.

## Rules (Junie)

- Read `CLAUDE.md`, `.junie/AGENTS.md`, `docs/research/PROTOCOL.md`, `docs/research/PROPOSAL_2026-12-28.md` (§2 and A2 in §4), `docs/research/TABLES.md`, `research/README.md`, and the A0 notebook and helpers (`src/research/data_overview.py`, `plotting.py`). Reuse them.
- Don't train predictive models, change `derived/` tables, `src/pricing_v0.py` or `src/app.py`, or install anything without the owner's yes. Logic goes in a new tested module `src/research/early_game.py` (+ `test_early_game.py` on made-up data).
- **No raw rows** in any output. Every table and chart states its level (game or team-game), its count and denominator, which blocks it uses and whether vault games are in. Clear outputs before finishing.
- Write `research/A2a_early_game/PLAN.md` first: copy the scope rules and section list below. Afterwards write a short `RESULT.md` (descriptive notes only, no verdict) and update the A2a row in `research/README.md`.

## Scope rules, the important part

A2a looks at in-game states and, for the first time, at the win **given** a state. To keep later tests honest:

1. **The vault is never used** in any view.
2. **Views that involve who won** (section 4) use **blocks 1–5 only** by default: the training-only and tuning blocks, all 2025. The confirmation blocks (6–9, which hold all non-vault 2026 games) stay unseen for win-related views, because A2b and B5 will test claims on them.
   - The parameter `OUTCOME_BLOCKS` lets the owner widen this. If it includes any block from 6–9, every affected output prints a warning, and RESULT.md must record that confirmation outcomes were viewed.
3. **Views that don't involve who won** (sections 2, 3, 5, 6) may use all development blocks 1–9, so 2025 and 2026 can be compared.
4. **Nothing broken down by champion, composition or draft.** Those questions belong to A6, B4 and B5, and looking at them here would spend their test data.
5. G15 and every in-game state are conditional variables, never pregame features. Label them that way.

## Definitions

- **Gold difference at minute t:** blue minus red `gold` in `state_grid.parquet` (gold earned, `totalMoneyEarned`), at the minute-t snapshot.
- **Relative gold difference:** the difference divided by the two teams' total gold at t.
- **Team-game perspective** (for "win when behind"): each game appears twice, once from each team's side. Intervals then resample **whole series**, never rows (PROTOCOL §4), because the two rows of a game aren't independent.
- **Checkpoints:** 5, 10, 15 and 20 minutes. No development game ends before about 22 minutes, so these need no correction for finished games. Any view past minute 20 uses only games still running at that minute and says so.
- **Team strength:** the M4 rating difference, as above.

## The notebook: `research/A2a_early_game/A2a_early_game.ipynb`

**Parameters cell**, read by every later cell:

```python
CHECKPOINTS = [5, 10, 15, 20]
GOLD_MEASURE = "raw"            # "raw" or "relative"
LEAGUE_GROUPS = ["LCK", "LEC", "LCS", "LTA"]
SEASONS = [2025, 2026]
OUTCOME_BLOCKS = [1, 2, 3, 4, 5]   # blocks for win-related views (section 4); 6-9 = confirmation, see rule 2
INCLUDE_FLAGGED_CLOCK = True
DEFICIT_BANDS = [-4000, -2500, -1500, -500, 500, 1500, 2500, 4000]   # gold; edges for band views
MIN_BIN_GAMES = 30
```

**Sections.** Each one opens with a short Markdown cell (what it measures, why it matters) and runs on its own after setup. An empty selection prints "No games match the current parameters", as in A0.

1. **Setup and scope.** Load the tables, the fold assignment and the A5 ratings. Print the games in scope for outcome views and non-outcome views separately.
2. **How big are early leads?** For each checkpoint, by league-season (blocks 1–9):
   - distribution of the gold difference (histogram plus quantiles, standard deviation, kurtosis);
   - QQ plots against a normal, with a fitted Student-t for comparison;
   - raw next to relative.

   Also: total gold per minute by season (game tempo), which shows whether raw and relative differences should behave differently across seasons.
3. **Do leads last?** (blocks 1–9, no outcomes)
   - Fan chart of the gold difference by minute from 1 to 20, from the perspective of the team leading at 15.
   - Transition tables between bands (behind > 1,500 / even / ahead > 1,500) from 10 → 15 and 15 → 20, with counts.
   - Share of leads reversed, by season.
   - Correlation of the gold difference across checkpoints.
4. **Win given the early state** (`OUTCOME_BLOCKS` only, team-game perspective):
   - For each checkpoint: binned win rate against the gold difference, with 95% intervals (series bootstrap) and the count per bin. Hide bins under `MIN_BIN_GAMES`.
   - A fitted logistic curve overlaid; its slope per checkpoint, with an interval.
   - The same slope **with and without** the team-strength control, side by side: how much of "leaders win" is "better teams lead".
   - Comeback rates by deficit band (`DEFICIT_BANDS`), with counts.
   - Raw vs. relative: the logistic fit's log loss on the same games, as a descriptive comparison only (no selection; that is A2b).
   - Slopes by league group within blocks 1–5.
5. **Other early-state variables, without outcomes** (blocks 1–9): at 10, 15 and 20 minutes, the correlations of the gold difference with the XP difference, towers, kills and structures (from `state_grid`). This shows how much they overlap before A2b scores them against the win. Flag kill-based columns: kill totals disagree in 69 games (`FINDINGS.md`).
6. **Where the data has support** (blocks 1–9, no outcomes): for G15 and the other checkpoints, the gold range in which each band holds at least `MIN_BIN_GAMES` team-games, by season. This informs the deficit threshold k for recovery (fixed later, before B5).
7. **What we found.** A blank Markdown cell for the owner's notes during discussion.

## Deliverables

1. `src/research/early_game.py` + `test_early_game.py`. Tests on made-up data:
   - gold differences at a checkpoint, including the relative version;
   - the team-game perspective (each game twice, with opposite signs);
   - the series-bootstrap grouping;
   - transitions between bands;
   - `OUTCOME_BLOCKS` filtering and the confirmation-block warning;
   - the empty-selection message.
2. The notebook, run top to bottom without errors, then outputs cleared.
3. `PLAN.md` (written first), `RESULT.md`, the README row.
4. `python -m pytest src` passes.

**Done when** all of the above hold, nothing shows a raw row, and no win-related view used blocks 6–9 under the default parameters. **Stop there.** Claude checks, then the owner explores.
