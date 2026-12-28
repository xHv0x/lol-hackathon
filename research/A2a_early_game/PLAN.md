# A2a: Early-game dynamics notebook — plan

Written: 2026-12-28 (pre-run, before building/running A2a) · Source brief: `docs/research/BRIEF_A2A_EARLY_GAME.md` · Branch: `v0.1` · Type: **Descriptive exploration (no verdict, no model selection)**.

## Question

How do early-game leads behave across minutes 5, 10, 15, and 20 (size, tail shape, tempo, persistence, reversals, overlap with other state variables, and sample support), and how strongly is winning associated with early gold leads with and without controlling for pregame team strength?

This is a descriptive exploration notebook (`PROPOSAL_2026-12-28.md` §4, A2a; `DECISIONS.md` D-013). It produces **no verdict** and **no model selection**; the owner explores the notebook, and its observations inform the pre-registration of A2b (early-state scorecard) and the deficit threshold `k` before B5.

## Scope rules

A2a looks at in-game states and, for the first time, at the win **given** a state. To keep later tests honest:

1. **The vault is never used** in any view.
2. **Views that involve who won (Section 4)** use **blocks 1–5 only** by default: the training-only and tuning blocks, all 2025. The confirmation blocks (6–9, which hold all non-vault 2026 games) stay unseen for win-related views, because A2b and B5 will test claims on them.
   - The parameter `OUTCOME_BLOCKS` lets the owner widen this. If it includes any block from 6–9, every affected output prints a warning, and `RESULT.md` must record that confirmation outcomes were viewed.
3. **Views that don't involve who won (Sections 2, 3, 5, 6)** may use all development blocks 1–9, so 2025 and 2026 can be compared.
4. **Nothing broken down by champion, composition or draft.** Those questions belong to A6, B4 and B5, and looking at them here would spend their test data.
5. **G15 and every in-game state are conditional variables, never pregame features.** Label them that way on every output.
6. **No raw rows** in any output. Every table and chart states its level (`game` or `team-game`), its count and denominator, which blocks it uses, and whether vault games are included (`Vault: EXCLUDED`). Clear notebook outputs before finishing.

## Definitions

- **Universe:** State universe (`analysis_eligible == True`, non-vault development blocks 1–9 = 1,346 games; blocks 1–5 = 758 games).
- **Gold difference at minute `t`:** blue minus red `gold` in `state_grid.parquet` (gold earned, `totalMoneyEarned`), at the minute-`t` snapshot.
- **Relative gold difference:** the gold difference divided by the two teams' total gold at minute `t`.
- **Team-game perspective** (for "win when behind" and support bands): each game appears twice, once from each team's side (opposite signs for gold difference and team-strength difference; complementary win indicators). Intervals resample **whole series**, never rows (`PROTOCOL.md` §4), because the two rows of a game and games within a series are not independent.
- **Checkpoints:** 5, 10, 15, and 20 minutes. No development game ends before about 21.9 minutes, so these need no correction for finished games. Any view past minute 20 uses only games still running at that minute and states so explicitly.
- **Team strength (`DECISIONS.md` D-014):** the M4 lineup-Elo rating difference (`lineup_elo_diff`, `K = 24, r = 0`, frozen on tuning) from `derived/research/A5/ratings_asof.parquet`. Re-estimate its coefficient on whatever games a view uses, and report 2025 and 2026 separately whenever both seasons are present. Do not change `src/research/ratings.py` or its frozen constants.

## Notebook parameters (`research/A2a_early_game/A2a_early_game.ipynb`)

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

An empty selection prints `"No games match the current parameters"`, as in A0.

## Section list

Each section opens with a short Markdown cell (what it measures, why it matters) and runs on its own after setup:

1. **Setup and scope.** Load the tables, the fold assignment, and the A5 ratings. Print the games in scope for outcome views and non-outcome views separately.
2. **How big are early leads?** For each checkpoint, by league-season (blocks 1–9, no outcomes):
   - distribution of the gold difference (histogram plus quantiles, standard deviation, kurtosis);
   - QQ plots against a normal, with a fitted Student-t for comparison;
   - raw next to relative;
   - total gold per minute by season (game tempo), showing whether raw and relative differences should behave differently across seasons.
3. **Do leads last?** (blocks 1–9, no outcomes):
   - fan chart of the gold difference by minute from 1 to 20, from the perspective of the team leading at 15;
   - transition tables between bands (`behind > 1,500` / `even` / `ahead > 1,500`) from `10 → 15` and `15 → 20`, with counts;
   - share of leads reversed, by season;
   - correlation of the gold difference across checkpoints.
4. **Win given the early state** (`OUTCOME_BLOCKS` only, team-game perspective):
   - for each checkpoint: binned win rate against the gold difference, with 95% intervals (series bootstrap) and the count per bin, hiding bins under `MIN_BIN_GAMES`;
   - a fitted logistic curve overlaid; its slope per checkpoint, with an interval;
   - the same slope **with and without** the team-strength control, side by side: how much of "leaders win" is "better teams lead";
   - comeback rates by deficit band (`DEFICIT_BANDS`), with counts;
   - raw vs. relative: the logistic fit's log loss on the same games, as a descriptive comparison only (no selection; that is A2b);
   - slopes by league group within blocks 1–5.
5. **Other early-state variables, without outcomes** (blocks 1–9): at 10, 15, and 20 minutes, correlations of the gold difference with XP difference, towers, kills, and structures (from `state_grid.parquet`). Flag kill-based columns (kill totals disagree in 69 games across the full dataset, `FINDINGS.md`).
6. **Where the data has support** (blocks 1–9, no outcomes): for G15 and the other checkpoints, the gold range in which each band holds at least `MIN_BIN_GAMES` team-games, by season. Informs the deficit threshold `k` for recovery (fixed later, before B5).
7. **What we found.** A blank Markdown cell for the owner's notes during discussion.

## Expected outputs

1. Tested module `src/research/early_game.py` and synthetic-data test suite `src/research/test_early_game.py` covering:
   - gold differences at a checkpoint, including the relative version;
   - the team-game perspective (each game twice, with opposite signs);
   - the series-bootstrap grouping;
   - transitions between bands;
   - `OUTCOME_BLOCKS` filtering and the confirmation-block warning;
   - the empty-selection message.
2. Interactive notebook `research/A2a_early_game/A2a_early_game.ipynb`, executed top-to-bottom without errors and then cleared of all outputs.
3. Descriptive `research/A2a_early_game/RESULT.md` (no verdict) and updated A2a row in `research/README.md`.

## Deviations

*(None yet.)*
