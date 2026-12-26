# Brief for Junie: research groundwork (F0, F1, F4, F3, F2)

Written 2026-12-26. Branch: **`v0.1`**. Target: all done by **2026-12-29** (`DECISIONS.md` D-003).

These items build the ground every experiment stands on: whether the tools work, which games are held back, how models are scored, whether the G15 readings can be trusted, and who played which role. They are not hypothesis tests, so this brief stands in for their `PLAN.md`; each still gets a `RESULT.md`.

## How to use this brief (owner)

One Junie request per item, in this order: **F0 → F1 → F4 → F3 → F2**. For example:

> Read docs/research/BRIEF_F_GROUNDWORK.md and do F1 only. Then stop and tell me how to check it.

Look at the result before asking for the next one. F3 and F2 may need your judgment at the end; Junie should present options, not decide.

## Rules (Junie)

- Read `.junie/AGENTS.md` and `docs/research/PROTOCOL.md` first. The protocol is binding.
- Do only the item asked for.
- Each item gets a folder `research/<ID>_<name>/` with its `RESULT.md` (copy `research/_TEMPLATE/RESULT.md`), and a row update in `research/README.md`. Outputs go to `derived/research/<ID>/`.
- Committed files hold aggregates only. Lists of game or series IDs stay in `derived/`.
- Don't change `src/app.py` or `src/pricing_v0.py`. Only F2 may change `src/build_tables.py`.
- Every function in `src/research/` gets tests in `src/research/test_*.py` that run on small made-up tables, not the real data.
- Don't commit. The owner reviews first.

---

## F0. Environment check (no installs without the owner)

Checked by Claude on 2026-12-26: `.venv` already has jupyter, jupyterlab, notebook, ipykernel, matplotlib, pandas, pyarrow and numpy. **Missing:** seaborn, scipy, statsmodels and scikit-learn. `requirements.txt` doesn't list the Jupyter packages.

1. Confirm the list above and check that PyCharm can open and run a notebook with the `.venv` interpreter as its kernel. If this PyCharm edition can't run notebooks, say so; DataSpell is also installed.
2. Propose the packages to add, with versions, and show the owner which existing packages the install would change (`pip install --dry-run`). Install only after the owner says yes.
3. Add everything installed, plus the Jupyter packages already present, to `requirements.txt` with pinned versions.

Later experiments may need more (NumPyro or PyMC, LightGBM); add those when an experiment needs them, the same way.

**Done when:** the owner has approved the installs, `requirements.txt` is updated, and a test notebook runs in PyCharm.

## F1. Vault and folds

**First, check the keys** before anything depends on them. For each table in `derived/`: is `(series_id, session, game_id)` (plus `team_id`, `player_id`, `minute` or `order` where relevant) unique? Does every game in each table appear in `games.parquet`, and how many games in `games.parquet` are missing from each table? Report duplicates and orphans in the `RESULT.md`; if there are any, stop and report before building the splits.

**Build** `src/research/splits.py`, implementing `PROTOCOL.md` §2–4 exactly:

- League groups: LCK, LEC, LCS, LTA (LTA North + LTA South + LTA Cross-Conference).
- The vault: per group, the latest whole series until at least 20% of the group's State-universe games; ties on the cut date all go in. Window start per group.
- Development blocks: non-vault games in series-start-date order, consecutive blocks of about 150 games, cut only between dates. Blocks 1–2 training only; scored blocks split into tuning (earlier half) and confirmation (later half; the odd one out goes here).
- For any scored block or vault group, a function returning its training games (non-vault, series started before the block or window start).
- Writes the assignment to `derived/research/splits/assignment.parquet` (one row per game: game key, league group, `vault` / `train_only` / `tuning` / `confirmation`, block number).

**Tests** (made-up data): whole series never split; no vault game in any training set; each training set ends before its block starts; the same input always gives the same output; every game assigned exactly once.

**`RESULT.md` reports:** per league group and season, games in the vault and in each block type, for both the State and the Draft universe; each group's window start date; each block's date range and size. Flag any group whose vault has fewer than 40 Draft-universe games (`DECISIONS.md` D-002 says to revisit then).

**Done when:** tests pass and the counts add up to 1,697 (State) and 1,628 (Draft).

## F4. Evaluation harness and benchmarks

**Build:**

- `src/research/metrics.py`: log loss, Brier score, calibration intercept and slope (logistic regression of the outcome on the logit of the prediction), CRPS for a normal prediction and for a set of samples, interval coverage, and a **paired series bootstrap** (resample whole series, 2,000 times, fixed seed) for the difference between two models' per-game scores.
- `src/research/asof.py`: the start of the as-of feature module. For now one example feature: each champion's pick count and win rate in games from series that started before a cutoff. Include the **future-shuffle test** from `PROTOCOL.md` §5.
- `src/research/benchmarks.py`, three models that each take a set of training games and predict P(blue wins) for test games:
  1. constant 50%;
  2. blue-side win rate in the training games;
  3. **v0 retrained**: `pricing_v0.build_model` on pick rows from the training games only (filter the output of `pricing_v0.load_pick_rows`), then the blue win chance by the same formula as `price_draft`. Reimplement that formula in `benchmarks.py` if needed; don't edit `pricing_v0.py`.
- A small harness function: given a model and the fold assignment, train and predict per scored block and return one prediction per game (game key, block, block type, league group, prediction, outcome).

**Tests:** metrics against hand-computed values on tiny examples; the bootstrap never splits a series; the future-shuffle test.

**`RESULT.md` reports:** for the three benchmarks, log loss and Brier on tuning folds and on confirmation folds, pooled and per league group, with game counts; the bootstrap interval for v0 vs. blue-side rate on confirmation folds. Nothing is scored on the vault.

**Done when:** tests pass, and the v0 log loss is in the same range as in `docs/V0_BRIEF.md` (about 0.69). If it is far off, say so and stop.

## F3. Feed problems: clock regressions and unresolved draft undos

**Runner: a notebook** (`research/F3_feed_problems/F3_feed_problems.ipynb`) that the owner can run in PyCharm to see the tables and charts before choosing an option; the logic goes in tested functions in `src/research/`. Anything involving an outcome (win rate, G15 against the win) excludes vault games (`PROTOCOL.md` §3).

### Part A: clock regressions

382 games have `clock_regression` (and `gold_15_review_required`) set. `build_tables.py` currently ignores snapshots dated before the highest clock time already seen.

**Investigate** (aggregates in the write-up):

1. How big the backward jumps are (seconds), and when in the game they happen. In particular, how many fall between minute 13 and 17, where they could affect G15.
2. Whether flagged games differ from clean ones: league group, season, date, patch, duration, blue win rate, and the G15 distribution.
3. For flagged games, G15 computed two ways: the current rule, and an alternative (for example, taking the last snapshot whose clock is at or before 15:00 regardless of order). How often and by how much they differ.

**`RESULT.md` gives** the findings and **two or three options** for the owner (for example: keep all with a flag; drop only games whose jumps touch minutes 13–17; apply the alternative rule), each with how many games it keeps. Don't choose; the owner records the choice in `DECISIONS.md`.

### Part B: unresolved draft undos (added 2026-12-26, `DECISIONS.md` D-008)

LCS 2026 loses 25 of 212 games (11.8%) to unusable drafts, against 1.7–4.5% in the other groups. In 22 of them `draft_undo_unresolved` is true: an undo event in the draft couldn't be matched to the action it reverses. 11 of the 25 are LCS vault games, which is why the LCS vault has only 32 usable drafts.

1. Across all games with `draft_undo_unresolved`: what the unmatched undo events look like (event types, where in the draft they fall, whether the same pattern repeats), by league group and season. Describe patterns only; no raw rows in the write-up.
2. Whether a corrected matching rule would resolve them, and whether the resulting draft then has exactly 10 picks and 10 bans in a legal order.
3. If a fix works, propose it as a change to `src/build_tables.py` with tests, **but don't apply it** until the owner agrees. Report how many games it would make draft-eligible, per league group and split (vault / tuning / confirmation).

Rebuilding the tables after such a fix changes `draft_eligible` but not the vault assignment (which is defined on the State universe), so F1 doesn't need re-running; F1's counts for the Draft universe get updated in its `RESULT.md`.

**Done when:** the owner has the options with counts for Part A, and a yes/no on a fix for Part B.

## F3-fix. Apply the draft-undo and clock-spike fixes (owner approved 2026-12-26, `DECISIONS.md` D-010)

The owner chose to keep G15's current rule (D-009) and to fix two bugs in `src/build_tables.py`. One change, one rebuild.

**1. Draft undos.** Move the logic of `prepare_session_proposed` from `src/research/feed_triage.py` into `_prepare_session` in `src/build_tables.py`, with its unit tests added to `src/test_build_tables.py` (genuine unmatched undos and genuine same-draft ambiguities must still be flagged).

**2. Clock spikes.** In 83 games an end-of-game clock spike (the clock jumps to hours or more, then drops back) raises the "highest clock seen" mark, so every later snapshot is ignored. Claude's check: 1,602 objective events have an `effective_clock_seconds` past the end of the game, and 73% of minute-30 gold readings in those games are more than 60 s stale. Change the rule so that a forward jump of more than one hour over the previous reading is treated as a glitch: skip that reading and don't raise the mark. Add tests on made-up clock sequences (a spike then a return to normal; ordinary small backward jumps still handled as before).

**Before rebuilding, compare old and new code on every session** (write the comparison in `research/F3_feed_problems/RESULT.md` under a new "Fix applied" section, aggregates only):

- Games that were already draft-eligible: their 20 draft actions (order, side, type, champion) are **identical** under the new code. Any difference: stop and report.
- G15 (and G10) unchanged in every game. Any difference: stop and report.
- The 52 recovered games: draft-eligible, as in F3.
- The 83 spike games: after the fix, no objective has an `effective_clock_seconds` past the game's end, `effective_clock_seconds` agrees with `clock_seconds` within a few seconds, and minute-30 gold staleness looks like other games'.
- Nothing else changes in games with no spike and no draft undo (row counts per table, winner, duration).

**Then:**

1. Rebuild the tables (`derived/`) and confirm all Stage 0 tests pass.
2. Re-run F1's runner. The vault assignment must be **unchanged** (it is defined on the State universe); update the Draft-universe counts in F1's `RESULT.md`.
3. Re-run F4's runner and update its `RESULT.md` with the new numbers (keep the old ones, marked as superseded).
4. Update the F3 row in `research/README.md`.
5. Clear the outputs of `research/F3_feed_problems/F3_feed_problems.ipynb`.

**Done when:** all checks pass, the tables are rebuilt, F1 and F4 are updated, and tests pass. Don't commit.

## F2. Realized-role inference

**Runner: a notebook** (`research/F2_roles/F2_roles.ipynb`), so the owner can look at the agreement tables before the tables are rebuilt; the logic goes in tested functions.

Every role field in the tables is empty. This item fills `participants.realized_role` (TOP, JUNGLE, MID, BOT, SUPPORT) and `role_inference_confidence`. Plausible roles at the pick come later; leave them empty.

**Signals** to combine (check in the feed what is actually available before relying on any):

- the summoner spell Smite, or jungle items, for the jungler;
- support items for the support;
- player positions in the first minutes (from events that carry them) for top, mid and bot lane;
- the player's most common role across their other games;
- the constraint that each team has exactly one player per role (assign by best total score, for example with the Hungarian algorithm).

**Write-up:**

- How often the signals agree, per role.
- How many games could not be resolved with confidence, and why.
- For each player, the share of games in their main role (role swaps show up here).
- **Champions played in more than one role:** how many champions, what share of picks. This answers D-004's question of whether champion-level analysis is good enough.

**Tests:** on made-up games, the assignment always gives one player per role per team; a clear jungler (Smite) and support (support item) are found.

**Done when:** at least 95% of Draft-universe games have all ten roles assigned, or the write-up explains why not. Rebuild the tables with the updated `build_tables.py` and confirm the Stage 0 tests still pass.
