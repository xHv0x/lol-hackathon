# Evaluation protocol (binding)

Agreed 2026-12-26 (`DECISIONS.md` D-002). Applies to every experiment on the `v0.1` branch. Changing it needs a new entry in `DECISIONS.md`, written **before** the change is used.

## 1. Game universes

| Universe | Rule (from `derived/quality_flags.parquet`) | About | Used for |
|---|---|---|---|
| State | `analysis_eligible` | 1,697 | Analyses that don't need a complete draft (G15 curves, trajectories) |
| Draft | `draft_eligible` | 1,628 (1,680 after the D-010 fix) | Anything with draft inputs |

Every result states its universe and its game count. G15 uses all games, flagged ones included (`DECISIONS.md` D-009: F3 found the clock regressions don't change G15). Leaving out the flagged games is a sensitivity check, used where an experiment's plan asks for it.

## 1a. Level of observation

Every table and chart says which level it counts, and its denominator:

| Level | Rows per game | Example | Note |
|---|---|---|---|
| Game | 1 | blue win rate, G15 | The default for models (blue-minus-red) |
| Team | 2 | a team's gold at 15 | The two rows of a game are mirror images: intervals must resample games, not rows |
| Pick | 10 (or 20 with bans) | a champion's win rate | Rows from the same game share one outcome: intervals must resample games or series, and "n" is reported both as picks and as distinct games |

Intervals always resample at the game level or above (series for model comparisons, §7). Never treat team or pick rows as independent observations.

## 2. League groups

Four groups: **LCK**, **LEC**, **LCS**, **LTA** (LTA North, LTA South and LTA Cross-Conference together). Results are reported per group and per season (2025, 2026) as well as pooled.

## 3. The vault (final holdout)

- **Assignment**, per league group, on the State universe: order the group's series by the date of their first game. Starting from the latest, add whole series until the vault holds at least 20% of the group's games. If several series share the date where the cut falls, all of them go in.
- **Window start** for a group = the date of the earliest series in its vault.
- **Scoring vault games of a group:** the model is trained only on non-vault games (any group) whose series started **before** that group's window start.
- **Opening:** once, at the end of research. Before opening, a `DECISIONS.md` entry names at most three models, their settings and the metrics. All results are recorded, whatever they show.
- **Exploration and the vault:** descriptive views that involve no outcome (counts, coverage, missing values, schedules, pick and ban frequencies) may include vault games. Anything involving an outcome or a relationship to one (win, objectives, G15 against the win, champion win rates, the draft against G15) **excludes vault games**. Notebooks have a parameter `INCLUDE_VAULT`, default `False`, and say in the output whether vault games are in.
- The assignment rule lives here; the resulting list of series IDs is written to `derived/research/splits/` (git-ignored) by `src/research/splits.py`, the only code that assigns games to the vault or folds.

## 4. Development folds

- Take all non-vault games, order them by series start date, and cut them into consecutive blocks of about 150 games. Cuts fall only between dates, never inside a series or a date.
- Each block is scored by a model trained on all non-vault games whose series started before the block's first date.
- Blocks 1 and 2 are training only (never scored).
- Of the scored blocks, the earlier half are **tuning folds** (choose pooling strengths, ranks, depths, thresholds) and the later half are **confirmation folds** (settings frozen; verdicts come from here). With an odd number of scored blocks, the extra one is a confirmation fold.

## 5. No leakage

- **Cutoff** for a game = its series' start date. A pregame feature for a game may use only games from series that started before the cutoff.
- All pregame features (team ratings, champion and player histories, tendencies) come from `src/research/asof.py`, whose functions take a cutoff and see nothing after it.
- **Future-shuffle test:** a unit test changes every row after a cutoff (shuffles outcomes, drafts and states) and checks that features at that cutoff don't change. Every new as-of feature gets added to it.
- G15 and every other in-game state are **never** pregame inputs. They enter only conditional models (recovery, "win given state"), which are labeled conditional in tables and charts.
- Pick-time questions (once roles exist) use only the picks and bans already on the board at that pick.
- Champion lists, pooling strengths and thresholds are chosen on tuning folds only, never on the full data.

## 6. Metrics

- **Win and other binary targets:** log loss (primary), Brier score, calibration intercept and slope.
- **Multi-outcome targets** (us / them / neither): multiclass log loss.
- **Continuous targets** (G15 and similar): CRPS (primary), 80% interval coverage, mean absolute error.
- **Conditional models:** the same metrics within G15 bands, each band with its game count.
- **Always:** the game count behind each number, per league group and season.
- **Benchmarks in every comparison table:** constant 50%, blue-side rate (from the training games), and v0 retrained on each fold's training games.

## 7. Comparisons and verdicts

- Compare models on per-game score differences, with a bootstrap that resamples **whole series** (2,000 resamples, fixed seed), giving a 95% interval.
- **Supported:** on confirmation folds, the interval excludes zero in the hypothesized direction **and** the calibration slope is between 0.8 and 1.2.
- **Not supported:** the interval excludes zero in the other direction, or the point estimate is on the wrong side.
- **Inconclusive:** anything else. That is a valid result and is written up as such.
- An experiment may set a stricter rule in its `PLAN.md`, never a looser one.

## 8. Against overfitting

- Every model is shrunk or regularized. Each experiment adds at most a handful of new terms.
- Flexible models (boosting, factorization machines) are also fitted to a **shuffled-champion control** (champions permuted across games within each fold). A real gain has to exceed what the control gains.
- `research/README.md` keeps a running count of model comparisons made. Results found by trying many variants are hypotheses for the vault, not findings.
- Random seeds are fixed and recorded in each `RESULT.md`.

## 9. License

- Everything under `derived/` stays local and ignored, including split lists and fitted models.
- Committed files hold aggregates only (counts, rates, estimates, aggregate charts), per `DECISIONS.md` D-005. No rows, no extracts, no fitted models. Notebooks are committed with outputs cleared.
