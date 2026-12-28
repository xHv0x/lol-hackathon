# Research plan for v0.1

Written by Claude on 2026-12-26 and **agreed by the owner the same day** (all five decisions in §7; see `DECISIONS.md` D-001 to D-005). Nothing here has been run yet. Counts come from the local Stage 0 tables (`derived/`), read on 2026-12-26.

**Revised 2026-12-28:** Track A, C0, A6, B4 and B5 were revised and re-sequenced in `PROPOSAL_2026-12-28.md` (agreed; D-012, D-013). Where §2 below differs, that document wins.

The evaluation protocol in §3 is restated as the binding version in `PROTOCOL.md`. If the two ever disagree, `PROTOCOL.md` wins.

**Purpose of v0.1:** find out whether the data supports the project's hypotheses, and let what we find decide the model's design. It is not a plan to build the whole methodology. `docs/METHODOLOGY.md` supplies the questions; it doesn't limit the answers. G15 (gold difference at 15 minutes) is the first reference point, not a settled risk indicator.

---

## 0. What the review found (and why it shapes the plan)

1. **League and time overlap only partly.** The 1,697 valid games are spread like this:

   | | LCK | LEC | LCS | LTA N | LTA S | LTA Cross |
   |---|---|---|---|---|---|---|
   | 2025 | 535 | 296 | 0 | 189 | 193 | 40 |
   | 2026 | 0 | 232 | 212 | 0 | 0 | 0 |

   (Quarterly detail: LCS has 2026 games only; LCK and LTA end in 2025 Q3; LEC is the only league in both seasons.) So "hold back the most recent period" would test almost only LCS and LEC 2026, and a better score there could be a league effect, a season effect or a rule change. **The holdout and the folds have to be per league** (§3).
2. **Roles are missing.** `realized_role`, `plausible_roles`, `flex`, `blind`, `counter`, `phase` and `rule_regime` are empty in every row. Anything role-aware (champion × role, lane counters, player-on-role) waits on role inference. Most early experiments can work at the champion level, since most champions mostly play one role, but that is itself something to check (F2).
3. **382 games have clock regressions** and their G15 is flagged for review. That's 23% of the sample, too many to drop without checking whether they differ (league, date, outcome).
4. **G15 is available in all 1,697 valid games**, with median staleness 2 s and maximum 33 s. Gold is `totalMoneyEarned`, so G15 is a gap in gold earned, not in gold held.
5. **v0 is a weak but real benchmark.** On one chronological split it had log loss 0.687 against 0.690 for the blue-side rate. Its pooling strength (100) was fixed by hand, not tuned. As a benchmark it should be retrained inside each fold of the new protocol, not used with its in-sample ratings.
6. **Kill-based targets have problems.** 69 games have kill totals that don't match, and "ambiguous undo" events appear in 1,677 games. First Blood and kill features need a check before use; gold and towers are cleaner.

---

## 1. Branch structure

**Git**

- `v0` stays **frozen** as the working prototype. Add a tag at its last commit, `v0-benchmark`, so the exact benchmark version can always be checked out. (A tag is a permanent label on one commit; the branch can still move, the tag can't.)
- New branch **`v0.1`**, created from `v0` as you asked. All research happens there. No sub-branches per experiment: one research branch with one folder per experiment is easier to follow, and the history is enough to recover anything.
- `main` isn't touched. Merging stays your decision.

**Folders in `v0.1`** (everything under `derived/` stays git-ignored, as now)

```
docs/research/
  PROTOCOL.md        the agreed evaluation protocol (§3 of this file, once agreed)
  DECISIONS.md       decision log (§5)
  FINDINGS.md        running summary of findings; becomes the methodology write-up
research/
  README.md          index of all experiments with status and verdict
  F1_vault_and_folds/
    PLAN.md          written and committed before running
    RESULT.md        aggregates only, written after running
    run.py or .ipynb outputs cleared before commit
  A2_g15_anchor/ ...
src/research/        shared code used by every experiment
  splits.py          vault and fold assignment, the one place it is defined
  asof.py            features computed "as of" a cutoff date (team rating, champion history)
  metrics.py         log loss, Brier, calibration slope, CRPS, paired bootstrap by series
  benchmarks.py      constant, blue-side rate, v0 engine retrained per fold
derived/research/    outputs per experiment (ignored)
```

The v0 board (`src/app.py`, `src/pricing_v0.py`) stays as it is on `v0.1` too. Research code doesn't import from the app.

---

## 2. Experiments, in priority order

Three tracks: **A** exploration, **B** statistical and ML experiments, **C** risk methodology. **F** is groundwork the others depend on. Each experiment states its hypothesis and a decision rule before it runs.

**Time.** 17 days remain. The research phase needs to end by about **January 4** to leave a week for the engine, board, write-up and video. Tier 1 fits that window; Tier 2 only if Tier 1 goes smoothly; Tier 3 is parked.

### F. Groundwork (Tier 1, first)

| ID | What | Output | Decides |
|---|---|---|---|
| F1 | Lock the holdout and folds (§3) | Fold table by league and date (in `derived/`); the rule itself in `PROTOCOL.md` | Fixed from here on |
| F2 | Realized-role inference from the player's usual role, early positions, Smite and support items, one role per team | Role per participant with a confidence; agreement rate between signals; share of champions played in more than one role | Whether champion-level analyses are good enough, and which champions need role splits |
| F3 | Feed problems: clock regressions and (added by D-008) unresolved draft undos | Compare flagged vs. clean games on league, date, G15 distribution and win rate; size of the clock jump. Why LCS 2026 loses 12% of drafts to unmatched undo events, and whether a fix works | Keep, fix or drop the 382; every G15 result is also reported without them. Whether to fix draft undo matching |
| F4 | Evaluation harness and benchmark ladder | Constant, blue-side rate, v0 retrained per fold, all scored by the same code | The bar every later model must clear |

### A. Exploratory data analysis

| ID | Tier | Question / hypothesis | Method | Expected output | Decides |
|---|---|---|---|---|---|
| A0 | 1 | What is in the tables, and how do they fit together? (Added 2026-12-26, D-007.) | Owner-driven notebook: schemas, keys and joins, eligibility, missing values, coverage by date / league / team / patch, champion and player representation, minute-level and objective coverage, quality flags | `notebooks/A0_data_overview.ipynb`; `docs/research/TABLES.md` (data dictionary) | Shared understanding before modeling; any data problem found goes back to groundwork |
| A1 | 1 | Where is the data thin? | Counts by league × season × patch, per champion, per player, per player-champion pair | Support heatmaps; share of champions with < 20 and < 50 games in training | Minimum support before the tool shows a number; how much pooling is needed |
| A2 | 1 | **G15 as anchor.** H: win probability is close to logistic in G15 with one slope shared across leagues and seasons | Binned win rate with interval and game count per bin; logistic vs. spline (GAM); slope by league and season; G15 tails (normal vs. Student-t) | Curve with support; Δ log loss of spline over logistic; slope estimates by league with intervals | Functional form; whether league or season needs its own slope; supported deficit range for scenarios |
| A3 | 1 | **Is G15 the best early-game summary?** H: another state measure at 10–20 min carries more information about the result | Compare candidates: G10/G15/G20, gold *share* (G15 relative to total gold), XP gap, towers, a combined state index (C1). Score each on three tests: predicts the win; is partly predictable from the draft; isn't just team strength | An "indicator scorecard" table | Which scenario variable the risk model uses; G15 stays unless something clearly beats it |
| A4 | 2 | How do leads evolve? H: leads snowball (bigger leads grow faster) | Gold-difference paths by minute; growth rate vs. lead size; how often the leader at 15 loses | Fan chart; comeback base rates by deficit size | Shape of m(D, t); whether 15 min is early enough to call "early" |
| A5 | 1 | How much of the win is team strength? | As-of team rating (Elo or Glicko); champion win rates before and after adjusting for it | Variance share; how far champion effects shrink after adjustment | Whether a team-strength term is mandatory in every model (expected yes) |
| A6 | 1 | **Are champion effects stable at all?** H: champion win effects estimated on two disjoint halves of the data correlate positively | Split-half reliability: estimate shrunk champion effects on two halves (by series), correlate; repeat for the effect on G15 | Reliability coefficients with bootstrap intervals, for win and for G15 | If close to zero, per-champion terms are mostly noise and the model must work at a coarser level (classes, signatures) |
| A7 | 2 | Which objectives move together, and how much is just G15? | Joint frequencies of first objectives; partial associations given G15 | Dependence table before and after G15 | Which objective scenarios are worth keeping |
| A8 | 2 | How fast does the meta drift? | Champion presence and effect by patch; 2025 vs. 2026 | Drift plots for top champions | Random walk over patches vs. season term vs. ignore |
| A9 | 3 | Fearless series patterns | Picks by game number, pool depletion | Descriptives | Parked unless time |

### B. Statistical and ML experiments

| ID | Tier | Question / hypothesis | Method | Expected output | Decides |
|---|---|---|---|---|---|
| B1 | 1 | **How much does the draft explain?** H: champion terms improve log loss over context + team strength, but by little | Ladder: constant → side → + league/season → + team rating → + champions → (+ players, if roles exist). **The bar is constant 50%** (F4: on confirmation folds it beat both the blue-side rate and v0); the side term is shrunk and may vary by league and season | Δ log loss per step with paired series-bootstrap intervals | The size of the draft signal; how much the board can honestly claim |
| B2 | 1 | Which champion estimator works best on this sample? | Empirical-Bayes shrinkage with pooling strength tuned by cross-validation (v0 with a tuned κ); ridge logistic with blue-minus-red encoding; hierarchical Bayesian logistic (NumPyro) | Fold scores; agreement of champion estimates across the three | The champion layer's estimator; Bayesian only if it helps or is needed for intervals |
| B3 | 2 | **Are there nonlinearities and interactions the linear model misses?** | Shallow gradient boosting and a rank-2 factorization machine on the same inputs as B1; a shuffled-champion control to see how much a flexible model "finds" in noise | Δ log loss vs. linear; interaction candidates (SHAP interaction values) | Used to generate hypotheses. A pair or interaction enters the model only if it holds up on later folds |
| B4 | 1 | **Can the draft predict the early game?** H: draft + team strength predict G15 better than team strength alone | Ridge / hierarchical regression of G15 (and the A3 winner) on draft and context; Student-t errors if A2 shows heavy tails | Δ CRPS and R² out of fold; champion effects on G15 with reliability (from A6) | **Exposure go/no-go:** if the draft doesn't predict the early game, "exposure" is mostly team strength and must be presented that way |
| B5 | 1 | **Does the draft change recovery?** H: a draft-dependent slope b(D) on G15 beats a shared slope (the go/no-go from `IDEAS.md`) | win ~ a(D) + b(D)·G15 + team strength, with b(D) from pooled champion terms or one compact composition score; compare against shared b | Δ log loss with interval; estimated spread of b(D) across real drafts | **Recovery go/no-go.** If no gain, recovery is reported at a coarser level (C4 alternatives) |
| B6 | 2 | Can champions be described by data-derived "signatures"? | Effects on G10/G15/G20, duration and objectives; reduced-rank or PCA summary | 2–3 interpretable axes (e.g. early vs. scaling), their reliability | Compact composition features for B5 and the board |
| B7 | 3 | Draft policy model (what will the opponent pick) | Conditional logit over legal champions | Top-k accuracy | Needed only for live suggestions; parked |

### C. Risk methodology

| ID | Tier | Question / hypothesis | Method | Expected output | Decides |
|---|---|---|---|---|---|
| C0 | 1, **run early** | **Power check: can ~1,300 training games detect what we're looking for?** | Simulate games from the C-model (m, s, a, b varying by draft) at plausible effect sizes, refit, see how often B4/B5 detect the variation | Detection rate vs. effect size; smallest detectable spread in b(D) | Whether B5 is worth running at the champion level, or should start at a coarser level |
| C1 | 1 | A single "early state" index instead of raw G15 | Out-of-fold win model on the state at 15 min (gold, XP, towers, objectives); its logit is the scenario variable | Index vs. G15 in A3's scorecard | Whether the scenario axis is G15 or a combined index |
| C2 | 1 | Exposure: what does the draft change, the mean or the spread of the early game? | Location–scale regression of G15: m(D) and s(D) | Whether draft-dependent s(D) improves CRPS | Whether "volatility" is a real draft property or only the mean matters |
| C3 | 1 | Recovery at a fixed deficit, confounding checked | q(D | G15 = −k) from B5, with and without team strength; matched check on held-out games with similar G15 | Recovery estimates at common deficits; how much they move once team strength is in | Whether recovery claims survive confounding |
| C4 | 2 | Alternative measures of scenario dependence | Compare: slope b(D) ("early-game beta"); scenario standard deviation; share of Var(W) from Var(q_S) (law of total variance); win chance by game length (careful: length is an outcome); win chance after losing a specific objective | Which measures agree, which are estimable with intervals | The risk number(s) shown to coaches |
| C5 | 1 | Coherence | Check Σ π_s q_s (or the integral) against the direct pregame model on held-out games | Gap per fold | Whether the decomposition can be shown as consistent |
| C6 | 2 | Robustness | Vary deficit k, horizon (10/15/20) and the A3 index | Rank stability of drafts on risk measures | How strongly the board can word risk differences |

**Critical path (revised 2026-12-28, D-013):** F1–F4 → A0 → A5 → A2a (owner notebook) → X (open exploration) → A2b → C0 → A6 → B4 → B5, with the owner's champion labels done in parallel before A6. A3 and A4 are absorbed into A2. ~~Original: A2, A5, A6, C0 in parallel → B1, B4, C1 → B5/C3 → C5.~~ The two go/no-go results (B4 for exposure, B5 for recovery) decide the engine's design.

---

## 3. Evaluation protocol

**Units.** One row per game, blue-minus-red features, a model symmetric in sides. Whole series always stay together.

**Holdout ("vault").** Per league group, the last ~20% of that group's valid games by date, whole series only. Rough size: about 110 LCK, 105 LEC, 42 LCS and 85 LTA (North, South and Cross-Conference as one group), about 340 games in all. The vault games for league L are scored by a model trained only on games (any league) dated before L's vault window starts. The rule, not the list of IDs, goes in `PROTOCOL.md`; the ID list lives in `derived/`. **Opened once**, at the end, for at most three pre-declared models.

**Development folds.** Rolling origin over the remaining games: blocks of about 150 games in date order (series intact), each scored by a model trained on everything dated before it. The first two blocks are training only. Split the scored folds in two:

- **Tuning folds** (earlier half): choose pooling strengths, ranks, tree depths.
- **Confirmation folds** (later half): settings frozen; this is where an experiment's verdict comes from.

**No leakage, enforced by code.**

- Every feature comes from `asof.py`, which takes a cutoff date and sees nothing after it (team ratings, champion history, player history). Cutoff = the series start date.
- **Future-shuffle test:** a unit test changes all data after the cutoff and checks that the features don't change.
- G15 and all in-game states are never pregame inputs. They enter only conditional models (recovery), labeled as such.
- For pick-time questions (later, once roles exist), only picks and bans already on the board.

**Metrics.** Log loss is primary; Brier; calibration intercept and slope (more stable than binned curves at this size). Continuous targets: CRPS and 80% interval coverage. Conditional (recovery) models: log loss within G15 bands. Always reported per league and season, so a gain in one league isn't credited to all.

**Comparisons.** Per-game score differences, bootstrapped by series, 95% interval. An experiment "supports" its hypothesis only if the interval on confirmation folds excludes zero in the right direction and calibration slope stays within about 0.8–1.2. Otherwise "not supported" or "inconclusive", stated as such.

**Against overfitting.**

- A complexity budget: each experiment adds at most a handful of new terms, all shrunk.
- The shuffled-champion control (B3) shows how much a flexible model gains from noise alone; real gains have to exceed that.
- A running count of comparisons made, in `research/README.md`. Results found by searching many variants are hypotheses for the vault, not findings.
- G15 results reported with and without the 382 flagged games (F3).

**Benchmarks on every table:** constant 50%, blue-side rate, and v0 retrained per fold.

---

## 4. Methods worth exploring at this sample size

About 1,300 training games, 154 champions, 285 players, median 3 games per player-champion pair.

**Main tools**

- Regularized logistic regression (ridge, occasionally lasso) with symmetric blue-minus-red encoding.
- Empirical-Bayes / beta-binomial shrinkage, with the pooling strength chosen by cross-validation.
- Bayesian hierarchical GLMs (NumPyro or PyMC): partial pooling and honest intervals.
- Splines / GAMs for curves such as win vs. G15.
- Location–scale (distributional) regression for G15, with Student-t errors if tails are heavy.
- Varying-coefficient models for b(D).
- Elo / Glicko / dynamic Bradley–Terry for team strength.
- Split-half reliability and simulation-based power analysis as diagnostics.

**Exploratory, for generating hypotheses only**

- Shallow gradient boosting (depth 2–3, strong regularization) and SHAP interaction values.
- Factorization machines of rank 1–3 for pair interactions.
- PCA / reduced-rank regression for champion signatures.

**Avoid at this sample size:** neural networks; full five-champion compositions as categories; free player-champion effects; unconstrained boosting on one-hot drafts as a final model; clustering compositions and treating the clusters as real types.

---

## 5. Documenting findings, failures and decisions

- **`research/README.md`**: one row per experiment with ID, track, tier, status (planned / running / supported / not supported / inconclusive / abandoned), one-line verdict and link. Plus the running count of comparisons.
- **`PLAN.md` per experiment, committed before the run**: question, hypothesis, data and filters, method, metrics, decision rule, what each outcome would change. Once the run starts it isn't edited; changes go in a "Deviations" section with the date and reason.
- **`RESULT.md` per experiment**: what ran, numbers with game counts and intervals, charts (aggregates only), verdict, and what it changes. **Null and failed results use the same format and are never deleted**; a failed experiment that kills an idea is a finding.
- **`docs/research/DECISIONS.md`**: one numbered entry per method decision (D-001, D-002, …) with date, decision, evidence (experiment IDs), alternatives considered, and when to revisit it.
- **`docs/research/FINDINGS.md`**: the running synthesis; it becomes the methodology write-up for the submission.
- **JetBrains log:** each `RESULT.md` ends with a line on how Junie / PyCharm were used, which feeds the tooling explanation and a possible `AI_SHOWCASE.md`.
- **License:** notebooks committed with outputs cleared; no row-level data in any `.md`; charts are aggregates only. Whether aggregate numbers and charts may be committed is still an open item in `CLAUDE.md`, so settle it before the first `RESULT.md` is committed.

---

## 6. Keeping it general across teams and leagues

- Everything is estimated on the pooled data, with league and season as covariates, and checked per league.
- No team-specific tuning. Cloud9 and at least one other team appear only as case studies chosen in advance, after the method is fixed.
- Ratings are compared within a league, never across (only LTA Cross-Conference links leagues).
- Every number the tool would show carries its support label (own history / mixed / mostly the pool).

---

## 7. Owner decisions (agreed 2026-12-26)

1. The branch setup: `v0` frozen with tag `v0-benchmark`, all research on `v0.1`, no sub-branches.
2. The per-league holdout (instead of one global "most recent period").
3. Tier 1 as the scope, with research ending around January 4.
4. Role inference (F2) as groundwork inside v0.1 even though it touches the table pipeline.
5. Aggregate results and charts may be committed (never rows, extracts or fitted models).

Logged as D-001 to D-005 in `DECISIONS.md`. Junie's first brief is `docs/research/BRIEF_F_GROUNDWORK.md`.
