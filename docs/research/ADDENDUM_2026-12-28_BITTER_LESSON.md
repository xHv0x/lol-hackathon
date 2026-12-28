# Addendum: human-informed vs. learned specifications (2026-12-28)

Status: **agreed by the owner on 2026-12-28, including Claude's feasibility adjustments (marked ⚠)** (`DECISIONS.md` D-015). Amends `PROPOSAL_2026-12-28.md` §4 for A2b, C0, B4 and B5; where they differ, this addendum wins. The sequence is unchanged (D-013), and so are the binding rules in `PROTOCOL.md`.

**Principle (owner, after discussing Sutton's *The Bitter Lesson*):** player, champion and composition remain dedicated modelling components. Their interactions should be learned from data, and the architecture itself is a hypothesis to be tested. The goal is a fair empirical comparison of human-informed hypotheses against learned relationships before committing to the engine's architecture.

**What "fair" has to mean at this sample size (Claude).** The Bitter Lesson concerns methods that keep improving as data and compute grow. Here the data is fixed and small: about 1,346 development games, and a median of 2–3 games per player-champion pair. A learned specification can therefore lose because the data is too thin to estimate it, not because the relationship is absent. So every comparison carries two labels:

- **Estimable or not:** C0 decides whether the specification can recover a planted signal of plausible size at this sample.
- **Better or not:** the out-of-fold comparison on real data.

A learned family that C0 shows cannot be estimated is reported as **not estimable here**, never as "no effect".

---

## 1. A2b: incremental information and the checkpoint

**Questions:**

1. How informative is each state variable on its own, given pregame context?
2. How much does it add beyond the gold difference?

**Ladder, at each checkpoint (10, 15, 20 minutes).** Every step is fitted on the same games, with a logistic model of the win, as-of context (A5 lineup rating per D-014, side, league-season) and chronological folds:

| Step | Model |
|---|---|
| S0 | Context only |
| S1r | Context + raw gold difference |
| S1q | Context + relative gold difference (difference / total gold) |
| S2-x | Context + chosen gold representation + one other variable x |
| S3 | Context + all variables, ridge-penalized (penalty chosen on tuning folds) |

**Candidates for x** (team-level, from `state_grid` and `objectives`):

- XP difference, towers, structures;
- kills, and deaths in the previous 3 minutes (flagged: kill totals disagree in 69 games; sensitivity check without them);
- dragons, grubs and heralds taken by t.

⚠ **Levels** are dropped: the tables have no level field, and level is a function of XP. ⚠ **Vision score** is dropped: its checkpoint values disagree in every game (`FINDINGS.md`).

**Comparable samples.** Every step uses the same games: all development games have the state at 10, 15 and 20 minutes, since no game ends before about 22 minutes.

**Metrics:**

- log loss (primary), Brier, calibration intercept and slope;
- paired series-bootstrap intervals for each step against the one below it;
- the gold slope per league-season, shared against partially pooled (see §4).

**Which choices are made where:**

- The tuning folds (blocks 3–5, all 2025) choose the gold representation, at most two additional variables and the ridge penalty.
- The confirmation folds (blocks 6–9) score those choices once, including 2026.
- Stability across seasons can be seen only on confirmation, because tuning is all 2025. Say so.

**The checkpoint is not chosen by predictive performance** (agreed: later checkpoints always predict better). ⚠ Proposed rule:

- **Minute 15 is fixed as the primary checkpoint by decision, not by selection.**
- Minutes 10 and 20 are reported alongside it as sensitivity: the information share relative to minute 20, and stability.
- Predictability from draft-time information is B4's question. Answering it in A2b would spend B4's test, so A2b doesn't. B4 reports G10 and G20 as secondary outcomes.
- Finished games: irrelevant at 10–20 minutes. Any checkpoint after 22 minutes would be conditional on the game still running, so it is out of scope as an "early-game" state.

---

## 2. Model families for B4 and B5

All families share the same folds, the same context controls and the same games. **Every outcome-dependent representation is built inside each block's training data only:** empirical champion profiles, learned embeddings, label-based composition scores' coefficients.

| Family | B4 / B5 specification | Estimator | Feasibility at this size |
|---|---|---|---|
| **F0 Context** | A5 rating, side, league-season (± game number) | Logistic / linear regression | Done (A5) |
| **F1 Human-informed** | Composition scores from the owner's labels (scaling, engage, hard CC; team-minus-opponent; H3 as engage × CC) | Unpenalized or lightly ridge-penalized regression: about 4–6 parameters | **Feasible.** The most powerful per parameter. |
| **F2 Learned main effects** | Champion effect per team (sum over the 5 picks, team minus opponent). Champion × role only for the 33 flex champions (D-011) | Ridge / hierarchical (Gaussian prior = partial pooling), penalty chosen on tuning folds | **Feasible**, heavily shrunk. ⚠ **Player main effects dropped:** player strength is already in the lineup rating, and a second player term would be collinear with it. ⚠ **Player-on-champion:** one pooled term, expected to shrink to near zero; secondary only |
| **F3 Learned interactions** | Same-team champion synergy and cross-team counters as a **rank-1 or rank-2 factorization** (each champion gets 1–2 latent numbers; a pair's effect is their product), on top of F2 | Penalized factorization model fitted with L-BFGS (numpy/scipy), rank and penalty chosen on tuning folds | **Borderline.** About 150–300 extra parameters; C0 decides. ⚠ **Player × champion interactions dropped:** about 3,700 pairs with a median of 2 games, not estimable. ⚠ **Free pairwise terms (11,000+ champion pairs) dropped**; low rank only |
| **F4 Hybrid** | Champion effect = label-based prediction + pooled residual: u_c = γ · labels_c + e_c, so the labels set each champion's prior mean and the data moves it. Plus F3 interactions if C0 supports them | Hierarchical ridge with a label-informed mean (equivalently, ridge on residuals after F1) | **Feasible.** The natural fair test: if the labels are right, F4 ≈ F1 with less shrinkage loss; if wrong, F4 ≈ F2 |

**B4 (exposure): early-game state distribution, location and dispersion.**

- **Location (mean G15):** all five families.
- **Dispersion (spread of G15):** ⚠ only F0 and F1, plus at most one learned low-dimensional score (the F2 champion effects projected to one number per team). Earlier sizing says a dispersion difference must be about 11% to be detectable even for a composition feature, so per-champion dispersion terms are out of reach. C0 confirms or relaxes this.
- **Metrics:** CRPS (primary), 80% interval coverage, R² of the location, all out of fold.

**B5 (recovery): conditional win curve given the state.**

- win ~ context + team strength × deficit + f(G15) + draft terms, where f is the shared curve (logistic, or a spline if A2b/A2a shows non-linearity).
- **Draft-dependent intercepts:** all families.
- **Draft-dependent slopes:** ⚠ F0 and F1, plus at most one learned slope index per draft (a rank-1 champion slope weight, heavily pooled). A free slope per champion doubles F2's parameters, and the data at a fixed deficit is thin (about 430 team-games behind by 2,000 or more).
- **Draft-dependent curve shapes:** ⚠ not estimated. One shared non-linear curve, shifted and tilted by the draft.
- **Report:** resilience at matched pregame win probability under π_ref (D-012), and the deficit-range summary (§4).

**Uncertainty:**

- prediction intervals from 200 series-bootstrap refits per family and block (⚠ fewer than the 2,000 used for metric differences, for run time);
- metric differences with the usual 2,000-resample paired series bootstrap;
- chronological stability: the metric per confirmation block and per season.

**Verdicts (pre-registered in each PLAN.md).** Comparisons that carry a verdict:

- each family vs. F0;
- F1 vs. F2 (human vs. learned main effects);
- F3 vs. F2 (do learned interactions add anything);
- F4 vs. the better of F1 and F2.

Everything else is descriptive with intervals.

---

## 3. C0: power check with three kinds of planted signal

Real development drafts, contexts, sparsity and series structure; **simulated outcomes only**, so no real outcome is used and nothing is spent. A series-level random effect reproduces within-series dependence.

| Family of truth | What is planted | Sizes (plus zero) |
|---|---|---|
| T1 Label-aligned | Effects that are linear in the owner's composition scores | Mean G15 shift 250 / 500 / 1,000 gold; dispersion 10% / 20%; recovery at a fixed deficit 5 / 10 points |
| T2 Champion-specific | Effects per champion, uncorrelated with the labels | Same sizes, spread across champions in proportion to their sampling |
| T3 Interaction | A small number of champion pairs (about 20 synergy and counter pairs) with effects absent from main effects | Pair effects giving 250 / 500 gold or 5 / 10 points for games containing the pair |

- Each scenario: 50 replications (⚠ chosen for run time, which gives detection rates to within about ±14 points at 95%; raise it to 100 or more if time allows).
- Each replication is fitted with F0–F4 on blocks 1–5 and scored on blocks 6–9: simulated outcomes, real structure.
- **Output per family and scenario:**
  - detection rate (interval excludes 0);
  - false-positive rate under the zeros;
  - gain in out-of-fold log loss / CRPS;
  - recovery of the planted ranking (correlation of estimated with true effects).
- **Decision rule:** a family goes into B4/B5 as a **verdict-carrying** comparison only if, at the middle effect size, its detection rate is at least 50% and its false-positive rate at most 10%. Otherwise it runs as descriptive and is labeled "not estimable here".
- ⚠ **Player-based truths are not simulated,** since the player families were dropped (§2).

**Implementation note:** F0–F4 are built once, in a shared module (`src/research/draft_models.py`), and used by C0, B4 and B5. This is the main time saver.

---

## 4. The open theoretical questions

- **League heterogeneity.** A2b and B5 compare a shared G15 slope against partially pooled league-season slopes, and check whether relative gold reduces the heterogeneity (an LCK vs. LEC gap of about 2× in 2025, A2a).
- **Team strength.** It is always in context. B5 adds rating × deficit: do stronger teams recover *more*, not just win more?
- **Recovery threshold.** Recovery is estimated over the supported range at 15 minutes (−1,500 to −3,000 gold, where both seasons have support). One threshold, k = −2,000 unless the owner changes it before B5, is used for the coach-facing summary.
- **2026 calibration and off-season decay.**
  - The rating stays as the control (D-014).
  - ⚠ Feasibility: the only off-season in the development data (2025 → 2026) sits inside block 7, which holds only 6 games of 2026. A decay rate can be learned from eligible training data **only when scoring block 9** (its training data includes block 8's 150 games of 2026), and only from LEC and the LCS teams that carried over from LTA.
  - So: a rolling decay, re-estimated where the training data contains the off-season, applies to block 9 only. A fixed conventional decay (0.5 toward the league mean) runs as a labeled sensitivity check on blocks 8–9.
  - Results are reported by season with intervals.

## 5. Time and risk

This adds work mainly to C0, B4 and B5. With the shared module the sequence stays: A2b (Dec 29), C0 (Dec 30–31), A6 (Jan 1–2, needs the labels), B4 (Jan 2–3), B5 (Jan 3–5). If it slips, cut in this order:

1. F3's rank 2 (keep rank 1);
2. the 200-refit prediction intervals (use the fold-to-fold spread);
3. F3 altogether in B4.

F0, F1, F2 and F4 are never cut.
