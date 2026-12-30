# Decision log

One entry per method or setup decision. Entries are never edited after the fact; a later entry can replace an earlier one ("Replaces D-00x"). Format:

```
## D-000. Title
- Date:
- Decision:
- Evidence: experiment IDs, or "owner choice"
- Alternatives considered:
- Revisit if:
```

---

## D-001. v0 frozen; research on its own branch
- Date: 2026-12-26
- Decision: `v0` stays as the working prototype and benchmark, labeled with the tag `v0-benchmark` (commit 3036e21). All research happens on branch `v0.1`, created from `v0`. No sub-branches per experiment; one folder per experiment under `research/`.
- Evidence: owner choice.
- Alternatives considered: one branch per experiment (harder to follow for little gain).
- Revisit if: a pipeline change is risky enough to need isolation.

## D-002. Holdout and folds per league group
- Date: 2026-12-26
- Decision: the evaluation protocol in `PROTOCOL.md`, with a vault made of the last ~20% of each league group's games and rolling-origin development folds split into tuning and confirmation halves.
- Evidence: coverage check on 2026-12-26: LCK and LTA end in 2025, LCS exists only in 2026, LEC spans both. One global "most recent" holdout would test mostly LCS and LEC 2026 and mix league, season and rule changes.
- Alternatives considered: global most-recent holdout; leave-one-league-out (not temporal).
- Revisit if: F1 shows a group's vault is too small to say anything (fewer than about 40 draft-eligible games).

## D-003. Scope: Tier 1, research ends around January 4
- Date: 2026-12-26
- Decision: run the Tier 1 experiments in `RESEARCH_PLAN.md` §2. Tier 2 only if Tier 1 is on time; Tier 3 parked. Research ends around 2027-01-04, leaving a week for the engine, board, write-up and video before the January 12 deadline.
- Evidence: owner choice; time left.
- Revisit if: groundwork (F1–F4) isn't finished by 2026-12-29.

## D-004. Role inference is part of v0.1
- Date: 2026-12-26
- Decision: realized-role inference (F2) is done in v0.1 and may change the table pipeline (`src/build_tables.py`). Plausible roles at the pick come later and only if time allows.
- Evidence: every role field in the Stage 0 tables is empty (checked 2026-12-26).
- Revisit if: F2 shows champion-level analysis loses little (most champions play one role).

## D-005. Aggregate results may be committed
- Date: 2026-12-26
- Decision: aggregate counts, rates, model estimates and aggregate charts may be committed (in `RESULT.md`, `FINDINGS.md`, `docs/DATA.md`). Rows, extracts, split ID lists, caches and fitted models may not. This follows the data repo's README, which allows aggregate results and charts in the project repo.
- Evidence: owner choice, 2026-12-26.
- Still open: whether a **public website** may show statistics from the data (ask the organizers first; see `CLAUDE.md`).

## D-006. G15 is the reference point, not the settled risk indicator
- Date: 2026-12-26
- Decision: gold difference at 15 minutes is the first scenario variable. Experiments A3 and C1 test alternatives (other horizons, gold share, XP, towers, a combined state index), and G15 stays unless one clearly does better on predicting the win, being predictable from the draft, and being more than team strength.
- Evidence: owner choice.
- Revisit if: A3 or C1 finds a better indicator.

## D-007. Protocol additions: level of observation, vault rule for exploration, owner-driven notebooks
- Date: 2026-12-26
- Decision: (1) every result states whether it counts games, teams or picks, with its denominator, and intervals resample games or series, never rows (`PROTOCOL.md` §1a). (2) Exploration may look at vault games only in views with no outcome; anything involving an outcome excludes them, through an `INCLUDE_VAULT = False` parameter (`PROTOCOL.md` §3). (3) Track A starts with A0, a data-overview notebook the owner runs and explores interactively in PyCharm; exploration notebooks follow the conventions in `research/README.md`. (4) Table keys and joins are checked for duplicates in F1, before anything depends on them.
- Evidence: owner's Track A prompt, 2026-12-26. v0 counted each pick as an independent row, which overstates the sample tenfold for intervals; the original protocol didn't stop exploration from looking at vault outcomes.
- Alternatives considered: locking the vault before any exploration at all (also hides harmless coverage views).
- Revisit if: never for (1) and (2); (3) and (4) are process choices.

## D-008. Keep the vault rule despite the small LCS vault
- Date: 2026-12-26
- Decision: keep the 20% vault rule unchanged. The LCS vault has 43 games, of which 32 have a usable draft (below D-002's 40-game threshold). Per-league vault results are a rough guide; the pooled vault result (321 draft games) is the real test. The LCS shortfall goes into F3: 22 of LCS 2026's 25 unusable drafts fail on unresolved draft undo events, so fixing that may bring the LCS vault to about 40 without changing the rule.
- Evidence: F1 (`research/F1_vault_and_folds/RESULT.md`); Claude's check of draft eligibility by league group, 2026-12-26 (LCS 2026 loses 11.8% of games, other groups 1.7–4.5%).
- Alternatives considered: enlarge the LCS vault (takes games from LCS's only non-vault data); define the 20% on the Draft universe.
- Revisit if: F3 can't fix the LCS undo problem and a per-league vault result matters for a decision.
- Also noted: all tuning folds are 2025 games; non-vault 2026 games are only in confirmation folds. Results should say so.

## D-009. G15 keeps the current rule; flagged games stay in
- Date: 2026-12-26
- Decision: Option 1 from F3 Part A. All 382 clock-regression games stay in, with their flag; G15 keeps the current rule. The protocol's "report G15 with and without flagged games" stays as a sensitivity check, not a requirement for every table.
- Evidence: F3. On all 270 non-vault flagged games the current and alternative rules give identical G15 (max difference 0 gold); only 4 games have a jump near minutes 13–17. Dropping all flagged games would remove 43–47% of LCS and LEC 2026.
- Alternatives considered: drop the 4 games near minute 15; switch to the raw-clock rule; drop all flagged games.
- Revisit if: a later horizon (G20 or beyond) turns out to depend on the rule.

## D-010. Fix draft undos and clock spikes in the table pipeline
- Date: 2026-12-26
- Decision: change `src/build_tables.py` in one go: (1) the draft-undo fix from F3 Part B (`prepare_session_proposed`); (2) treat a clock jump of more than one hour as a glitch to skip, not as a new high-water mark. Then rebuild the tables once, update F1's Draft-universe counts and re-run F4. Brief: `BRIEF_F_GROUNDWORK.md`, section F3-fix.
- Evidence: F3 Part B: the fix resolves 52/52 affected games into legal drafts matching the played rosters (Draft universe 1,628 → 1,680; LCS vault 32 → 43, which settles D-008's concern). Claude's check, 2026-12-26: in 83 games an end-of-game clock spike freezes everything after it: 1,602 objective events have an `effective_clock_seconds` past the game's end, and 73% of minute-30 gold readings in those games are more than 60 s stale (0% in other games). G15 and early first objectives are unaffected.
- Alternatives considered: bundle with F2's rebuild (rejected: F2 should build on fixed tables, and separate changes are easier to check).
- Revisit if: the regression checks in the brief show any change to games that were already fine.

## D-011. Roles: champion level first, role terms only for flex champions
- Date: 2026-12-27
- Decision: answers D-004. Roles inferred in F2 are written into the Stage 0 tables (`participants.realized_role`, picks in `draft_actions`, `blue_lane_swap` / `red_lane_swap` in `games`). Tier 1 experiments work at the champion level; role-specific terms are added later, and only for the 33 champions that genuinely play more than one role. Realized roles and `lane_swap` are in-game information: never draft-time features.
- Evidence: F2 (`research/F2_roles/RESULT.md`); Claude's checks of the rebuilt tables, 2026-12-27 (roles identical to the verified F2 output; vault and folds unchanged; game counts and G15 unchanged; 79 tests pass). Flex champions: 15.3% of picks, about 4–5% of picks off-role.
- Alternatives considered: role-specific terms for every champion from the start (more parameters than the sample supports).
- Revisit if: a model's errors concentrate on flex picks.

## D-012. Risk objective: downside resilience, engine separate from decisions
- Date: 2026-12-28
- Decision: the primary risk objective is downside resilience (less vulnerability to adverse early-game states), with overall scenario volatility as the fallback. The decomposition is conditioned on pregame context: p(D, C) = Σ_s π_s(D, C) q_s(D, C). Downside measures (lower-tail conditional win probability, semideviation and expected shortfall of q_S) are all computed from one fitted model and reported side by side, only within the G15 range with support. Downside is reported under the draft's own predicted state distribution (exposure and recovery together) and under a common reference distribution π_ref (recovery alone); π_ref is the as-of training distribution of G15 for the same league-season unless changed before B5. The statistical engine stays separate from the decision layer: risk appetite is a weight applied to engine outputs, with resilience as the default, and no retraining. No assumption that strong teams should prefer risk; team- and player-composition fit is a pooled term allowed to stay at zero. Every write-up distinguishes predictive association from causal draft effect.
- Evidence: owner's review with a second AI, 2026-12-28; Claude's sizing (`PROPOSAL_2026-12-28.md` §1).
- Alternatives considered: symmetric volatility as the primary measure; separate estimators for each downside measure (rejected: no more reliable than the shared parameters).
- Revisit if: downside measures prove unstable across folds, then fall back to volatility.

## D-013. Revised Track A sequence, scope cuts and champion labels
- Date: 2026-12-28
- Decision: sequence A5 (context baseline) → A2a (descriptive early-game dynamics, owner notebook) → X (time-boxed open exploration, exploratory label) → A2b (pre-registered information scorecard of early-state variables at 10/15/20 min, no composite index yet) → C0 (power check on the real draft and context structure, zero and planted effects, per-champion vs composition score) → A6 (disjoint-half and chronological stability, context controlled) → B4 → B5 (intercept, slope and, only if A2 shows non-linearity, curve shape; resilience at matched pregame p). Owner game hypotheses become composition scores from owner labels fixed before outcomes are seen, plus fold-internal empirical profiles. Primary tests H1 (scaling → exposure) and H2 (engage → recovery). Cut to Tier 2: per-player deficit spread and jungler-laner dependence (needs a player-minute table), matchup/patch/pair suitability. Target: B5 by 2027-01-04/05, build from 2027-01-06.
- Evidence: Claude's sizing at ~1,346 development games: detectable G15 mean shift ≈ 330 gold (half/half composition feature) vs ≈ 830 (one champion, 50 games); dispersion ≈ 11%; recovery at a fixed deficit ≈ 8–12 points (3 points not detectable). C0 replaces these estimates.
- Alternatives considered: owner's provisional order A2 → A5 → … (changed: team strength confounds every conditional curve, and A5 is quick); keeping the original parallel A2/A5/A6/C0.
- Revisit if: C0 shows composition scores are also undetectable, or the calendar slips past 2027-01-05.

## D-014. Use the A5 lineup rating as a control, as it is
- Date: 2026-12-28
- Decision: A5's verdict stays **inconclusive** under the pre-registered rule. Later experiments use the M4 lineup-Elo rating difference (K = 24, r = 0, frozen on tuning) from `derived/research/A5/ratings_asof.parquet` as the pregame context control. Each later model re-estimates the rating's coefficient on its own training games. Every later result is reported separately for 2025 and 2026. An off-season regression (for example 0.5 toward the league mean) may be run only as a labeled sensitivity check: it was suggested after the 2026 overconfidence was seen, so confirmation folds can't credit it.
- Evidence: A5 (`research/A5_context_baseline/RESULT.md`). Confirmation, 580 games: log loss 0.6426 vs. 0.6931 for 50%, gain −0.0506 [−0.0892, −0.0131]; calibration slope 0.76 overall, 0.93 in 2025, 0.59 in 2026. Claude's independent team-Elo recomputation matched Junie's M3 log loss (0.5972 tuning, 0.6504 confirmation).
- Alternatives considered: tuning an off-season regression on 2026 confirmation games (rejected: spends the confirmation set); a fixed conventional off-season regression as the main version (kept only as a sensitivity check).
- Revisit if: a later experiment's conclusion differs between 2025 and 2026 in a way the rating's miscalibration could explain.

## D-015. Human-informed vs. learned specifications, compared fairly
- Date: 2026-12-28
- Decision: adopt `ADDENDUM_2026-12-28_BITTER_LESSON.md`. Player, champion and composition stay dedicated components; their interactions are learned, and the architecture is a hypothesis.
  - **A2b:** a ladder at 10/15/20 min (context; + raw or relative gold; + each other variable; + all, ridge). Minute 15 is primary by decision, not by selection.
  - **B4 and B5** compare five families on identical folds: F0 context, F1 owner labels, F2 pooled champion main effects (champion × role for flex champions only), F3 low-rank champion interactions (rank 1–2), F4 hybrid (label-informed prior mean plus pooled residual). Every outcome-dependent representation is built inside training data.
  - **C0** plants label-aligned, champion-specific and interaction truths (plus zeros) on the real draft structure with simulated outcomes. A family carries a verdict only if it detects the middle effect at least 50% of the time with at most 10% false positives; otherwise it is "not estimable here", never "no effect".
  - **Simplifications accepted by the owner:**
    - no player main effects (already in the lineup rating) and no player × champion interactions;
    - interactions in low-rank form only;
    - draft-dependent dispersion and slopes only through labels plus one learned score, and no draft-specific curve shapes;
    - minute 15 fixed as primary;
    - learned off-season decay only where the training data contains the off-season (block 9), with a fixed decay as a sensitivity check;
    - levels and vision score dropped from A2b.
  - **Also:** recovery is estimated over −1,500 to −3,000 gold, with k = −2,000 for coach summaries; rating × deficit enters B5; shared vs. partially pooled league-season slopes are tested in A2b and B5.
- Evidence: the owner's review with a second AI (Sutton, *The Bitter Lesson*); Claude's feasibility review in the addendum; A2a's support counts; block dates (block 7 holds only 6 games of 2026).
- Alternatives considered: free pairwise and player × champion terms (not estimable at a median of 2 games per pair); choosing the checkpoint by predictive performance (biased toward later minutes).
- Revisit if: C0 shows a dropped specification would be estimable, or time runs short (cut order in addendum §5).

## D-016. Raw G15 with one shared slope for B4 and B5; dragons parked
- Date: 2026-12-29
- Decision: B4 and B5 use **raw gold difference at minute 15** (G15) as the early-game state, with **one shared win slope** across league-seasons; no composite early-state index. Minutes 10 and 20 stay as sensitivity checks (D-015). League-season slopes are reported only as a sensitivity check in B5, not as the main specification. Dragons are parked as a minute-20 / Tier-2 idea (A7, C1), not added to B4 or B5. Kills stay out of state models.
- Evidence: A2b (`research/A2b_state_scorecard/RESULT.md`), confirmation at minute 15, 588 games / 258 series: C1 supported (+0.1185 [+0.0839, +0.1522], slope 0.964); C2 (+dragons+XP), C3 (ridge, all variables) and C4 (pooled league-season slopes) not supported; raw ≈ relative gold in both seasons. Claude's independent recomputation of S0, S1 and S1+dragons matched to four decimals.
- Alternatives considered: relative gold (tied on tuning, tied on confirmation; raw is easier to explain to coaches); S1 + dragons + XP (selected on tuning, failed confirmation); partially pooled slopes (worse out of fold).
- Revisit if: B5's residuals show a league-season pattern in the slope, or a Tier-2 experiment moves the checkpoint to minute 20.

## D-017. Champion labels frozen
- Date: 2026-12-29
- Decision: the owner's champion labels (`derived/research/labels/champion_labels.csv`, local only) are frozen as of 2026-12-29. SHA-256 `2403f849ab978611df9b0196f2109ad475662514af4b4c81b5a18c198117ee38`. Any later change goes here with its reason, and every test that used these labels is reported both ways (`LABELING_GUIDE.md`). The label columns are headed `scaling ( 1 / 2 / 3)`, `engage (0 / 1 / 2)` and `hard_cc (0 / 1 / 2)`; code maps them by prefix and never edits the file.
- Evidence: Claude's check, 2026-12-29: 154 of 154 champions labeled, all values allowed, notes on every row; every champion picked in the data is in the sheet. Champion counts: scaling 23 / 82 / 49 (1 / 2 / 3), engage 42 / 64 / 48, hard_cc 46 / 61 / 47. Over 1,330 development drafts (2,660 team-games), team-average SDs are 0.24 (scaling), 0.30 (engage), 0.27 (hard_cc); 78% of team-games have average scaling between 1.8 and 2.2. Team-level correlations: engage–hard_cc 0.39, scaling–engage −0.11.
- Alternatives considered: none.
- Revisit if: a label error is found before any label-based result is seen.

## D-018. What C0 allows in B4 and B5; H2 as one pre-registered coefficient
- Date: 2026-12-30
- Status: agreed by the owner on 2026-12-30, including fitting the H2 coefficient on all development games.
- Decision: following C0's decision rule:
  - **B4, location of G15:** F1 (labels) and F4 (hybrid) carry verdicts against F0. F2 (champion main effects) runs as descriptive, "not estimable here". F1 vs. F2 can carry a verdict only in F1's direction: if F2 wins, that is descriptive.
  - **B4, spread of G15:** descriptive only, for every family.
  - **F3 (low-rank interactions):** dropped from B4 and B5. Its fitted interactions shrink to almost exactly F2 in every replication.
  - **B5, recovery:** out-of-fold log-loss comparisons between families are descriptive. **H2 is tested as one pre-registered coefficient:** the engage tilt (team-average engage × own deficit) in a focused logistic model of the win on context, the shared G15 slope (D-016), the engage difference and the engage tilt. Fitted once on all development games (no tuning parameter, vault closed), with a 95% series-clustered interval; supported if the interval excludes 0 on the positive side. Reported by season. H3 (engage × hard CC) is tested the same way as a secondary coefficient.
- Evidence: C0 (`research/C0_power_check/RESULT.md`), simulated outcomes on 1,330 real development drafts. At the decision sizes: F1 detects a 500-gold location effect in 74% of 50 replications, F4 68%, F2 38% (98% at 1,000 gold); F3 beats F2 in 6–12% (its predictions differ from F2's by about 0.00001). No family detects a 15% spread effect in 50% of replications (F1 44%). For a 7.5-point recovery effect, out-of-fold log loss detects 2–10%, while F1's engage-tilt coefficient detects 54% (92% at 10 points) with 2% false positives in 100 no-effect replications. C0 measured that power inside the 8-parameter F1 model, so the focused model's power is at least as high. Claude's recount of the per-replication results matched.
- Alternatives considered: keeping out-of-fold log loss as B5's only test (cannot detect a recovery effect of plausible size here); keeping F3 as descriptive (adds run time and no information).
- Revisit if: B4/B5 bring more training data, or a Tier-2 experiment needs interactions.

## D-019. Claude writes the code from C0 onward; the owner runs it in PyCharm
- Date: 2026-12-30
- Decision: Junie's JetBrains AI credits ran out during C0 (both the AI Pro and AI Ultimate licenses, 2026-12-30), and the owner will not top up. From now on Claude writes the project code as well as the briefs, plans and checks. The owner runs the code in PyCharm (notebooks in PyCharm's Jupyter, tests and runners from PyCharm), so the work stays in a JetBrains IDE, which satisfies the hackathon's tool requirement. All other rules are unchanged: pre-registered `PLAN.md` before any run, vault closed, logic in tested `src/research/*.py`, aggregates only, commits checked file by file, no push without the owner's word. The submission's tooling explanation and any AI-workflow story say plainly that Junie built the groundwork through C0 and Claude wrote the code after it. If JetBrains AI credits return, Junie can take tasks again.
- Evidence: the owner's account screen, 2026-12-30: both licenses (valid through 2027-02-09) out of credits; no known reset date.
- Alternatives considered: buying credits (rejected by the owner); waiting for a reset (unknown date, deadline 2027-01-12).
- Revisit if: credits come back.

## D-020. Judge access: a hosted demo that holds only aggregates, plus a local build
- Date: 2026-12-30
- Decision: the working project is a hosted demo link for judges, backed by a local build as fallback.
  - The hosted app holds only **aggregate outputs**: fitted coefficients, champion and composition summaries, label scores, and the few names needed to use the board (champions, teams, players: the "small excerpts reasonably necessary to demonstrate"). It never holds the GRID files, the `derived/` tables or anything from which rows could be rebuilt.
  - The link is shared with judges and organizers only (unlisted, not advertised), and taken down after judging. The fitted model is not used after the Hackathon Period.
  - The local build reads the data from the judge's own clone of the GRID repository (`STL_DATA_DIR`), with one setup command.
- Evidence: the data `LICENSE.md`. "Data" covers derived datasets only where they "still contain or allow reconstruction" of the content. §(b) allows showing "results, statistics, charts and other outputs derived from the Data" to judges and organizers. §(a) forbids making the Data or derivatives available to third parties, which rules out hosting the tables. §(d) forbids models made available outside the Project or used after the Hackathon Period. The data README says judges get the data from the GRID repository. The category brief (owner, 2026-12-30) expects apps "powered by Official Esports Data from GRID", including a live predicted win rate.
- Alternatives considered: asking the organizers first (not needed given the license text; still possible if a doubt comes up); local build only (safe but harder for judges).
- Revisit if: the organizers say otherwise, or the hosting service's terms would give it rights over uploaded content.

## D-021. The board shows every estimate with a range and an evidence tag
- Date: 2026-12-30
- Refined by D-023: the tag is derived from three recorded dimensions (estimability, inferential evidence, predictive value).
- Decision: every number on the draft board carries a range and one of three tags, taken from the research verdicts: **confirmed** (supported on confirmation folds or the vault), **suggestive** (an effect in the expected direction that didn't clear the bar), **not detected** (no evidence, or "not estimable here"). Nothing is hidden because it failed a test; it is labeled. A null B4 or B5 therefore changes tags, not the build.
- Evidence: owner's choice, 2026-12-30. Fits the project's "uncertainty about p" principle (`CLAUDE.md`) and D-012's separation of engine and decision layer.
- Alternatives considered: hiding unconfirmed components (simpler, but could leave only team strength on screen).
- Revisit if: coaches or testers find the tags confusing.

## D-022. B4 adds a focused H1 coefficient test on confirmation games
- Date: 2026-12-30
- Decision: alongside D-018's out-of-fold family comparisons, B4 pre-registers **B4-H1**: in a linear model of G15 on intercept, lineup rating and the team-average scaling difference, fitted on **confirmation blocks 6–9 only** (580 games), the scaling coefficient's 95% series-bootstrap interval must lie entirely below 0. Inconclusive if the point estimate is negative but the interval reaches 0. Agreed by the owner with the B4 plan, 2026-12-30.
- Evidence: C0 (a focused coefficient has far more power than a whole-family CRPS comparison; D-018 chose that route for H2); A6 (a scaling coefficient of −917 gold per label point on blocks 1–5, which is why blocks 1–5 are excluded from this test).
- Alternatives considered: the CRPS comparisons only (about 30% power at A6's effect size); fitting on all development games (would reuse the games A6 already looked at).
- Revisit if: never for B4; B5's H2 keeps D-018's all-development fit, since no analysis has looked at the engage tilt.

## D-023. Theory review after B4: trade-off analysis, pricing rule, three evidence dimensions
- Date: 2026-12-30
- Decision: adopt `ADDENDUM_2026-12-30_THEORY_REVIEW.md`.
  - **After B5** (whose pre-registered specification and rule stay unchanged), an exploratory follow-up: the scaling exposure–recovery trade-off (exposure, conditional win, net effect by behind / even / ahead state, scaling and engage jointly), plus B5 diagnostics (symmetry on real data, common support, extrapolation flags, effect sizes read against C0's power).
  - **Engine:** the scaling effect enters only through the G15 distribution and the integration of conditional win probabilities, never as a separate win penalty. Shared, draft-independent G15 spread, with a sensitivity check for undetectable draft-dependent spreads (±10–15% per SD) on the frontier and the pick rankings.
  - **Evidence:** each estimate records estimability (C0), inferential evidence (pre-registered tests) and predictive value (rolling-origin comparisons) separately. The board's single tag is derived from them, with the three shown on request. Estimation uncertainty is shown apart from game uncertainty. Shuffled-draft controls count as supporting evidence only. This refines D-021.
  - **Time weighting** (equal, decay, season, patch) is a Tier-2 research item, chosen only from earlier observations; no extra weight on 2026 now.
- Evidence: the owner's theory-AI review of the third progress update, 2026-12-30; Claude's feasibility notes (the follow-up is about half a day; the sensitivity check is engine arithmetic on fitted pieces).
- Alternatives considered: folding the trade-off into B5 (rejected: B5 is pre-registered and must run as committed); a single evidence tag without dimensions (D-021 as first written).
- Revisit if: the follow-up shows the joint model is too thin to estimate (then report "not estimable here").
