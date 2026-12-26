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
