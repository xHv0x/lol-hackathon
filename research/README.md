# Research experiments (v0.1)

The index of every experiment. Plan: `docs/research/RESEARCH_PLAN.md`. Rules: `docs/research/PROTOCOL.md`. Decisions: `docs/research/DECISIONS.md`. Findings: `docs/research/FINDINGS.md`.

## How an experiment works

1. Copy `_TEMPLATE/` to a new folder named `<ID>_<short_name>` (for example `A2_g15_anchor`).
2. Fill in `PLAN.md` and **commit it before running anything**. After that, changes go only in its "Deviations" section.
3. Put the code (`run.py` or a notebook) in the same folder; shared code goes in `src/research/`. Outputs go to `derived/research/<ID>/` (git-ignored).
4. Write `RESULT.md`, update the row below, add any finding to `FINDINGS.md` and any method decision to `DECISIONS.md`.
5. Clear notebook outputs, check `git diff --cached --name-only`, then commit.

Failed and null experiments keep their folder and row. Nothing is deleted.

**Status values:** planned · running · supported · not supported · inconclusive · abandoned (with reason). Groundwork items use done.

## Index

| ID | Track | Tier | Title | Status | Verdict (one line) |
|---|---|---|---|---|---|
| F1 | Groundwork | 1 | Vault and folds | planned | |
| F2 | Groundwork | 1 | Realized-role inference | planned | |
| F3 | Groundwork | 1 | Clock-regression triage | planned | |
| F4 | Groundwork | 1 | Evaluation harness and benchmarks | planned | |
| A1 | EDA | 1 | Sample support | planned | |
| A2 | EDA | 1 | G15 as anchor | planned | |
| A3 | EDA | 1 | Early-game indicator scorecard | planned | |
| A4 | EDA | 2 | Lead dynamics | planned | |
| A5 | EDA | 1 | Team strength and selection | planned | |
| A6 | EDA | 1 | Split-half reliability of champion effects | planned | |
| A7 | EDA | 2 | Objective dependence given G15 | planned | |
| A8 | EDA | 2 | Meta drift | planned | |
| A9 | EDA | 3 | Fearless series patterns | planned | |
| B1 | Models | 1 | How much the draft explains (ladder) | planned | |
| B2 | Models | 1 | Champion estimator comparison | planned | |
| B3 | Models | 2 | Nonlinearity and interaction probe | planned | |
| B4 | Models | 1 | Draft → early game (exposure go/no-go) | planned | |
| B5 | Models | 1 | Draft-dependent recovery slope (recovery go/no-go) | planned | |
| B6 | Models | 2 | Champion signatures | planned | |
| B7 | Models | 3 | Draft policy model | planned | |
| C0 | Risk | 1 | Power check by simulation | planned | |
| C1 | Risk | 1 | Combined early-state index | planned | |
| C2 | Risk | 1 | Exposure: mean vs. spread | planned | |
| C3 | Risk | 1 | Recovery at fixed deficits, confounding | planned | |
| C4 | Risk | 2 | Alternative scenario-dependence measures | planned | |
| C5 | Risk | 1 | Coherence of the decomposition | planned | |
| C6 | Risk | 2 | Robustness of risk rankings | planned | |

## Comparisons made so far

Running count of model comparisons scored on development folds (`PROTOCOL.md` §8): **0**.
