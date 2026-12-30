# Research experiments (v0.1)

The index of every experiment. Plan: `docs/research/RESEARCH_PLAN.md`. Rules: `docs/research/PROTOCOL.md`. Decisions: `docs/research/DECISIONS.md`. Findings: `docs/research/FINDINGS.md`.

## How an experiment works

1. Copy `_TEMPLATE/` to a new folder named `<ID>_<short_name>` (for example `A2_g15_anchor`).
2. Fill in `PLAN.md` and **commit it before running anything**. After that, changes go only in its "Deviations" section.
3. Put the logic in tested functions in `src/research/` (notebooks can import `.py` files, and `pytest` needs them). Put the **runner** in the experiment folder: **a notebook** whenever the owner needs to look at results or make a choice (all of Track A, F2, F3, and the B and C results); a plain `run.py` only for behind-the-scenes steps (like F1, F4). Outputs go to `derived/research/<ID>/` (git-ignored).
4. Write `RESULT.md`, update the row below, add any finding to `FINDINGS.md` and any method decision to `DECISIONS.md`.
5. Clear notebook outputs, check `git diff --cached --name-only`, then commit.

Failed and null experiments keep their folder and row. Nothing is deleted.

## Exploration notebooks (owner-driven)

Track A notebooks are for the owner to run and explore interactively in PyCharm, not only to produce results. They live in `notebooks/`, numbered by experiment (`A0_data_overview.ipynb`, `A2_g15_anchor.ipynb`, …), and follow these conventions:

- **A parameters cell at the top**: universe (State / Draft), `INCLUDE_VAULT = False`, league groups, seasons, minimum support, horizon (minute), and whether to include flagged-clock games. Every later cell reads these, so changing one value and re-running updates everything.
- **Small cells, each runnable on its own** after the setup cells: one question per cell, preceded by a Markdown cell saying what it measures and why it matters for the project.
- **Every table and chart shows its level (game / team / pick), its count and its denominator** (`PROTOCOL.md` §1a), and whether vault games are in.
- **No raw rows.** Show structure with column types, null counts and key checks, never `head()` or `sample()` of real data. Aggregates only.
- **Readable output**: rounded numbers, labelled axes, counts on bars, intervals where there's an outcome.
- Shared loading and plotting helpers go in `src/research/`, not copied between notebooks.
- Outputs are cleared before commit. Findings go in the experiment's `RESULT.md`, not left only in the notebook.
- The owner discusses the findings before the next notebook is started.

**Status values:** planned · running · supported · not supported · inconclusive · abandoned (with reason). Groundwork items use done.

## Index

| ID | Track | Tier | Title | Status | Verdict (one line) |
|---|---|---|---|---|---|
| F0 | Groundwork | 1 | Environment check | done | `.venv` (Python 3.13.5) + seaborn/scipy/statsmodels/scikit-learn pinned in `requirements.txt`; PyCharm notebook kernel verified. |
| F1 | Groundwork | 1 | Vault and folds | done | Keys clean (0 dups/orphans); 1,697 State / 1,680 Draft assigned (9 blocks + 4-group vault, unchanged after F3-fix); all 4 groups ≥ 40 Draft vault games (LCS = 43). |
| F2 | Groundwork | 1 | Realized-role inference | done | 100.0% (1,680/1,680) Draft games all-10 confident (≥0.65); 21/21 well-known pros & 0.00% LCK 2025 single-role TOP/BOT cross-lane error; 33/154 meaningful flex champs (15.3% of picks); wired into `build_tables.py` and `derived/` rebuilt (F1 unchanged, 79/79 tests pass). |
| F3 | Groundwork | 1 | Feed problems: clock regressions, unresolved draft undos | done | D-009 & D-010 applied: G15 rule kept; draft-undo + >1h clock-spike fixes in `build_tables.py` pass all 5 pre-rebuild checks; Draft 1,628→1,680 (LCS vault 32→43), spike past-end objectives 1,602→0, min-30 staleness >60s 73.2%→0.0%. |
| F4 | Groundwork | 1 | Evaluation harness and benchmarks | done | `metrics.py`, `asof.py`, `benchmarks.py` + 34 tests pass; post-F3-fix v0 log loss 0.6850 (tuning, n=447) / 0.6947 (confirmation, n=580), diff vs. blue-side rate -0.0027 [-0.0099, +0.0047]. |
| A0 | EDA | 1 | Data overview notebook (owner-driven) | done (owner reviewed 2026-12-28: coherent, no surprises) | `notebooks/A0_data_overview.ipynb`; data dictionary `docs/research/TABLES.md`; tables clean, counts match; generic dragon rows duplicate specific ones |
| X1 | Exploratory | 1 | Scaling and engage across game states (D-023) | done (exploratory, no verdicts) | All 1,330 dev games, 0 vault; code by Claude, run by the owner. Scaling +1 SD: −181 g at 15, exposure −2.1 pts, conditional +2.7, net +0.6 [−1.5, +2.6] (direct model +0.6). Engage +1 SD: no gold shift, net +2.5 [+0.4, +4.5] (direct +2.5). No behind/ahead tilts. 21/27 support cells < 20 in the recovery range. |
| A1 | EDA | 1 | Sample support | planned | |
| A2a | EDA | 1 | Early-game dynamics notebook (descriptive) | done | `research/A2a_early_game/A2a_early_game.ipynb` + `early_game.py` (8 tests); 1,346 dev games (blocks 1–9, no outcomes) & 758 outcome games (blocks 1–5 only, vault/confirmation unseen); 2026 tempo +6.8% at min 15, M4 control attenuates gold slope by only −2% to −6%, G15 bands of ≥30 team-games down to −4,000g in 2025 and −2,500g in 2026 (2026 thins below −3,000g). Owner reviewed 2026-12-28. |
| A2b | EDA | 1 | Early-state information scorecard | supported (C1); not supported (C2–C4) | Min-15 tuning (n=451) froze `g*=gold_raw`, `S2*=+dragons+xp`, `λ_S3=3`, `λ_H=10`. Confirmation (n=588, 258 series, 0 vault): **C1 supported** (`S1 vs S0` +0.1185 [+0.0839, +0.1522], slope 0.964; 2025 1.048 / 2026 0.882); **C2** (`S2*` +0.0128 [-0.0051, +0.0300]), **C3** (`S3` +0.0090 [-0.0095, +0.0261]), **C4** (`H` -0.0024 [-0.0063, +0.0015]) all **not supported**. Info share: 30.4% (m10), 60.1% (m15). Rel gold neither beats raw in 2026 nor reduces `H` slope spread (`SD 0.157` vs `0.154`). |
| A3 | EDA | 1 | Early-game indicator scorecard | planned | |
| A4 | EDA | 2 | Lead dynamics | planned | |
| A5 | EDA | 1 | Team strength and selection | inconclusive | Best on tuning: M4 Lineup Elo (`K*=24, r*=0`, tuning LL 0.5962, n=447). Confirmation (n=580 Draft, 258 series): LL 0.6426, gain vs. M0 -0.0506 [-0.0892, -0.0131], 68.6% outside 40–60%, but cal. slope 0.7629 (<0.80 due to 2025→2026 `r*=0` overconfidence: 2025 slope 0.9312 vs. 2026 slope 0.5892). |
| A6 | EDA | 1 | Split-half reliability of champion effects | done (descriptive) | Blocks 1–5 only (750 games, 0 vault, 0 b6–9 outcomes); code by Claude (D-019), run by the owner in PyCharm. Champion split-half r: G15 0.21, win 0.19 (reliability ≈ 0.33, interval to 0; implied ≈ 380 g/SD). No detectable drift within 2025. Composition: scaling → G15 −917 g per label point [−1,350, −483], stable across halves; nothing on the win; engage/hard CC nothing. |
| A7 | EDA | 2 | Objective dependence given G15 | planned | |
| A8 | EDA | 2 | Meta drift | planned | |
| A9 | EDA | 3 | Fearless series patterns | planned | |
| B1 | Models | 1 | How much the draft explains (ladder) | planned | |
| B2 | Models | 1 | Champion estimator comparison | planned | |
| B3 | Models | 2 | Nonlinearity and interaction probe | planned | |
| B4 | Models | 1 | Draft → early game (exposure go/no-go) | supported (B4-H1); inconclusive (B4-1, B4-2); not supported (B4-3) | Confirmation 580 games / 258 series, 0 vault; code by Claude (D-019), run by the owner. **B4-H1:** scaling −509 g per label point [−961, −55] (−173 g per SD). B4-1 F1 vs F0 CRPS +2.7 [−9.8, +15.0]; B4-2 F4 vs F0 +5.0 [−10.0, +19.6]; B4-3 F1 vs F2 −2.3 (descriptive). R² F0 0.046 → F4 0.056; real gains beat all 10 shuffles; spread nothing; gains in 2026 and at min 10. |
| B5 | Models | 1 | Draft-dependent recovery slope (recovery go/no-go) | not supported (B5-H2, B5-H3) | 1,330 dev games / 615 series, 0 vault; code by Claude (D-019), run by the owner. **H2 engage tilt −0.05 [−0.40, +0.31]**: C0's 7.5-pt size ruled out (upper end ≈ 3.6 pts at −2,000). H3 −1.27 [−2.82, +0.28]. Rating × deficit −0.33 [−0.84, +0.18]. Exploratory: engage intercept given G15 +0.42 [+0.03, +0.80]. Families flat (best F1 no tilts +0.0049 [−0.0034, +0.0133]). Symmetry check exact. |
| B6 | Models | 2 | Champion signatures | planned | |
| B7 | Models | 3 | Draft policy model | planned | |
| C0 | Risk | 1 | Power check by simulation | done | 1,330 Draft dev games (0 vault, 0 real b6–9 outcomes; 1,200 simulated reps, 0 cuts, 18.1 min, D-017 labels SHA-256 verified): **verdict-carrying** only for `F1-L` (74.0% det, 0.0% FPR), `F4-L` (68.0% on T1 / 20.0% on T2, 1.0% FPR), and `F1 vs F2` on `T1_L_500` (60.0% / 0.0% wrong; `S` 76% carries F2-S baseline-loss caveat); `F2-L` (38.0%, Spearman 0.572), `F1-S` (44.0% at 15% / 76.0% at 20%), all `R` OOF log-loss & slope tests (2–10%, though F1 `engage`-tilt cluster CI hits 54% at 7.5pp / 92% at 10pp), and `F3` (6–12% vs F2) are **not estimable here**. |
| C1 | Risk | 1 | Combined early-state index | planned | |
| C2 | Risk | 1 | Exposure: mean vs. spread | planned | |
| C3 | Risk | 1 | Recovery at fixed deficits, confounding | planned | |
| C4 | Risk | 2 | Alternative scenario-dependence measures | planned | |
| C5 | Risk | 1 | Coherence of the decomposition | planned | |
| C6 | Risk | 2 | Robustness of risk rankings | planned | |

## Comparisons made so far

Running count of model comparisons scored on development folds (`PROTOCOL.md` §8): **14** (A5 confirmation: 4; A2b confirmation at min 15: 4 pre-registered claims C1–C4; B4 confirmation: 4, B4-1, B4-2, B4-3, B4-H1; B5: 2, B5-H2, B5-H3).
