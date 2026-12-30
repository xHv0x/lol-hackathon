# CLAUDE.md

Context for Claude sessions working in this repo. Read it at the start of every session. Keep it current: when a decision is made or a fact changes, update this file (and `docs/IDEAS.md` for ideas). This repo is meant to be public, so never put secrets, codes or personal details here.

Last updated: 2026-12-30.

## What this is

An entry to the **Cloud9 x JetBrains "Sky's The Limit" Hackathon 2026** on Devpost, **Category 2 (League of Legends): Macro Scouting & Draft Management**.

- Devpost: https://cloud9.devpost.com/ · Rules: https://cloud9.devpost.com/rules · Submission specifics: https://cloud9.devpost.com/details/submission-specifics
- **Deadline: January 12, 2027, 11:00 am Pacific Time.** Judging Jan 27 – Feb 3, 2027.
- **Audience: Cloud9's LoL coaches.** Frame everything as decision support for the draft, never as betting odds.

## Current status

- **Research phase, branch `v0.1`** (since 2026-12-26). The owner considers v0 finished. `v0.1` was created from `v0` for data exploration, statistical experiments and the pricing engine only. Goal: test whether the data supports the hypotheses and let findings shape the model; not to implement the whole methodology. Agreed setup, all in `docs/research/`: `RESEARCH_PLAN.md` (experiments F1–F4, tracks A EDA / B models / C risk, tiers), `PROTOCOL.md` (binding evaluation rules: per-league-group vault, rolling folds split into tuning and confirmation, as-of features), `DECISIONS.md` (D-001…), `FINDINGS.md`. Experiment index and templates: `research/`. Scope: Tier 1, research ends around 2027-01-04. G15 is the reference point, not the settled risk indicator (D-006). Next: Junie runs `docs/research/BRIEF_F_GROUNDWORK.md` (F0 environment → F1 → F4 → F3 → F2), then `BRIEF_A0_DATA_OVERVIEW.md`: a notebook the owner explores hands-on in PyCharm, discussed before any next notebook (D-007). Progress: F0 done (environment pinned in `requirements.txt`), F4 done (scoring code and benchmarks in `src/research/`; on confirmation folds constant 50% beats both v0 and the blue-side rate, so 50% is the bar; see `FINDINGS.md`), F1 done (vault and folds in `src/research/splits.py`), F3 done (draft-undo and clock-spike bugs fixed in `build_tables.py`, tables rebuilt: Draft universe 1,628 → 1,680, LCS vault 32 → 43 usable drafts; G15 unchanged; D-009, D-010), F2 done (roles inferred and written into the tables; lane swaps were 2025-only; champion-level analysis for Tier 1, D-011). Groundwork complete. A0 built (`notebooks/A0_data_overview.ipynb`, data dictionary `docs/research/TABLES.md`); owner reviewed it 2026-12-28 (coherent with pro play, no surprises). On 2026-12-28 the owner, after a review with a second AI, agreed a revised Track A (`docs/research/PROPOSAL_2026-12-28.md`; D-012: downside resilience as the risk objective, engine separate from the decision layer; D-013: sequence A5 → A2a → X → A2b → C0 → A6 → B4 → B5, scope cuts, owner champion labels per `LABELING_GUIDE.md`; game hypotheses H1–H7 in `docs/IDEAS.md`). A5 done 2026-12-28: lineup Elo beats 50% (log loss 0.643 vs 0.693 on confirmation) but is overconfident in 2026, so the verdict is inconclusive; used as the context control (D-014). A2a done and reviewed by the owner 2026-12-28 (descriptive; win views on 2025 blocks 1–5 only). X skipped (half-day kept in reserve). D-015 (2026-12-28, `ADDENDUM_2026-12-28_BITTER_LESSON.md`): fair comparison of human-informed vs learned specifications (families F0–F4 in B4/B5, three planted truths in C0, A2b ladder, minute 15 primary). A2b done 2026-12-28: at minute 15 raw G15 is the early state (gain +0.12 log loss over context, well calibrated in both seasons); dragons, XP and the rest add nothing, one shared slope beats league-season slopes, relative gold ties raw (D-016: raw G15, shared slope, dragons parked as minute-20 / Tier-2). Champion labels frozen 2026-12-29 (D-017). C0 done 2026-12-29/30 (simulated outcomes; shared `src/research/draft_models.py`): labels (F1) and hybrid (F4) can detect a 500-gold G15 shift, champion effects (F2) can't at that size, interactions (F3) can't at all, spread is out of reach, and recovery is detectable only as one focused coefficient (D-018: H2 tested as the engage-tilt coefficient; F3 dropped). **Junie's credits ran out on 2026-12-30: from C0 on, Claude writes the code and the owner runs it in PyCharm (D-019).** A6 done 2026-12-30 (blocks 1–5 only, descriptive): single champions barely replicate (split-half r ≈ 0.2), no detectable drift within 2025, and scaling-heavy compositions fall behind at 15 (about 320 gold per SD) without a clear win effect. B4 done 2026-12-30: H1 confirmed on unseen games (a 1-SD more scaling-heavy draft is about 173 gold behind at 15 [−326, −19]), but the draft adds only about 1 point of R² to G15 overall (whole-model comparisons inconclusive), and the labels say nothing about volatility. B5 done 2026-12-30: no draft-specific recovery (H2 engage tilt −0.05 [−0.40, +0.31]; C0's 7.5-point size ruled out; H3 wrong sign; stronger teams don't recover more), but engage helps at any gold lead (exploratory, +0.42 [+0.03, +0.80]). X1 done 2026-12-30 (D-023 follow-up, exploratory): scaling trades about 180 gold at 15 for a later level shift and nets about 0; engage is a plain +2.5-point edge per SD with no gold shift; no behind/ahead tilts; three-way support thin. Engine spec: G15 normal with scaling shift and shared spread; conditional win = shared curve + scaling and engage level shifts. Next: name the vault models, open the vault once, then the build. Target: B5 by 2027-01-04/05, build from 2027-01-06. Code rule: logic in tested `src/research/*.py`; a notebook runner whenever the owner needs to look or decide.
- **Two facts found 2026-12-26 that shape everything:** (1) leagues and seasons barely overlap: LCK and LTA end in 2025, LCS exists only in 2026, LEC spans both; (2) every role field in the Stage 0 tables was empty (filled by F2 on 2026-12-27).
- **v0 is frozen** as the prototype and benchmark: branch `v0` (on GitHub, unmerged into `main`) and local tag `v0-benchmark` (commit 3036e21; not pushed). Built 2026-12-21 by Junie from `docs/V0_BRIEF.md`. Crude Streamlit board, **runs on the owner's computer only**: `src/app.py` gets everything from `src/pricing_v0.py` (`price_draft`, `list_champions`), so a better engine can replace it without touching the page. Known flaws are in the brief.
- **EDA so far.** Stage 0 (feed validation) was built by Junie on 2026-12-19: `src/build_tables.py` (+ tests) writes tables and `derived/data_quality_report.json`, and `notebooks/00_inspect_stage0.ipynb` inspects them. Committed 2026-12-21; Claude hasn't reviewed the code. Findings: G15 is available in all 1,697 valid games (median staleness 2 s). Open (as of 2026-12-21; see F3 for what changed): clock regressions in 382 games (299 after the F3 fix), 69 games not draft-eligible (17 after the fix), near-universal "ambiguous undo" events, XP/vision checkpoint mismatches, roles not yet inferred. The clock regressions and the LCS draft-undo problem are now experiment F3; the stage order in `docs/METHODOLOGY.md` §19 is replaced by the experiment order in `docs/research/RESEARCH_PLAN.md`.
- From 2026-12-30 Claude writes the project code and the owner runs it in PyCharm (D-019); before that, Junie wrote it (see "Working rules").
- Repo: public on GitHub as `lol-hackathon` (first push 2026-12-19).
- GRID data: downloaded (sparse `lol` + `meta`) on 2026-12-19 and first examined. Findings in `docs/DATA.md`. A Python venv (`.venv`, ignored) has `zstandard` and `pandas`.

## The idea (summary; full notes in `docs/IDEAS.md`, full-scope analysis plan in `docs/METHODOLOGY.md`)

**Core question (general across teams; Cloud9 is an optional case study):** given our players, the opponent and the picks on the board, which next pick gives a similar win probability with less dependence on a favorable early game? Report **exposure** (chance of falling behind) and **recovery** (win chance once behind by a fixed amount, compared under the same early-game scenarios) separately. Gold difference at 15 minutes is the first EDA checkpoint. Draft decisions use only what was known at that pick (plausible roles, not realized roles). Estimate from the full pool, then personalize, labeling how much rests on own history.

**Draft as risk pricing.** Every pick and ban changes a team's risk profile. Estimate the probability of winning, and of the smaller objectives (First Blood, First Tower, Void Grubs, Dragons, Baron), by champion, player and composition, alone and combined.

- "Risk" doesn't mean the variance p(1−p). It means: **uncertainty about p** (show ranges), **when in the game the risk sits** (win probability over game time), **how outcomes move together** (objectives vs. win), **composition resilience** (same p, different ways of losing: p = Σ π_s q_s over early-game scenarios, the central addition as of 2026-12-19), and with Fearless Draft, **risk carried across a series**. Candidate picks are compared on a win-probability vs. scenario-risk frontier, not one score.
- Model direction (tentative): a Bayesian model with partial pooling. Terms: a champion baseline, player and player-on-champion adjustments, and a few pairwise synergy/counter terms. **Every prediction must carry a breakdown of what contributed to it.**
- Demo: a draft board that updates the risk profile live after each pick or ban, plus an **opponent panel** (pick/ban tendencies and how they shift by Fearless game number; in scope since 2026-12-30, from the judges' brief).
- AI layer ("cherry on top"): **the model calculates; the AI only explains.** Rule-based one-liners come first and work offline; an LLM improves the wording and answers follow-ups. A second direction, words in and picks out, uses a local open-weight embedding model for precedent search over past drafts (numpy/FAISS, no database).
- History: on 2026-12-09 these other directions were considered: a Fearless series planner, an opponent scouting report generator, a draft-tree stress tester, and a pure CVaR pick recommender. On 2026-12-18 the owner chose risk pricing, which takes in the Fearless angle.

## Data: GRID starter repo (hard rules)

Source: https://github.com/cloud9esports/stl-hackathon-2026-grid-starter (read its `README.md`, `AGENTS.md` and `LICENSE.md`). Terms below were checked on 2026-12-19.

**License rules. Breaking them can mean disqualification:**
- **Never commit or push the data, or any file derived from it**, to this repo or any other, even a private one. That covers `.zst` files, decompressed `.jsonl`, copies of `meta/` or `series.csv`, extracts, caches, databases, split ID lists, and fitted models built from the data. Only small excerpts needed to demonstrate the project are allowed. **Aggregate results and charts may be committed** (owner decision 2026-12-26, `docs/research/DECISIONS.md` D-005).
- Use the data **only for this hackathon project, and only during the Hackathon Period** (which includes judging). No commercial use, no betting or wagering, no paid analytics.
- **AI tools may process the data, but where a tool can opt out of training or retention, the opt-out must be on.** That includes Claude and Junie.
- Don't train ML models on the data that are made available outside the project or used after the hackathon.
- The license restricts using Cloud9, GRID, Riot and team names and logos (§7). Read it before putting any branding in the UI.
- Before every commit, check `git diff --cached --name-only`. Avoid `git add -A` and `git add .`. If data was ever committed, stop and tell the owner; don't push.

**Layout:** clone the data repo **next to** this project, not inside it: `../stl-hackathon-2026-grid-starter`. Code reads the path from the `STL_DATA_DIR` environment variable, with that as the default. For LoL only, use a sparse checkout of `lol` and `meta`. The full repo is about 1.4 GB; uncompressed data is 50–150× larger, so stream the files and don't decompress them all.

**Contents (LoL):** 745 series, 1,741 games. Leagues: LCK, LEC, LTA North/South, LCS, from 2025-01-15 to 2026-10-12. One zstd-compressed JSON Lines file per series in `lol/`, plus `lol/series.csv`. `meta/` holds tournaments, teams, players, characters (champions), games (results, patch, `session_valid`) and rosters. Cloud9 appears as "Cloud9 Kia".
- Events include: picks and bans in order, kills, items, abilities, level-ups, respawns, towers, inhibitors, dragons by type, Baron, Void Grubs, Herald, and player positions.
- Checked 2026-12-19: **no ward events**. Gold/XP are in state snapshots at each event. Player positions appear only with events. All multi-game series are Fearless. Details in `docs/DATA.md`.
- Caveats: 18 LoL series are `valid: false`. Filter on `session_valid`. Series 2885343 has two sessions, and only session 1 is the real result. Event state arrives as partial updates, so merge it and don't treat a missing field as deleted.
- Fearless isn't flagged. Infer it per series: no champion repeats across games means it was Fearless.

## Hackathon rules that shape the build

- **A JetBrains tool is required:** a JetBrains IDE (PyCharm is installed), JetBrains Air or Junie. Stage 1 of judging is pass/fail on whether these were "reasonably applied", and the submission needs a tooling explanation. **Claude Code doesn't count**, so the actual building has to visibly happen in JetBrains tools. The rules encourage committing `.idea` / `.junie` / `.air` folders.
- Repo must be **public with an open-source license file** (license not chosen yet).
- **Judges must be able to test it free of charge until Feb 3, 2027.** Any paid-API AI feature needs to stay up or fall back to the rule-based lines. Never commit keys.
- Submission: demo video under 3 minutes on YouTube, methodology write-up, tooling explanation, working demo link or build.
- Judging, equally weighted: technological implementation, design, potential impact, quality of the idea, presentation.
- Optional $1k bonus, Best AI-Powered Workflow Story (for example an `AI_SHOWCASE.md`). Only JetBrains AI tools count for it.
- Riot Games developer policies apply.

## Environment

- Windows 11. PyCharm 2026.3.1, DataSpell and JetBrains Toolbox are installed. Git 2.56.1, GitHub CLI 2.106.1.
- **Python 3.13** is installed, so reading `.zst` needs `pip install zstandard`. Python 3.14+ has `from compression import zstd` built in.
- Commits use **GitHub's private no-reply email** (set in the repo's local git config). Never switch it to a personal address.

## Working rules for Claude

- **Back numbers with sources.** Don't state figures from memory as fact (such as "draft-only models hit X% accuracy"). Cite a source, say it's unverified, or better, propose measuring it on the GRID data.
- Default to GRID pro-play data. Don't propose Oracle's Elixir or the Riot API (solo queue) as the main source unless asked.
- Tool split: until 2026-12-30, Junie in PyCharm wrote and ran the project code and Claude planned, reviewed and wrote documents. **Since 2026-12-30 (D-019, Junie out of credits), Claude writes the code too, and the owner runs it in PyCharm** so the work stays in a JetBrains IDE. Claude follows the same rules Junie did (`.junie/AGENTS.md`, `PROTOCOL.md`): `PLAN.md` before running, tests, aggregates only, outputs cleared, the owner runs and looks at every notebook. Claude is now checking its own code, so each experiment gets a recomputation by a separate path where feasible, and the owner reviews results before commit. Keep `.junie/AGENTS.md` in step with this file in case Junie returns.
- Explain technical steps (Git, setup, tooling) plainly. The owner's strengths are statistics and risk, not software tooling.
- Keep `docs/IDEAS.md` updated when the owner adds or changes ideas.

## Open items

- [x] Build v0 from `docs/V0_BRIEF.md` (Junie, steps 1 to 4). Done 2026-12-21.
- [ ] Merge `v0` into `main` when the owner says so.
- [x] Research setup for `v0.1` agreed (2026-12-26): plan, protocol, decision log, experiment index.
- [x] Junie: groundwork F0–F4 (`docs/research/BRIEF_F_GROUNDWORK.md`). Done 2026-12-27.
- [ ] Push the `v0-benchmark` tag to GitHub if the owner wants it there.
- [x] Judge access settled (D-020, 2026-12-30): hosted demo holding aggregates only (no GRID files, no `derived/` tables), link for judges and organizers only, taken down after judging; local build from the judge's own GRID clone as fallback. The board tags every estimate confirmed / suggestive / not detected (D-021).
- [x] `.idea/`: shared project files are no longer ignored (2026-12-19); PyCharm's own `.idea/.gitignore` keeps `workspace.xml` out. Not committed yet. Check `.junie/` / `.air/` the same way when they appear.
- [x] License: MIT, `LICENSE` added 2026-12-19 (holder: GitHub username). Not committed yet.
- [ ] Decide on the version-1 scope and timeline suggested in `docs/IDEAS.md` ("Review notes").
- [ ] Turn on training/retention opt-outs in Claude and JetBrains AI (required by the data license). 2026-12-19: owner unticked a "data sharing" box (likely JetBrains); Claude's own setting still to confirm.
- [x] `docs/DATA.md` (aggregate counts only) may be committed: covered by D-005. Not committed yet.
- [ ] Measure how much the draft explains: experiment B1.
- [ ] Go/no-go tests: B4 (does the draft predict the early game? exposure) and B5 (draft-specific slope b(D) vs. shared slope; recovery), preceded by the C0 power check.
- [ ] Pick the AI provider for the explanation layer and plan how it stays free for judges.
