# F3. Feed problems: clock regressions and unresolved draft undos — Result

- **Date:** 2026-12-26
- **Branch:** `v0.1`
- **Status:** done (D-009 & D-010 fixes applied 2026-12-26; Stage 0 tables rebuilt)
- **Runner:** `research/F3_feed_problems/F3_feed_problems.ipynb` (logic in `src/research/feed_triage.py`, 8 synthetic unit tests in `src/research/test_feed_triage.py`)
- **Vault rule (`PROTOCOL.md` §3):** All outcome views (blue win rate, G15 distribution, G15 rule comparison) exclude vault games (`INCLUDE_VAULT = False`, n = 1,346 non-vault State games). Non-outcome structural views (jump timing/size, draft-undo event patterns, sample-size option counts) cover all 1,697 State games.

---

## Executive summary

- **Part A (Clock regressions):** Across 382 flagged State-universe games (457 backward clock jumps), **74.8%** of jumps are ≤ 5 seconds (median 2.0s, mostly near end-of-game around minute 29.7), and all 109 large spikes (> 60s, in 83 games) happen after minute 20.8 (`to_minute >= 20.8m`). Only **4 games (1.0% of flagged)** have a jump touching minutes 13–17. On all **270 non-vault flagged games**, the current high-water G15 rule and the alternative raw-clock `<= 15:00` rule give **identical G15 values on 270 / 270 games** (0 differences, max |diff| = 0.0 gold). Flagged games are heavily concentrated in **2026** (43.2% of LCS 2026, 46.8% of LEC 2026 vs. 10.9–18.9% in 2025), so dropping all 382 flagged games would discard nearly half of 2026.
- **Part B (Unresolved draft undos, D-008):** All **95 unresolved draft-undo events** across **18 series sessions (52 State games)** come from two false-positive bugs in `src/build_tables.py`'s `_prepare_session`: (1) 75 repeat-ban undos in Games 2–4 falsely flagged as ambiguous against earlier started games' bans, and (2) 20 post-rollback teardown undos in 1 LEC 2026 session emitted after `series-!started-game` had already deactivated those actions. The proposed fix (`prepare_session_proposed`, **not yet applied** to `src/build_tables.py`) resolves **52 / 52 games** into legal 20-step tournament drafts (37 Blue-first, 15 Red-first) with **52 / 52** exact roster matches against `participants.parquet`, lifting the **LCS vault from 32 → 43 Draft-eligible games** (above D-002's 40-game threshold) and total Draft-eligible games from **1,628 → 1,680**.

---

## Part A: Clock regressions

### A.1 Jump magnitude and timing

Level: backward jump events (n = 457) across flagged State games (n = 382 / 1,697). No outcomes shown.

| Metric | Value |
|---|---|
| Total backward jumps | 457 |
| Flagged games with ≥ 1 jump | 382 (of 1,697 State games; 22.5%) |
| Jumps touching minutes 13–17 | 10 |
| Games with ≥ 1 jump touching minutes 13–17 | **4** (1.0% of flagged; 0.24% of State games) |
| Small jumps (≤ 5 seconds) | 342 (74.8% of jumps; 38.1% are ≤ 1s) |
| End-of-game clock spikes (> 60 seconds) | 109 jumps in 83 games (all at `to_minute >= 20.8m`) |
| Jump size: min / median / p75 (seconds) | 1.0 / 2.0 / 6.0 |
| Jump size: p90 / p95 / max (seconds) | 700,295.4 / 3,300,923.6 / 35,303,116.0 |

The huge tail (`p90+`) comes entirely from 109 post-minute-20 feed clock spikes (where `currentSeconds` briefly jumps to 77,856s–35,304,743s and then drops back to the real game-end clock between 20.8 and 45.6 minutes). None of these spikes occur near minute 15.

### A.2 Flagged vs. clean games (non-vault State universe)

Level: games (n = 1,346 non-vault State games; `INCLUDE_VAULT = False`).

| Group | Games | Series | Date range | Mean dur. (min) | Median dur. (min) | Blue win rate | G15 avail. | G15 mean (g) | G15 SD (g) | G15 median (g) | G15 IQR (g) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean | 1,076 | 557 | 2025-01-15 to 2026-08-29 | 32.67 | 31.80 | 0.524 | 1,076 | +120.7 | 2,120.8 | +127.5 | 2,661.5 |
| Flagged | 270 | 171 | 2025-02-28 to 2026-08-29 | 34.11 | 33.37 | 0.507 | 270 | +307.3 | 1,935.7 | +315.0 | 2,666.5 |

Flagged rate by league group and season (n = 1,346 non-vault State games; `INCLUDE_VAULT = False`):

| League group | Season | Non-vault State games | Flagged games | % Flagged |
|---|---|---:|---:|---:|
| LCK | 2025 | 426 | 47 | 11.0% |
| LTA | 2025 | 331 | 36 | 10.9% |
| LEC | 2025 | 296 | 56 | 18.9% |
| LCS | 2026 | 169 | 73 | **43.2%** |
| LEC | 2026 | 124 | 58 | **46.8%** |

Early 2025 patches (`15.1`, `15.2`, `15.7`, `15.9`) have 0% flagged games; 2026 patches (`16.x`) run ~32–50% flagged.

### A.3 Current high-water G15 rule vs. alternative raw-clock rule

Level: non-vault flagged State games (n = 270; `INCLUDE_VAULT = False`). Sanity check: replayed `g15_current` matches `derived/state_grid.parquet` minute-15 G15 to `0.0000` gold across all 270 games.

| Subset | Flagged games | Both G15 avail. | Games differing | % Differing | Max |diff| (gold) |
|---|---:|---:|---:|---:|---:|
| All non-vault flagged games | 270 | 270 | **0** | 0.0% | 0.0 |
| Jump touches minutes 13–17 | 4 | 4 | **0** | 0.0% | 0.0 |
| Jump outside minutes 13–17 | 266 | 266 | **0** | 0.0% | 0.0 |

### A.4 Options for the owner (Part A — do not decide here; record choice in `DECISIONS.md`)

Level: games. Denominators: 1,697 State games (1,346 non-vault, 351 vault); 1,628 Draft games (current, before Part B fix).

| Option | State kept | State dropped | Draft kept | Draft dropped | Non-vault State kept | Non-vault Draft kept | Vault State kept | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Option 1:** Keep all flagged games with flag (current high-water G15 rule) | 1,697 | 0 | 1,628 | 0 | 1,346 | 1,307 | 351 | No pipeline change; 0/270 non-vault G15 differences vs. alternative rule; preserves 2026 coverage. |
| **Option 2:** Drop only games with jumps touching min 13–17 | 1,693 | 4 | 1,625 | 3 | 1,342 | 1,304 | 351 | Ultra-conservative around G15 at a cost of 4 games (even though all 4 have 0 gold rule difference). |
| **Option 3:** Keep all games; switch G15 to alternative rule (last raw clock ≤ 15:00) | 1,697 | 0 | 1,628 | 0 | 1,346 | 1,307 | 351 | Requires editing `src/build_tables.py` and rebuilding tables; gives identical G15 on all 270 non-vault flagged games. |
| *Reference (Option 4):* Drop all `clock_regression` games | 1,315 | 382 | 1,269 | 359 | 1,076 | 1,052 | 239 | Drops ~45% of 2026 games (severe season/league selection bias). |

---

## Part B: Unresolved draft undos (`DECISIONS.md` D-008)

### B.1 Patterns across all 52 flagged games (18 series sessions)

Level: unresolved draft-undo events (n = 95) across 18 series sessions / 52 State games. No outcomes or raw rows shown.

| Issue kind | Event type | Root-cause pattern | Events | Sessions | Median pending pos. | Game # range |
|---|---|---|---:|---:|---:|---|
| `ambiguous` | `team-!banned-character` | `pending_1_plus_prior_game` | 75 | 17 | 3.0 | 2–4 |
| `unmatched` | `team-!banned-character` | `post_rollback_teardown` | 10 | 1 | 0.0 | 2 |
| `unmatched` | `team-!picked-character` | `post_rollback_teardown` | 10 | 1 | 0.0 | 2 |

By league group and season:

| League group | Season | Pattern | Events | Sessions | Flagged games |
|---|---|---|---:|---:|---:|
| LCK | 2025 | `pending_1_plus_prior_game` | 10 | 4 | 10 |
| LCS | 2026 | `pending_1_plus_prior_game` | 41 | 7 | 22 |
| LEC | 2026 | `pending_1_plus_prior_game` | 9 | 2 | 4 |
| LEC | 2026 | `post_rollback_teardown` | 20 | 1 | 3 |
| LTA | 2025 | `pending_1_plus_prior_game` | 15 | 4 | 13 |

**Why both patterns happen in `src/build_tables.py` (`_prepare_session`):**
1. **Cross-game repeat-ban collision (75/95 events, 17/18 sessions):** `history` is session-wide and never scopes draft undo matching to the current `pending` draft. When a team bans the same champion in Game 2+ that it already banned in an earlier started game of the series, and then undoes it during the current draft, `len(matches) > 1` triggers `ambiguous_draft_undo_events` even though there is **exactly 1** active match in `pending`.
2. **Post-rollback draft teardown (20/95 events, 1/18 sessions):** When `series-!started-game` rolls back a game, `_prepare_session` immediately sets `active = False` on all 20 attached draft actions. When the feed then emits the 20 explicit `team-!banned-character` / `team-!picked-character` teardown events, all 20 appear inactive and trigger `unmatched_draft_undo_events`.

### B.2 Proposed fix verification (NOT yet applied to `src/build_tables.py`)

Tested via `prepare_session_proposed` in `src/research/feed_triage.py` (with unit tests in `src/research/test_feed_triage.py` confirming that genuine unmatched undos and genuine same-draft ambiguities are still flagged):

| Verification check (level: games, n = 52 flagged games) | Result |
|---|---:|
| Flagged games tested | 52 |
| Games with 0 unresolved draft undos after proposed fix | **52 / 52** |
| Games becoming `draft_eligible` (10 picks, 10 bans, resolved) | **52 / 52** |
| Games with legal 20-step tournament draft order | **52 / 52** (37 `blue_first`, 15 `red_first`) |
| Games whose 10 picks match `participants.parquet` playing roster exactly | **52 / 52** |

Draft-universe counts before vs. after proposed fix (level: games; vault assignment on State universe unchanged):

| League group | Split | State games | Draft before | Recovered | Draft after |
|---|---|---:|---:|---:|---:|
| LCK | `train_only` | 120 | 119 | 0 | 119 |
| LCK | `tuning` | 194 | 191 | +3 | 194 |
| LCK | `confirmation` | 112 | 109 | +3 | 112 |
| LCK | `vault` | 109 | 105 | +4 | 109 |
| LCS | `confirmation` | 169 | 155 | +11 | 166 |
| **LCS** | **`vault`** | **43** | **32** | **+11** | **43** |
| LEC | `train_only` | 107 | 105 | 0 | 105 |
| LEC | `tuning` | 103 | 103 | 0 | 103 |
| LEC | `confirmation` | 210 | 202 | +4 | 206 |
| LEC | `vault` | 108 | 104 | +3 | 107 |
| LTA | `train_only` | 80 | 79 | 0 | 79 |
| LTA | `tuning` | 154 | 150 | 0 | 150 |
| LTA | `confirmation` | 97 | 94 | +2 | 96 |
| LTA | `vault` | 91 | 80 | +11 | 91 |
| **ALL** | **`train_only`** | **307** | **303** | **0** | **303** |
| **ALL** | **`tuning`** | **451** | **444** | **+3** | **447** |
| **ALL** | **`confirmation`** | **588** | **560** | **+20** | **580** |
| **ALL** | **`vault`** | **351** | **321** | **+29** | **350** |
| **ALL** | **Total** | **1,697** | **1,628** | **+52** | **1,680** |

### B.3 Decision needed from the owner (Part B)

- **Resolved (`DECISIONS.md` D-009 & D-010, 2026-12-26):** Owner chose Part A Option 1 (keep G15's current rule and all flagged games with their flag) and approved applying both the draft-undo fix and the >1-hour clock-spike fix to `src/build_tables.py`.

---

## Fix applied (F3-fix, 2026-12-26, `DECISIONS.md` D-010)

Applied both approved fixes to `src/build_tables.py` (with 5 new synthetic unit tests in `src/test_build_tables.py`):
1. **Draft undos (`_prepare_session`):** Moved `prepare_session_proposed` logic into `_prepare_session` (scope draft undos to active actions in the current `pending` draft first; consume rolled-back draft slots on post-`series-!started-game` teardown undos; genuine unmatched undos and genuine same-draft ambiguities remain flagged).
2. **Clock spikes (`_replay_session`):** Forward clock jumps exceeding `CLOCK_SPIKE_JUMP_SECONDS = 3600` (1 hour) over `current_times[key]` are skipped without raising `high_water_times[key]` and logged as `diagnostics["clock_spikes"]` (524 glitch readings skipped across 30 sessions). Ordinary small backward jumps remain flagged and handled identically to before.

### Pre-rebuild old-vs-new comparison (all 1,697 games, aggregates only)

Before replacing `derived/`, candidate tables were built with the new `src/build_tables.py` and compared against the old `derived/` tables on all 5 required checks:

| Check | Level / denominator | Result |
|---|---|---|
| 1. Already `draft_eligible` games: 20 draft actions (`order`, `side`, `action_type`, `champion_id`) | 1,628 games (32,560 action rows) | **PASS — 100% identical** (0 differences) |
| 2. G10 and G15 unchanged in every game | 1,697 games (3,394 team-rows at min 10 and at min 15) | **PASS — 0 differing team-rows, 0 differing games** |
| 3. The 52 recovered draft-undo games | 52 games (`draft_eligible` 1,628 → 1,680) | **PASS — 52 / 52 recovered, 0 lost** (exact match to old `draft_undo_unresolved` State games) |
| 4. The 83 clock-spike games (objectives & min-30 gold staleness) | 83 games (4,513 objectives; 56 games reaching min 30) | **PASS — see table below** |
| 5. Games with no spike and no draft undo | 1,565 unaffected games | **PASS — 0 differences** in row counts (`games` 1,565; `draft_actions` 31,282; `participants` 15,662; `objectives` 87,512; `state_grid` 104,738), winner, duration, `analysis_eligible`, `draft_eligible`, `clock_regression`, and cell-for-cell equality on `objectives` and `state_grid` |

Detail on Check 4 (the 83 clock-spike games; 4,513 objective events; 56 games reaching minute 30 vs. 1,072 non-spike State games reaching minute 30):

| Metric | Old (before fix) | New (after fix) | Non-spike State games (reference) |
|---|---:|---:|---:|
| Spike-game objectives with `effective_clock_seconds > duration_seconds` | 1,602 | **0** | — |
| Spike-game objectives with `clock_seconds` null | 0 | **0** | — |
| Spike-game objectives `\|effective_clock_seconds - clock_seconds\|`: median / p95 / max | 0.0 s / 19,069,073.6 s / 35,303,109.0 s | **0.0 s / 0.0 s / 0.0 s** | — |
| Spike-game objectives with `\|effective_clock_seconds - clock_seconds\| > 5 s` | 1,602 | **0** | — |
| Minute-30 gold staleness: median / p90 / max (s) | 168.0 / 329.0 / 477.0 | **1.0 / 8.5 / 13.0** | 1.0 / 7.0 / 24.0 |
| Minute-30 gold staleness `> 60 s` (games / %) | 41 / 56 (73.2%) | **0 / 56 (0.0%)** | 0 / 1,072 (0.0%) |
| Spike games with `clock_regression = True` | 83 / 83 | **0 / 83** | — |
| Spike games with `duration_seconds` changed | — | **0 / 83** | — |

Overall State-universe `clock_regression` count dropped from **382 → 299** (removing the 83 games whose only clock jump was a >1-hour glitch spike).

### Post-rebuild verification
- Rebuilt Stage 0 tables in `derived/` (`python -m src.build_tables`); all 53 tests in `src/test_build_tables.py` and `src/research/` pass.
- Re-ran F1 (`research/F1_vault_and_folds/run.py`): all 8 tables have 0 null/duplicate/orphan/missing keys; State universe (1,697 games) and vault/fold assignment are **unchanged**; Draft universe rose from **1,628 → 1,680** (LCS vault **32 → 43**, clearing D-002's 40-game threshold). Updated `research/F1_vault_and_folds/RESULT.md`.
- Re-ran F4 (`research/F4_evaluation_and_benchmarks/run.py`): updated `research/F4_evaluation_and_benchmarks/RESULT.md` (447 tuning / 580 confirmation Draft games; old numbers preserved and marked superseded).
- Cleared outputs of `research/F3_feed_problems/F3_feed_problems.ipynb`.
