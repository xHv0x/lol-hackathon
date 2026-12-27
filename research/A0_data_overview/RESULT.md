# A0: Data overview — result

Run: 2026-12-27 · Code: `notebooks/A0_data_overview.ipynb`, `src/research/data_overview.py`, `src/research/plotting.py`, `src/research/test_data_overview.py`, `src/research/test_plotting.py` · Data dictionary: `docs/research/TABLES.md` · Seed: n/a (deterministic descriptive counts) · Verdict: done (owner-driven notebook built and verified; awaiting owner exploration and discussion per D-007)

## What ran
1. Built shared loading, filtering, and aggregate summary helpers in `src/research/data_overview.py` (reusing `src.research.splits.load_splits` and `quality_flags.parquet`'s `draft_eligible` flag) and standardized plotting helpers in `src/research/plotting.py` (every chart labels level of observation, count/denominator, universe, and vault status per `PROTOCOL.md` §1a and §3).
2. Added synthetic-data unit tests in `src/research/test_data_overview.py` and `src/research/test_plotting.py` (10 new tests; full `src/` suite passes).
3. Wrote the schema-only data dictionary in `docs/research/TABLES.md` (zero raw data values).
4. Built `notebooks/A0_data_overview.ipynb` with the Parameters cell (`INCLUDE_VAULT = False` by default) and all 7 sections (including picks per champion by inferred role in §5 and lane-swap rates by league group and season in §6), ran every cell top-to-bottom on the rebuilt Stage 0 tables, verified all counts against `derived/data_quality_report.json`, `docs/DATA.md`, and F1/F2 results, and cleared outputs.

## Results (aggregates only)

### 1. Tables, keys, and eligibility (full Stage 0 tables, vault included — structural counts only)
- **Key integrity:** All 8 Parquet tables in `derived/` pass with **0 null keys, 0 duplicate keys, 0 orphan games, and 0 missing games** relative to `games.parquet` (1,697 games).
- **Eligibility waterfall (level: game):**
  - All GRID LoL games (`meta/games.csv`): **1,741**
  - Excluded before Stage 0: **44 distinct games** (`exclusion_log.csv` has 45 rows: 43 `session_valid=false` only + 1 game in series 2885343 carrying both `session_valid=false` and `series_2885343_nonprimary_session`)
  - Valid sessions / Observed in feed / **State universe (`analysis_eligible`)**: **1,697 games** (1,346 non-vault development games + **351 vault games**; **299** clock-regression games, 1,398 clean-clock games)
  - **Draft universe (`draft_eligible`)**: **1,680 games** (**17** lost to incomplete drafts; 0 lost to `draft_undo_unresolved` after F3-fix; 1,330 non-vault dev + 350 vault)
- **Join caveat documented in `docs/research/TABLES.md`:** Both `games.parquet` (tournament split) and `assignment.parquet` (evaluation split) have a column named `split`; `load_overview_tables()` renames them to `tournament_split` and `eval_split` plus boolean `is_vault`.

### 2. Missing values and F2 role coverage (structural check across full Stage 0 tables)
- **Completely empty (100% null) columns:** `games.rule_regime` (1,697/1,697) and `draft_actions.{phase, plausible_roles, flex, blind, counter}` (33,916/33,916).
- **F2 role coverage:** `participants.realized_role` and `role_inference_confidence` are filled on **16,970 / 16,985** rows (10 per game) and null on exactly **15** extra substitute rows (**12** `inactive` + **3** extra `active` in team-games listing 6 active rows). `draft_actions.realized_role` and `player_id` are filled on **100% of pick rows (16,970 / 16,970)** and null on all **16,946** ban rows (expected).

### 3. Time, leagues, teams, and patches (State universe)
- **League × season overlap (n = 1,697 games; n = 1,346 with `INCLUDE_VAULT = False`):** LCK (535 / 426 dev) and LTA (422 / 331 dev) appear only in 2025; LCS (212 / 169 dev) appears only in 2026; only LEC spans both 2025 (296 / 296 dev) and 2026 (232 / 124 dev).
- **Teams & roster changes (n = 1,697 games / 3,394 team-games):** **44** distinct teams; **32 of 44 (72.7%)** used more than 5 active players or more than 1 five-player lineup across the dataset, confirming that team-strength ratings cannot assume fixed rosters.
- **Patches (read as text, n = 1,697 games):** **28** patches (`15.1`–`15.18` and `16.1`–`16.17`), median **53.5** games/patch (min 2, max 130).

### 4. Champion, flex-role, and player sparsity (State universe)

| Metric | Level | Full State (`INCLUDE_VAULT = True`, n = 1,697 games) | Non-vault Dev (`INCLUDE_VAULT = False`, n = 1,346 games) |
|---|---|---:|---:|
| Champions picked (seen in draft) | champion | 154 (156) | 152 (153) |
| Picked champions below `MIN_SUPPORT` (20 games) | champion | 59 / 154 (38.3%) | 63 / 152 (41.4%) |
| Median distinct games picked per champion | champion | 55.5 | 45.5 |
| Champions played in >1 role | champion | 77 / 154 (50.0%) | 72 / 152 (47.4%) |
| Meaningful flex (≥2 off-role picks & ≥10% off-role) | champion | 33 / 154 (21.4%; 2,588 / 16,970 picks = 15.3%) | 25 / 152 (16.4%) |
| Active assigned players | player | 282 (median 54.0 games; 23.4% < 20) | 264 (median 47.5 games; 22.0% < 20) |
| `(player, champion)` pairs | pair | 4,108 (median 3.0; 10.3% ≥ 10; max 29) | 3,669 (median 2.0; 7.3% ≥ 10; max 22) |

*Differences from `docs/DATA.md` explained:* `docs/DATA.md` reported 285 players and 4,121 player–champion pairs from the raw `meta/rosters.csv` scan across all 1,741 games (including the 44 excluded invalid-session games and 15 unassigned extra substitute rows). Filtering to the 1,697 valid State games and 16,970 assigned active roles yields **282** players and **4,108** played pairs (median still 3, max still 29).

### 5. Minute-level coverage, objectives, and lane swaps (State universe)
- **Gold coverage & staleness (n = 1,697 games):** **100.0%** of games are still running and have both-team gold readings at minutes 10, 15, and 20 (min duration 21.9 min, median 32.0 min, max 59.3 min). Worse-team gold staleness matches `data_quality_report.json` exactly: 10 min median **2.0 s** (p90 7.0 s, max 27.0 s), 15 min median **2.0 s** (p90 4.0 s, max 33.0 s), 20 min median **1.0 s** (p90 7.0 s, max 20.0 s).
- **Objectives & 2025 vs. 2026 rule shift (level: game, n = 1,253 games in 2025 vs. 444 in 2026):**
  - `atakhan`: **0.99 / game** in 2025 vs. **0.00 / game** in 2026 (none recorded in 2026; whether it was removed from the game or is missing from the feed is not verified).
  - `void_grub`: **4.25 / game** in 2025 vs. **2.95 / game** in 2026.
  - `dragon`: **4.58 / game** in 2025 and **4.81 / game** in 2026 (**4.64 / game** overall) after excluding **6,690 duplicate generic `subtype == "Dragon"` rows** (5,070 in non-vault dev) that co-occur at the exact same `(game, team, clock_seconds)` as specific elemental/Elder drakes. **New finding for A3/A7:** always filter `subtype != "Dragon"` when counting dragons from `objectives.parquet`.
- **Lane swaps (level: team-game, denominator = 2 × games):**
  - Full State (`INCLUDE_VAULT = True`, 3,394 team-games): LCK 2025 **37.38%** (400/1,070), LEC 2025 **23.31%** (138/592), LTA 2025 **29.62%** (250/844), LCS 2026 **0.00%** (0/424), LEC 2026 **0.00%** (0/464), All **23.22%** (788/3,394).
  - Non-vault dev (`INCLUDE_VAULT = False`, 2,692 team-games): LCK 2025 **36.74%** (313/852), LEC 2025 **23.31%** (138/592), LTA 2025 **28.55%** (189/662), LCS 2026 **0.00%** (0/338), LEC 2026 **0.00%** (0/248), All **23.77%** (640/2,692).

### 6. Data quality flags (State universe, n = 1,697 games)
- **Universal feed diagnostics:** `checkpoint_xp_disagreement` (100.0%), `checkpoint_vision_disagreement` (100.0%), `undo_unresolved` (98.8%; 1,677/1,697).
- **Clean checks:** `checkpoint_gold_disagreement` (0.0%), `player_gold_sum_matches_team` (100.0%), `draft_undo_unresolved` (0.0%), `objective_timing_complete` (100.0%).
- **Concentrated flags:** `clock_regression` (= `gold_15_review_required`) affects **299 / 1,697 (17.6%)** games overall (**187 / 1,346** dev), heavily concentrated in 2026 (LCS 2026: **38.2%**, LEC 2026: **37.1%**) vs. 2025 (9.0–11.8%). Kill consistency (`player_kill_sum_matches_team` and `kill_events_match_final_team_kills`) fails in **69 / 1,697 (4.1%)** games (**53 / 1,346** dev).

## Verdict
All 8 Stage 0 tables are structurally clean, match the expected post-F3/F2 counts exactly, and support interactive exploration through `notebooks/A0_data_overview.ipynb`. One new table caveat was caught during A0: `objectives.parquet` contains 6,690 duplicate generic `subtype == "Dragon"` rows mirroring specific elemental/Elder drake events, which downstream objective analyses (A3, A7) must filter out.

## What it changes
- Establishes shared loading (`src/research/data_overview.py`), plotting (`src/research/plotting.py`), and schema documentation (`docs/research/TABLES.md`) for all subsequent Track A notebooks.
- Flags the `objectives.parquet` generic `Dragon` duplicate rows and the `games.split` vs. `assignment.split` naming collision before A1–A7 begin.
- Awaits owner hands-on review and discussion of `notebooks/A0_data_overview.ipynb` before starting A1/A2 (`DECISIONS.md` D-007).

## JetBrains tools used
Created, edited, and executed `notebooks/A0_data_overview.ipynb` through PyCharm's integrated Jupyter notebook kernel (`.venv`, Python 3.13.5) via Junie, and validated all helpers and tests with `pytest`.
