# F1: Vault and folds — result

Run: 2026-12-26 (Draft-universe counts updated 2026-12-26 after F3-fix / D-010; vault and fold assignment unchanged) · Code: `src/research/splits.py`, `src/research/test_splits.py`, `research/F1_vault_and_folds/run.py` · Seed: n/a (deterministic) · Verdict: done

## What ran
1. Checked key uniqueness, nulls in keys, orphan games, and missing games across all 8 Parquet tables in `derived/` relative to `derived/games.parquet` (1,697 games).
2. Implemented `src/research/splits.py` per `PROTOCOL.md` §2–4: per-league-group 20% vault (latest whole series by UTC series start date, keeping all ties on the cut date), chronological non-vault development blocks of ~150 games cut strictly between calendar dates (Blocks 1–2 `train_only`, earlier half of scored blocks `tuning`, later half + odd block `confirmation`), and training-set lookup functions for both scored blocks and vault groups.
3. Ran 8 unit tests on synthetic data (`src/research/test_splits.py`) and generated `derived/research/splits/assignment.parquet` (git-ignored) via `research/F1_vault_and_folds/run.py`.

## Results

### 1. Table key checks (`derived/*.parquet`, denominator = 1,697 games in `games.parquet`)

All 8 tables passed with **0 null keys, 0 duplicate keys, 0 orphan games, and 0 missing games**.

| Table | Level | Rows | Checked key | Null keys | Duplicate keys | Distinct games | Orphan games | Missing games |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `games.parquet` | Game | 1,697 | `(series_id, session, game_id)` | 0 | 0 | 1,697 | 0 | 0 |
| `quality_flags.parquet` | Game | 1,697 | `(series_id, session, game_id)` | 0 | 0 | 1,697 | 0 | 0 |
| `coverage_by_game.parquet` | Game | 1,697 | `(series_id, session, game_id)` | 0 | 0 | 1,697 | 0 | 0 |
| `consistency_checks.parquet` | Team-game | 3,394 | `(series_id, session, game_id, team_id)` | 0 | 0 | 1,697 | 0 | 0 |
| `participants.parquet` | Player-game | 16,985 | `(series_id, session, game_id, team_id, player_id)` | 0 | 0 | 1,697 | 0 | 0 |
| `draft_actions.parquet` | Draft action | 33,916 | `(series_id, session, game_id, order)` | 0 | 0 | 1,697 | 0 | 0 |
| `state_grid.parquet` | Team-minute | 113,580 | `(series_id, session, game_id, team_id, minute)` | 0 | 0 | 1,697 | 0 | 0 |
| `objectives.parquet` | Event | 94,625 | `(series_id, session, game_id, event_id)` | 0 | 0 | 1,697 | 0 | 0 |

Note: `participants.parquet` has 16,985 rows (16,973 `active`, 12 `inactive`) across 1,697 games, with 0 duplicate keys on `(series_id, session, game_id, player_id)` as well. All 728 series in `games.parquet` have 1 session, 1 league, and 1 season; 15 series cross midnight UTC and are dated by their first game's UTC calendar date (`PROTOCOL.md` §3).

### 2. Vault summary per league group (level: games)

*(Updated 2026-12-26 after F3-fix / D-010 rebuilt Stage 0 tables. State-universe counts, vault window starts, and `assignment.parquet` are **unchanged**; Draft-universe counts increased by +52 recovered games, lifting the LCS vault from 32 → 43.)*

| League group | Vault window start | Total State games | Vault State games (%) | Total Draft games | Vault Draft games (%) | Vault training games (State / Draft) | `< 40` Draft vault flag |
|---|---|---:|---:|---:|---:|---:|---|
| LCK | 2025-08-20 | 535 | 109 (20.4%) | 534 | 109 (20.4%) | 1,010 / 998 | No |
| LEC | 2026-04-06 | 528 | 108 (20.5%) | 521 | 107 (20.5%) | 1,247 / 1,232 | No |
| LCS | 2026-08-30 | 212 | 43 (20.3%) | 209 | **43 (20.6%)** | 1,346 / 1,330 | No *(was 32 before F3-fix)* |
| LTA | 2025-08-17 | 422 | 91 (21.6%) | 416 | 91 (21.9%) | 996 / 986 | No |
| **Total** | — | **1,697** | **351 (20.7%)** | **1,680** | **350 (20.8%)** | — | **0 groups flagged** |

**D-002 flag resolved:** Before F3-fix, LCS had 32 Draft-universe vault games (11 lost to false-positive `draft_undo_unresolved`). After F3-fix (D-010), all 4 league groups have ≥ 40 Draft-universe vault games (LCS = 43).

### 3. Games by league group, season, and split

**State universe** (level: games; denominator = 1,697 `analysis_eligible` games):

| League group | Season | `train_only` | `tuning` | `confirmation` | `vault` | Total |
|---|---:|---:|---:|---:|---:|---:|
| LCK | 2025 | 120 | 194 | 112 | 109 | 535 |
| LCS | 2026 | 0 | 0 | 169 | 43 | 212 |
| LEC | 2025 | 107 | 103 | 86 | 0 | 296 |
| LEC | 2026 | 0 | 0 | 124 | 108 | 232 |
| LTA | 2025 | 80 | 154 | 97 | 91 | 422 |
| **Total** | **All** | **307** | **451** | **588** | **351** | **1,697** |

**Draft universe** (level: games; denominator = 1,680 `draft_eligible` games after F3-fix; was 1,628 before F3-fix):

| League group | Season | `train_only` | `tuning` | `confirmation` | `vault` | Total |
|---|---:|---:|---:|---:|---:|---:|
| LCK | 2025 | 119 | 194 | 112 | 109 | 534 |
| LCS | 2026 | 0 | 0 | 166 | 43 | 209 |
| LEC | 2025 | 105 | 103 | 83 | 0 | 291 |
| LEC | 2026 | 0 | 0 | 123 | 107 | 230 |
| LTA | 2025 | 79 | 150 | 96 | 91 | 416 |
| **Total** | **All** | **303** | **447** | **580** | **350** | **1,680** |

Note: Because all 2026 games occur late in the chronological timeline, non-vault 2026 games (LCS 2026 and LEC 2026) appear in confirmation blocks only, while tuning blocks contain 2025 games (LCK, LEC 2025, LTA).

### 4. Development blocks (non-vault games: 1,346 State / 1,330 Draft)

| Block | Split | Date range (series start, UTC) | State games | Draft games | Series | Training games (State / Draft) |
|---:|---|---|---:|---:|---:|---:|
| 1 | `train_only` | 2025-01-15 to 2025-02-03 | 150 | 147 | 87 | — |
| 2 | `train_only` | 2025-02-07 to 2025-04-05 | 157 | 156 | 62 | — |
| 3 | `tuning` | 2025-04-06 to 2025-04-25 | 149 | 149 | 91 | 307 / 303 |
| 4 | `tuning` | 2025-04-26 to 2025-05-11 | 153 | 152 | 64 | 456 / 452 |
| 5 | `tuning` | 2025-05-12 to 2025-06-04 | 149 | 146 | 55 | 609 / 604 |
| 6 | `confirmation` | 2025-06-07 to 2025-08-03 | 149 | 147 | 54 | 758 / 750 |
| 7 | `confirmation` | 2025-08-04 to 2026-01-17 | 152 | 150 | 61 | 907 / 897 |
| 8 | `confirmation` | 2026-01-18 to 2026-03-01 | 150 | 147 | 91 | 1,059 / 1,047 |
| 9 | `confirmation` | 2026-03-28 to 2026-08-29 | 137 | 136 | 52 | 1,209 / 1,194 |
| **Total** | — | **2025-01-15 to 2026-08-29** | **1,346** | **1,330** | **579** | — |

## Verdict
All 8 Stage 0 tables have clean keys with zero duplicates or orphans. The vault and rolling-origin development blocks are built and verified, summing to exactly 1,697 State-universe games and 1,680 Draft-universe games (updated from 1,628 after F3-fix / D-010; vault and fold assignment unchanged), with 8/8 synthetic unit tests passing. All 4 league groups now exceed the 40-game Draft vault threshold in D-002 (LCS = 43).

## What it changes
- `src/research/splits.py` is now the single source of truth for vault and fold assignments; `derived/research/splits/assignment.parquet` is generated locally (git-ignored) and remained unchanged after F3-fix.
- Unblocks F4 (Evaluation harness and benchmarks) and Track A notebooks (`INCLUDE_VAULT = False`).

## JetBrains tools used
Built `src/research/splits.py`, `src/research/test_splits.py`, and `research/F1_vault_and_folds/run.py` and ran `pytest` and the F1 runner via Junie in PyCharm using the `.venv` Python 3.13.5 interpreter.
