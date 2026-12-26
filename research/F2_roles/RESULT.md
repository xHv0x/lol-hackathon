# F2: Realized-role inference — result

Run: 2026-12-26 (wired into `src/build_tables.py` and Stage 0 `derived/` rebuilt) · Code: `src/research/roles.py`, `src/build_tables.py`, `research/F2_roles/F2_roles.ipynb` · Seed: N/A (deterministic Hungarian assignment) · Verdict: done (all internal coverage, external validation, pre-rebuild identity, F1 stability, and 79/79 `src/` test checks passed)

## What ran

- Verified which role signals actually exist in the GRID LoL event feeds across all 745 series files (1,697 State games / 1,680 Draft games; 16,985 participant rows, of which 15 games have an extra 11th inactive/unobserved substitute row).
- Built tested role-inference logic in `src/research/roles.py` (with 10 synthetic-data unit tests in `src/research/test_roles.py`):
  - **Items:** jungle companion items (`Gustwalker Hatchling`, `Scorchclaw Pup`, `Mosstomper Seedling`) and support quest items (`World Atlas` upgrade tree + `Support Quest`), matched by both GRID item UUID and item name. Summoner spells (Smite) are **not present** in the GRID feed.
  - **Early map positions:** Summoner's Rift `(x, y)` coordinates during minutes 2–10 classified into `TOP`, `MID`, `BOT`, `JUNGLE` (excluding bases).
  - **Early minion CS & epic monster kills:** minutes 0–15 `unitKills` (minions) and Scuttler/Dragon/Grub/Herald/Baron kills.
  - **Leave-one-game-out champion TOP-vs-BOT profile:** centered at `0.5` and applied **only to separate TOP from BOT** (zero net pull on MID, JUNGLE, or SUPPORT). Applied in Stage 2 *before* the player-history prior is estimated, breaking TOP/BOT symmetry for teams that lane-swapped >50% of games in LCK 2025 (e.g., HLE/T1) so player priors never lock onto the inverted lane.
  - **Leave-one-game-out player prior (2-pass EM):** player's role distribution across their *other* games (weight 4.0 vs. item swing 8.0, so 2025 TOP/BOT lane swaps are resolved cleanly while genuine item-backed role swaps into/out of JUNGLE or SUPPORT still override prior history).
  - **Team constraint:** 5×5 Hungarian assignment (`scipy.optimize.linear_sum_assignment`) enforcing exactly one player per role (`TOP`, `JUNGLE`, `MID`, `BOT`, `SUPPORT`) per team; extra 6th inactive/unobserved rows are left unassigned (`None`).
  - **Per-team-game `lane_swap` flag:** `True` when a team's assigned TOP laner spent early laning (minutes 2–10) in `BOT_DUO` or its assigned BOT laner spent early laning in `TOP`.
- Cached per-player signals and inferred roles in git-ignored `derived/research/F2/` and ran `research/F2_roles/F2_roles.ipynb` end-to-end in PyCharm. After owner approval, wired `RoleSignalAccumulator` and `infer_all_roles` into `src/build_tables.py` (single-pass feed streaming), verified old-vs-new identity across all Stage 0 tables and diagnostic CSVs, and rebuilt `derived/`.
- *Vault note (`PROTOCOL.md` §3):* F2 uses only in-game structural signals and zero game outcomes (no win rates or G15).

## Results

### 1. Signal availability (State universe: 1,697 games, 3,394 team-games, 16,970 assigned picks)

| Signal | Level | Available | Denominator | Rate | Notes |
|---|---|---:|---:|---:|---|
| Summoner spells (Smite) | feed | 0 | 16,970 | 0.00% | Not present in GRID feed |
| Jungle item (exactly 1 per team) | team-game | 3,390 | 3,394 | 99.88% | 0 items: 4, ≥2 items: 0 |
| Support item (exactly 1 per team) | team-game | 3,384 | 3,394 | 99.71% | 0 items: 0, ≥2 items: 10 |
| Early positions (min 2–10, all 5 players) | team-game | 3,394 | 3,394 | 100.00% | Median 199 readings/player |
| Early minion CS (min 0–15) | pick | 16,770 | 16,970 | 98.82% | Across 1,697 games |
| Player leave-one-out prior (≥1 other game) | pick | 16,970 | 16,970 | 100.00% | Median 96 other games/pick |

### 2. Signal agreement with `realized_role`, per role (level: pick, n = 16,970 picks across 1,697 State games)

| Role | Picks | Item agree (denom) | Early pos agree (min 2–10) | In-game only agree | Leave-one-out prior agree | Confident (≥0.65) |
|---|---:|---:|---:|---:|---:|---:|
| TOP | 3,394 | 0.00% (2) | 76.72% | 77.93% | 100.00% | 100.00% |
| JUNGLE | 3,394 | 100.00% (3,390) | 99.94% | 100.00% | 100.00% | 100.00% |
| MID | 3,394 | — (0) | 99.32% | 99.44% | 100.00% | 100.00% |
| BOT | 3,394 | 0.00% (9) | 80.26% | 77.70% | 100.00% | 100.00% |
| SUPPORT | 3,394 | 100.00% (3,393) | 96.11% | 99.94% | 99.71% | 100.00% |
| **ALL** | **16,970** | **99.84% (6,794)** | **90.47%** | **91.00%** | **99.94%** | **100.00%** |

- **Why TOP/BOT early positions agree ~77–80% overall:** pro teams lane-swapped TOP and BOT in **29.13%** of 2025 TOP/BOT picks versus **0.00%** of 2026 TOP/BOT picks (likely a game patch; cause not verified).

### 3. Coverage and low-confidence games (level: game, confidence threshold ≥ 0.65)

| Universe | Games | All 10 roles assigned | All 10 confident (≥0.65) | Low-conf games | Games with 11 roster rows |
|---|---:|---:|---:|---:|---:|
| State universe | 1,697 | 1,697 (100.00%) | 1,697 (100.00%) | 0 (0.00%) | 15 |
| Draft universe | 1,680 | 1,680 (100.00%) | 1,680 (100.00%) | 0 (0.00%) | 15 |

### 4. Player main-role share (level: player, n = 282 unique players / 16,970 picks)

| Main-role share bucket | Players | Share of players | Picks | Share of picks | Off-role picks |
|---|---:|---:|---:|---:|---:|
| 100% single role | 281 | 99.65% | 16,933 | 99.78% | 0 |
| 95% to <100% | 0 | 0.00% | 0 | 0.00% | 0 |
| 80% to <95% | 0 | 0.00% | 0 | 0.00% | 0 |
| <80% (multi-role / swap) | 1 | 0.35% | 37 | 0.22% | 10 |

### 5. Champions played in more than one role (`DECISIONS.md` D-004; n = 154 champions / 16,970 picks)

| Definition | Champions | Share of champions | Picks on flex champs | Share of all picks | Off-role picks | Off-role share of all picks |
|---|---:|---:|---:|---:|---:|---:|
| Any >1 role (≥1 off-role pick) | 77 / 154 | 50.00% | 10,161 / 16,970 | 59.88% | 902 | 5.32% |
| Meaningful flex (≥2 off-role picks & ≥10% off-role) | 33 / 154 | 21.43% | 2,588 / 16,970 | 15.25% | 706 | 4.16% |

Top meaningful flex champions include Poppy (SUPPORT 50.9% / JUNGLE 39.8%, n = 216), Aurora (MID 64.0% / TOP 36.0%, n = 283), Corki (BOT 78.7% / MID 21.1%, n = 403), Jayce (TOP 80.5% / MID 13.2%, n = 272), Galio (MID 74.3% / TOP 22.8%, n = 206), Ziggs (BOT 64.3% / MID 35.7%, n = 84), Aatrox (TOP 82.8% / JUNGLE 17.2%, n = 157), Shen (SUPPORT 43.9% / TOP 43.9%, n = 41), Gragas (TOP 66.7% / SUPPORT 28.6%, n = 63), Anivia (MID 66.1% / TOP 27.4%, n = 62), and Nidalee (JUNGLE 75.6% / TOP 24.4%, n = 78).

### 6. Per-team-game `lane_swap` flag (level: team-game, n = 3,394 team-games across 1,697 State games)

| League group | Season | Team-games | `lane_swap = True` | Rate |
|---|---|---:|---:|---:|
| LCK | 2025 | 1,070 | 400 | 37.38% |
| LEC | 2025 | 592 | 138 | 23.31% |
| LTA | 2025 | 844 | 250 | 29.62% |
| LCS | 2026 | 424 | 0 | 0.00% |
| LEC | 2026 | 464 | 0 | 0.00% |
| **ALL** | **ALL** | **3,394** | **788** | **23.22%** |

### 7. External validation checks (non-circular)

#### 7a. Share of 2026 ≥90% single-role (TOP or BOT) champions assigned to the other lane

Champions with ≥5 picks and ≥90% single-role share in 2026 (where lane swaps were 0.00%): **12 pure TOP + 16 pure BOT = 28 champions** (level: pick, n = 5,024 picks across 1,697 State games).

| League group | Season | Picks on pure TOP/BOT champs | Assigned to other lane | Rate (after fix) | Rate (before fix) |
|---|---|---:|---:|---:|---:|
| LCK | 2025 | 1,559 | 0 | **0.00%** | 13.60% (212) |
| LEC | 2025 | 846 | 0 | **0.00%** | 0.00% (0) |
| LTA | 2025 | 1,225 | 0 | **0.00%** | 0.00% (0) |
| LCS | 2026 | 666 | 2 | **0.30%** | 0.30% (2) |
| LEC | 2026 | 728 | 1 | **0.14%** | 0.14% (1) |
| **ALL** | **ALL** | **5,024** | **3** | **0.06%** | 4.28% (215) |

#### 7b. Well-known pro players check (21 players across LCK, LEC, LCS, LTA and all 5 roles)

**21 / 21 (100.0%)** match their known pro role, each with **100.0%** consistency across all games in the dataset (level: player, State universe):

| Player | League(s) | Season(s) | Games | Expected role | Inferred main role | Main-role share | Match |
|---|---|---|---:|---|---|---:|---|
| Zeus | LCK | 2025 | 113 | TOP | TOP | 100.0% (113/113) | Yes |
| Doran | LCK | 2025 | 108 | TOP | TOP | 100.0% (108/108) | Yes |
| Kiin | LCK | 2025 | 115 | TOP | TOP | 100.0% (115/115) | Yes |
| Oner | LCK | 2025 | 108 | JUNGLE | JUNGLE | 100.0% (108/108) | Yes |
| Canyon | LCK | 2025 | 115 | JUNGLE | JUNGLE | 100.0% (115/115) | Yes |
| Faker | LCK | 2025 | 108 | MID | MID | 100.0% (108/108) | Yes |
| Chovy | LCK | 2025 | 115 | MID | MID | 100.0% (115/115) | Yes |
| Gumayusi | LCK | 2025 | 86 | BOT | BOT | 100.0% (86/86) | Yes |
| Viper | LCK | 2025 | 113 | BOT | BOT | 100.0% (113/113) | Yes |
| Ruler | LCK | 2025 | 115 | BOT | BOT | 100.0% (115/115) | Yes |
| Keria | LCK | 2025 | 108 | SUPPORT | SUPPORT | 100.0% (108/108) | Yes |
| BrokenBlade | LEC | 2025/2026 | 112 | TOP | TOP | 100.0% (112/112) | Yes |
| Razork | LEC | 2025/2026 | 116 | JUNGLE | JUNGLE | 100.0% (116/116) | Yes |
| Caps | LEC | 2025/2026 | 117 | MID | MID | 100.0% (117/117) | Yes |
| Hans Sama | LEC | 2025/2026 | 117 | BOT | BOT | 100.0% (117/117) | Yes |
| Mikyx | LEC | 2025/2026 | 107 | SUPPORT | SUPPORT | 100.0% (107/107) | Yes |
| Impact | LCS/LTA | 2025/2026 | 99 | TOP | TOP | 100.0% (99/99) | Yes |
| Blaber | LCS/LTA | 2025/2026 | 142 | JUNGLE | JUNGLE | 100.0% (142/142) | Yes |
| Inspired | LCS/LTA | 2025/2026 | 127 | JUNGLE | JUNGLE | 100.0% (127/127) | Yes |
| Yeon | LCS/LTA | 2025/2026 | 113 | BOT | BOT | 100.0% (113/113) | Yes |
| CoreJJ | LCS/LTA | 2025/2026 | 113 | SUPPORT | SUPPORT | 100.0% (113/113) | Yes |

## Verdict

Role inference now passes both internal coverage targets and external non-circular checks: **100.0% (1,680/1,680)** of Draft games have all 10 roles assigned with confidence ≥ 0.65, **21/21** well-known pro players match their true role at 100% (including **Zeus = TOP**, **Doran = TOP**, **Gumayusi = BOT**, **Viper = BOT**), and the cross-lane error on 2026 ≥90% single-role TOP/BOT champions is **0.00%** in LCK 2025 (down from 13.60%), **0.00%** in LEC/LTA 2025, and **0.06%** (3/5,024 picks) overall. Answering D-004, **33 of 154 champions (21.4%)** are meaningful multi-role flex picks accounting for **15.3% of all picks** (and 4.2–5.3% of all picks occur in a champion's secondary role).

## What it changes

- Wired `src/research/roles.py` (`RoleSignalAccumulator` + `infer_all_roles`) into `src/build_tables.py` in a single pass over the 745 GRID feeds:
  - Filled `participants.realized_role` and `participants.role_inference_confidence` (**16,970 / 16,985** rows filled; the 15 null rows are inactive 11th substitute rows; min confidence **0.9020**).
  - Copied `realized_role` onto matching pick rows in `draft_actions.parquet` (**16,970 / 16,970** picks filled, 100% matching `participants.realized_role`; **0 / 16,946** bans filled).
  - Added `blue_lane_swap` and `red_lane_swap` boolean columns to `games.parquet` (**1,697 / 1,697** non-null; `blue_lane_swap = True` in **396** games, `red_lane_swap = True` in **392** games; **788 / 3,394** team-games total).

## Stage 0 rebuild verification

Before replacing `derived/`, a full candidate build was compared against the previous Stage 0 build across all **1,697** State games (**1,680** Draft games):

| Check | Scope | Result |
|---|---|---|
| `games.parquet` unchanged columns | 1,697 rows, 30 existing cols | **100% identical** (only `blue_lane_swap`, `red_lane_swap` added) |
| `participants.parquet` unchanged columns | 16,985 rows, 8 existing cols | **100% identical** (only `realized_role`, `role_inference_confidence` filled; 100% match to F2 cache) |
| `draft_actions.parquet` unchanged columns | 33,916 rows, 16 existing cols | **100% identical** (only pick `realized_role` filled; 16,970/16,970 match `participants`) |
| `objectives`, `state_grid`, `quality_flags`, `consistency_checks` | 94,625 / 113,580 / 1,697 / 3,394 rows | **100% identical** (all G15, eligibility flags, and keys unchanged) |
| `coverage_by_game.parquet` | 1,697 rows, 69 unchanged cols | **100% identical** on all unchanged columns |
| Diagnostic CSVs (`exclusion_log`, `feed_diagnostics`, `draft_counts`, `duration_outliers`) | 4 files | **Byte-for-byte identical** |
| F1 re-run (`research/F1_vault_and_folds/run.py`) | 1,697 State / 1,680 Draft games | **0** key errors; `assignment.parquet` **100% identical** (vault & folds unchanged) |
| Full test suite (`python -m pytest src`) | 9 test files | **79 passed** (including new synthetic 5v5 lane-swap test in `src/test_build_tables.py`) |

## JetBrains tools used

- Used PyCharm's integrated Jupyter notebook kernel (`.venv` Python 3.13.5) via Junie to develop, run, and verify `research/F2_roles/F2_roles.ipynb` (outputs cleared after rebuild), and `pytest` to validate the full `src/` suite (79/79 passed).
