# Stage 0 Tables & Research Splits — Data Dictionary

Schema reference for the local Parquet tables in `derived/` (produced by `src/build_tables.py` after the F3-fix and F2 role-inference rebuilds) and the split assignment table in `derived/research/splits/assignment.parquet` (produced by `src/research/splits.py`).

This document describes **structure, keys, column types, meanings, and known gaps only** — no raw data rows or IDs. Every derived file listed here is git-ignored per the GRID data license.

---

## Table overview and joins

All tables connect back to `games.parquet` on the 3-column composite game key **`(series_id, session, game_id)`**. Always join on IDs, never on display names (some names in GRID `meta/` CSVs carry trailing spaces).

| Table | Level | Primary key | Join to `games.parquet` | Cardinality vs. `games` |
|---|---|---|---|---|
| `derived/games.parquet` | Game | `(series_id, session, game_id)` | — | 1 : 1 |
| `derived/quality_flags.parquet` | Game | `(series_id, session, game_id)` | `(series_id, session, game_id)` | 1 : 1 |
| `derived/coverage_by_game.parquet` | Game | `(series_id, session, game_id)` | `(series_id, session, game_id)` | 1 : 1 |
| `derived/research/splits/assignment.parquet` | Game | `(series_id, session, game_id)` | `(series_id, session, game_id)` | 1 : 1 |
| `derived/consistency_checks.parquet` | Team-game | `(series_id, session, game_id, team_id)` | `(series_id, session, game_id)` | 2 : 1 |
| `derived/participants.parquet` | Player-game | `(series_id, session, game_id, team_id, player_id)` | `(series_id, session, game_id)` | ~10 : 1 (plus extra substitute rows) |
| `derived/draft_actions.parquet` | Draft action (pick/ban) | `(series_id, session, game_id, order)` | `(series_id, session, game_id)` | 20 : 1 (complete drafts) |
| `derived/state_grid.parquet` | Team-minute | `(series_id, session, game_id, team_id, minute)` | `(series_id, session, game_id)` | 2 × (completed minutes + 1) : 1 |
| `derived/objectives.parquet` | Event | `(series_id, session, game_id, event_id)` | `(series_id, session, game_id)` | N : 1 |

```
                          games.parquet (1 row / game)
                       Key: (series_id, session, game_id)
        ┌──────────────┬──────────────┬──────────────┬──────────────┐
        │ 1:1          │ 1:1          │ 1:1          │ 1:1          │
        ▼              ▼              ▼              ▼              │
 quality_flags   coverage_by_game  assignment   (meta/ CSVs         │
   (flags &       (field presence)  (vault &     for display        │
 draft_eligible)                     folds)       names only)       │
        │                                                           │
        ├──── 2:1 ────► consistency_checks  (+ team_id)             │
        ├──── ~10:1 ──► participants        (+ team_id, player_id)  │
        ├──── ~20:1 ──► draft_actions       (+ order)               │
        ├──── 2M:1 ───► state_grid          (+ team_id, minute)     │
        └──── N:1 ────► objectives          (+ event_id)            │
```

**Important join note (`split` column name collision):** `games.parquet` contains a `split` column holding the *tournament split* (for example, Spring/Summer), while `assignment.parquet` contains a `split` column holding the *research evaluation split* (`train_only`, `tuning`, `confirmation`, `vault`). Use `src.research.data_overview.load_overview_tables()`, which renames them to `tournament_split` and `eval_split` and adds boolean `is_vault`.

---

## 1. `derived/games.parquet`

- **Level:** Game (1 row per valid game)
- **Primary key:** `(series_id, session, game_id)`

| Column | Type | Meaning | Known gaps / notes |
|---|---|---|---|
| `series_id` | `str` | GRID series identifier | Part of primary key |
| `session` | `str` | Feed replay session number within series | Filtered to valid primary session |
| `game_id` | `str` | GRID game identifier | Part of primary key |
| `game_number` | `str` | Game number within series (stored as text) | — |
| `league` | `str` | Raw league name | Grouped into 4 protocol groups via `splits.map_league_group()` |
| `split` | `str` | Tournament split label | Collides with `assignment.split`; rename on join |
| `date` | `str` | Game start timestamp (ISO-8601 UTC text) | Use `assignment.series_start_date` for cutoffs |
| `patch` | `str` | Game patch version | **Always read as text** (numeric parsing merges `.1` and `.10`) |
| `season` | `str` | Calendar season year as text | Season 2025 vs. 2026 differ structurally (lane swaps, Atakhan, Void Grubs) |
| `rule_regime` | `object` | Placeholder for explicit rule-regime label | **100% null** (not yet populated) |
| `blue_team_id` | `str` | Blue-side team ID | Join to `meta/teams.csv` on `team_id` for name |
| `red_team_id` | `str` | Red-side team ID | Join to `meta/teams.csv` on `team_id` for name |
| `winner_team_id` | `str` | Winning team ID from GRID metadata | Outcome field — never use on vault during exploration |
| `feed_winner_team_id` | `str` | Winning team ID reconstructed from event feed | Outcome field |
| `winner_matches_metadata` | `bool` | Whether feed winner agrees with metadata winner | Required for `analysis_eligible` |
| `duration_seconds` | `int64` | Final in-game clock duration in seconds | Uses in-game clock, not wall-clock time |
| `series_format` | `str` | Series format string from feed state | — |
| `session_valid` | `bool` | Whether the session passed `session_valid` filter | Always `True` in this table; excluded games are logged in `exclusion_log.csv` |
| `feed_game_observed` | `bool` | Whether `series-started-game` was observed in feed | Required for `analysis_eligible` |
| `clock_regression` | `bool` | Whether in-game clock moved backward during the game | Kept in State universe per D-009; flagged for sensitivity checks |
| `checkpoint_gold_disagreement` | `bool` | Team gold differed from a full-state checkpoint | — |
| `checkpoint_xp_disagreement` | `bool` | Team XP differed from a full-state checkpoint | True across all games (known feed checkpoint behavior) |
| `checkpoint_kills_disagreement` | `bool` | Team kills differed from a full-state checkpoint | — |
| `checkpoint_vision_disagreement` | `bool` | Team vision score differed from a full-state checkpoint | True across all games (known feed checkpoint behavior) |
| `draft_picks` | `int64` | Count of pick actions attached to the game | Complete draft requires 10 |
| `draft_bans` | `int64` | Count of ban actions attached to the game | Complete draft requires 10 |
| `draft_complete` | `bool` | True when `draft_picks == 10` and `draft_bans == 10` | False for incomplete drafts |
| `undo_unresolved` | `bool` | Whether the session had ambiguous or unmatched non-draft undo events | Session-level diagnostic |
| `draft_undo_unresolved` | `bool` | Whether the session had unresolved draft or game-start undo events | Resolved to 0 games after F3-fix (D-010) |
| `analysis_eligible` | `bool` | **State universe flag**: `feed_game_observed` and `winner_matches_metadata` | Primary universe for non-draft analyses |
| `blue_lane_swap` | `bool` | Whether blue team's TOP/BOT laners swapped early (F2) | **In-game fact** — never a pregame/draft feature |
| `red_lane_swap` | `bool` | Whether red team's TOP/BOT laners swapped early (F2) | **In-game fact** — never a pregame/draft feature |

---

## 2. `derived/quality_flags.parquet`

- **Level:** Game (1 row per valid game)
- **Primary key:** `(series_id, session, game_id)`

| Column | Type | Meaning | Known gaps / notes |
|---|---|---|---|
| `series_id`, `session`, `game_id` | `str` | Composite game key | — |
| `analysis_eligible` | `bool` | State universe indicator | Mirrors `games.analysis_eligible` |
| `feed_game_observed` | `bool` | Feed game start observed | Mirrors `games` |
| `clock_regression` | `bool` | Backward in-game clock jump detected | Mirrors `games` |
| `checkpoint_gold_disagreement` | `bool` | Gold checkpoint mismatch | Mirrors `games` |
| `checkpoint_xp_disagreement` | `bool` | XP checkpoint mismatch | Mirrors `games` |
| `checkpoint_kills_disagreement` | `bool` | Kills checkpoint mismatch | Mirrors `games` |
| `checkpoint_vision_disagreement` | `bool` | Vision checkpoint mismatch | Mirrors `games` |
| `draft_complete` | `bool` | Exactly 10 picks and 10 bans | Mirrors `games` |
| `winner_matches_metadata` | `bool` | Feed winner agrees with metadata | Mirrors `games` |
| `undo_unresolved` | `bool` | Session had ambiguous/unmatched general undo | Mirrors `games` |
| `draft_undo_unresolved` | `bool` | Session had unresolved draft/start undo | Mirrors `games` |
| `draft_eligible` | `bool` | **Draft universe flag**: `analysis_eligible & draft_complete & ~draft_undo_unresolved` | Single source of truth for Draft universe |
| `gold_10_available`, `gold_15_available`, `gold_20_available` | `bool` | Both teams have a non-null gold reading at minute 10 / 15 / 20 | — |
| `player_gold_sum_matches_team` | `bool` | Both teams' final player gold sums equal team total gold | Aggregated from `consistency_checks.parquet` |
| `player_kill_sum_matches_team` | `bool` | Both teams' final player kill sums equal team total kills | Mismatches occur in a minority of games |
| `kill_events_match_final_team_kills` | `bool` | Count of kill events equals final team kills for both teams | Mismatches occur in a minority of games |
| `gold_10_review_required`, `gold_15_review_required`, `gold_20_review_required` | `bool` | True if ineligible, gold unavailable, clock regression, gold checkpoint mismatch, or player gold sum mismatch | Driven by `clock_regression` on the current tables |
| `winner_available` | `bool` | Metadata winner ID is non-null | — |
| `objective_timing_complete` | `bool` | Every objective event in the game has a non-null clock and team ID | — |

---

## 3. `derived/participants.parquet`

- **Level:** Player-game (1 row per rostered player per game; ~10 rows per game, plus rare 11th substitute rows)
- **Primary key:** `(series_id, session, game_id, team_id, player_id)`

| Column | Type | Meaning | Known gaps / notes |
|---|---|---|---|
| `series_id`, `session`, `game_id` | `str` | Composite game key | — |
| `team_id` | `str` | Team ID | — |
| `side` | `str` | Side played (`blue` or `red`) | — |
| `player_id` | `str` | GRID player ID | Join to `meta/players.csv` on `player_id`; strip trailing spaces |
| `champion_id` | `str` | GRID champion ID | — |
| `realized_role` | `str` | Inferred played role (`TOP`, `JUNGLE`, `MID`, `BOT`, `SUPPORT`) from F2 | **In-game fact** (not draft-time). Null on inactive/extra 6th-player roster rows only |
| `role_inference_confidence` | `float64` | F2 Hungarian assignment confidence score in `[0, 1]` | Null on the same unassigned substitute rows as `realized_role` |
| `participation_status` | `str` | Metadata roster status (`active` or `inactive`) | Rare team-games list 6 active rows; F2 assigns the 5 played roles and leaves the extra row null |

---

## 4. `derived/draft_actions.parquet`

- **Level:** Draft action (1 row per pick or ban in sequence; 20 rows per complete draft)
- **Primary key:** `(series_id, session, game_id, order)`

| Column | Type | Meaning | Known gaps / notes |
|---|---|---|---|
| `series_id`, `session`, `game_id` | `str` | Composite game key | — |
| `order` | `int64` | 1-based action sequence order within the game's draft | — |
| `phase` | `object` | Placeholder for draft phase (Ban 1, Pick 1, etc.) | **100% null** (not yet populated) |
| `team_id` | `str` | Acting team ID | — |
| `side` | `str` | Acting team side (`blue` or `red`) | — |
| `action_type` | `str` | `pick` or `ban` | — |
| `champion_id` | `str` | GRID champion ID | — |
| `champion_name` | `str` | Champion display name from feed | Always join on `champion_id` |
| `known_actions_json` | `str` | JSON list of all prior draft actions visible at this decision point | Enforces pick-time information availability |
| `plausible_roles` | `object` | Placeholder for roles still plausible when picked | **100% null** (deferred per D-004 / D-011) |
| `flex` | `object` | Placeholder for pick-time flex indicator | **100% null** |
| `blind` | `object` | Placeholder for blind-pick indicator | **100% null** |
| `counter` | `object` | Placeholder for counter-pick indicator | **100% null** |
| `realized_role` | `str` | Inferred played role copied from `participants.realized_role` for picks | Filled on **100% of pick rows**; null on all ban rows (expected). **In-game fact**, never a draft-time feature |
| `player_id` | `str` | Playing player ID matched from `participants` on picks | Filled on pick rows; null on all ban rows (expected) |

---

## 5. `derived/state_grid.parquet`

- **Level:** Team-minute (2 rows per game per completed in-game minute from minute `0` through `floor(duration_seconds / 60)`)
- **Primary key:** `(series_id, session, game_id, team_id, minute)`

| Column | Type | Meaning | Known gaps / notes |
|---|---|---|---|
| `series_id`, `session`, `game_id` | `str` | Composite game key | — |
| `team_id` | `str` | Team ID | — |
| `minute` | `int64` | In-game clock minute (`0`, `1`, …) | Never wall-clock time |
| `side` | `str` | Team side (`blue` or `red`) | — |
| `towers` | `int64` | Cumulative towers destroyed by this team up to `minute` | Null if any tower event in the game lacks a clock or team |
| `seconds_since_last_snapshot` | `int64` | Seconds between `minute * 60` and the most recent team state update | — |
| `gold` | `int64` | Cumulative team `totalMoneyEarned` at or before `minute` | Total earned gold, **not** unspent gold |
| `gold_staleness_seconds` | `int64` | Age (seconds) of the team's `gold` reading at `minute` | Game-level staleness uses the worse (max) of the two teams |
| `xp` | `int64` | Cumulative team `experiencePoints` | Check `checkpoint_xp_disagreement` before relying on checkpoints |
| `xp_staleness_seconds` | `int64` | Age (seconds) of `xp` reading | — |
| `kills` | `int64` | Cumulative team `kills` | — |
| `kills_staleness_seconds` | `int64` | Age (seconds) of `kills` reading | — |
| `vision_score` | `float64` | Cumulative team `visionScore` | No ward placement/kill events exist in GRID feeds |
| `vision_score_staleness_seconds` | `int64` | Age (seconds) of `vision_score` reading | — |
| `structures_destroyed` | `int64` | Cumulative structures destroyed from state snapshot | — |
| `structures_destroyed_staleness_seconds` | `int64` | Age (seconds) of `structures_destroyed` reading | — |

---

## 6. `derived/objectives.parquet`

- **Level:** Event (1 row per recorded kill or objective event)
- **Primary key:** `(series_id, session, game_id, event_id)`

| Column | Type | Meaning | Known gaps / notes |
|---|---|---|---|
| `series_id`, `session`, `game_id` | `str` | Composite game key | — |
| `event_id` | `str` | Unique event identifier within the game | — |
| `clock_seconds` | `int64` | Raw in-game clock time of the event (seconds) | May decrease during clock regressions |
| `effective_clock_seconds` | `int64` | Monotone high-water in-game clock time (seconds) | Clock spikes > 3,600 s are skipped per D-010 |
| `team_id` | `str` | Team credited with the event | — |
| `type` | `str` | Broad objective category (`kill`, `tower`, `inhibitor`, `dragon`, `void_grub`, `herald`, `baron`, `atakhan`) | `atakhan` exists in Season 2025 only |
| `subtype` | `str` | Specific subtype (e.g., elemental drake name, `ElderDragon`, `RiftHerald`, `Baron`, `VoidGrub`, Atakhan variant) | Null on `kill` rows. **Known duplicate quirk:** many dragon kills emit *both* a specific elemental/Elder drake row and a generic `subtype == "Dragon"` row at the same `(game, team, clock_seconds)`. Filter `subtype != "Dragon"` before counting dragons. |

---

## 7. `derived/consistency_checks.parquet`

- **Level:** Team-game (2 rows per valid game)
- **Primary key:** `(series_id, session, game_id, team_id)`

| Column | Type | Meaning | Known gaps / notes |
|---|---|---|---|
| `series_id`, `session`, `game_id` | `str` | Composite game key | — |
| `team_id` | `str` | Team ID | — |
| `player_gold_sum_matches_team` | `bool` | Sum of players' final `totalMoneyEarned` equals team total | — |
| `player_kill_sum_matches_team` | `bool` | Sum of players' final `kills` equals team total | Fails in a minority of games |
| `kill_events_match_final_team_kills` | `bool` | Count of team `kill` events in `objectives` equals final team kills | Fails in a minority of games |

---

## 8. `derived/coverage_by_game.parquet`

- **Level:** Game (1 row per valid game)
- **Primary key:** `(series_id, session, game_id)`

| Column | Type | Meaning | Known gaps / notes |
|---|---|---|---|
| `series_id`, `session`, `game_id` | `str` | Composite game key | — |
| `league` | `str` | Raw league name | — |
| `season` | `str` | Season year as text | — |
| `<table>.<column>` (69 boolean columns) | `bool` | Whether the game has at least one non-null, non-empty value for that column in the named table | Presence means "at least one value", not full series or roster completeness |

---

## 9. `derived/research/splits/assignment.parquet`

- **Level:** Game (1 row per State-universe game; produced exclusively by `src/research/splits.py`)
- **Primary key:** `(series_id, session, game_id)`

| Column | Type | Meaning | Known gaps / notes |
|---|---|---|---|
| `series_id`, `session`, `game_id` | `str` | Composite game key | — |
| `league_group` | `str` | Protocol league group (`LCK`, `LEC`, `LCS`, `LTA`) | Maps LTA North, South, Cross-Conference into `LTA` |
| `series_start_date` | `str` | UTC calendar date (`YYYY-MM-DD`) of the earliest game in the series | Single cutoff date for as-of features (`PROTOCOL.md` §5) |
| `split` | `str` | Evaluation split (`train_only`, `tuning`, `confirmation`, `vault`) | Rename to `eval_split` when joining to `games.parquet` |
| `block` | `Int64` | Chronological development block number (`1..9`), nullable `<NA>` for vault games | Blocks 1–2 `train_only`, 3–5 `tuning`, 6–9 `confirmation` |

---

## Companion diagnostic files in `derived/` (read-only)

- `derived/data_quality_report.json` — Stage 0 aggregate quality summary (counts, staleness quantiles, feed diagnostic totals, documented limitations).
- `derived/exclusion_log.csv` — Games excluded before Stage 0 (`session_valid=false` and `series_2885343_nonprimary_session`; one game triggers both reasons, so row count exceeds distinct excluded games by 1).
- `derived/feed_diagnostics.csv` — Session-level feed event diagnostics (clock regressions, clock spikes, checkpoint mismatches, undo events).
- `derived/draft_counts.csv` — Per-game pick/ban counts and `draft_complete` indicator.
- `derived/duration_outliers.csv` — Games outside the 1.5×IQR duration bounds.
- `derived/coverage_by_league_season.csv` — Aggregate field coverage by raw league and season.

---

## Summary of known gaps and data caveats

1. **Empty columns:** `games.rule_regime` and `draft_actions.{phase, plausible_roles, flex, blind, counter}` are 100% null.
2. **Role inference coverage (F2):** `participants.realized_role` and `role_inference_confidence` are populated for all 10 played slots per game and null only on extra unassigned substitute rows (inactive rows plus rare 6th-active roster rows). `draft_actions.realized_role` is populated on 100% of pick rows and null on bans. Both `realized_role` and `*_lane_swap` are in-game facts and must never be used as pregame draft features.
3. **Duplicate generic dragon events:** `objectives.parquet` contains generic `subtype == "Dragon"` rows that duplicate specific elemental/Elder drake rows at the same game, team, and clock second. Always filter `subtype != "Dragon"` when counting dragons.
4. **Season 2025 vs. 2026 structural shift:** Atakhan appears only in 2025; lane swaps appear only in 2025; Void Grub counts drop in 2026; league coverage barely overlaps across seasons (only LEC spans both 2025 and 2026).
5. **Kill consistency and checkpoints:** XP and vision checkpoints disagree in all games; kill-sum and kill-event checks disagree in a minority of games; gold consistency passes in 100% of games.
6. **Text patches & trailing spaces:** Read `patch` strictly as text, and strip whitespace from display names when reading `meta/` CSVs (always join on IDs).
