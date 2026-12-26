# GRID data: what's in it

First examination: 2026-12-19. This file holds descriptions and aggregate counts only, never the data itself.

Data location: `../stl-hackathon-2026-grid-starter` (sparse checkout of `lol` and `meta`, about 361 MB compressed). A per-game summary table built from it lives in `derived/games_summary.csv`, which git ignores.

## Coverage

- **745 series, 1,741 games**, 1,697 of them valid (`session_valid`). Dates: 2025-01-15 to 2026-10-12.
- By league (series / games): LCK 210 / 555, LEC 275 / 550, LCS 75 / 213, LTA North 86 / 189, LTA South 86 / 194, LTA Cross-Conference 13 / 40.
- **28 patches**, a median of 53 valid games each (minimum 2, maximum 130). Read `patch` as text: read as a number, "15.1" and "15.10" merge.
- **285 players, 154 champions.**
- **Cloud9 Kia: 142 games** (Thanatos, Blaber, Vulcan in all of them; Zven 110, Loki 96, APA 46, Tactical 32).
- Blue side won 52.6% of valid games.

## How the files work

- Each series file is a list of "envelopes" (`occurredAt` wall-clock time, sequence number), each holding one or more events.
- Each event has `type`, `actor` and `target`. The actor and target carry a **state snapshot**, and some events carry a full `seriesState`.
- **The draft comes before each game's `series-started-game` event.** Attach picks and bans to the *next* game, not the previous one. 98% of games have exactly 10 picks and 10 bans in real order. The rest look like remakes or redrafts and need filtering.
- Game time: `games[].clock.currentSeconds` in state snapshots. My first pass used wall-clock time since game start instead, which includes pauses (median game 32.5 min).

## What's available

| Need | Available? | Where |
|---|---|---|
| Draft order (picks and bans, by side) | Yes | `team-picked-character`, `team-banned-character` |
| First Blood | Yes | first `player-killed-player`; also flagged `firstKill: true` |
| Towers, plates, inhibitors, Nexus | Yes | `player/team-destroyed-tower`, `destroyTurretPlate*`, `destroyFortifier` |
| Dragons by type, Elder | Yes | `player-completed-slay<Type>Drake`, `slayElderDragon` |
| Void Grubs, Herald, Baron, Atakhan | Yes | `slayVoidGrub`, `slayRiftHerald`, `slayBaron`, `slayVoraciousAtakhan` |
| Gold and XP over time | **Yes**, at each event (not a fixed timer) | `money`, `netWorth`, `totalMoneyEarned`, `experiencePoints`, `moneyDifference` per team and player |
| Vision score | Yes, as a running total | `visionScore` per team and player |
| Wards (placed or killed) | **No.** There are no ward events | |
| Player positions | Yes, but only when an event happens (item buys, level-ups, abilities, kills) | player state `position` |
| Items, abilities, levels | Yes | `player-purchased-item`, `player-used-ability`, `increaseLevel` |

## First findings (valid games)

How often the team that took an objective went on to win:

| Objective | Win rate of team that got it | Median time |
|---|---|---|
| First Blood | 56.6% | 5.3 min |
| First Dragon | 57.4% | 7.6 min |
| First Tower | 67.5% | 15.9 min |
| More Void Grubs | 55.7% | |
| More Heralds | 63.1% | |
| More Atakhans | 77.8% | |
| More Dragons | 84.1% | |
| More Barons | 90.8% | |

- Per game on average: 3.9 Grubs, 4.5 Dragons, 1.0 Herald, 1.2 Barons, 0.7 Atakhan. Elder appears in 9% of games.
- Late objectives (Dragons count, Baron) are partly a *result* of already winning, not only a cause. The early "firsts" are the cleaner side bets.
- The objectives are only loosely linked to each other (correlations of 0.05–0.27 between firsts). First Tower is the early objective most tied to winning (0.35).

## Fearless Draft

**563 of 564 multi-game series had no champion repeated across games**, in every league and split. Treat the whole dataset as Fearless. Only one LEC Versus 2026 series breaks the pattern; check it.

## Sample sizes: the core risk-pricing problem

- Champions: a median of 55 games each. 59 champions have fewer than 20 games; 60 have 100 or more.
- **Player-on-champion: 4,121 pairs, a median of 3 games each.** Only 10% have 10 or more games (maximum 29). This is why the model needs partial pooling, and why showing uncertainty ranges matters.
- Players: a median of 54 games each.

## Data quirks to handle

- Some player names have trailing spaces (for example "Loki "). Strip them, or join on `player_id`.
- 2 summary games didn't match `meta/games.csv` and 1 index game has no events. Winner side agreed with `meta/games.csv` in 99.8% of games.
- Per the README: 18 series are `valid: false`, series 2885343 has two sessions (only session 1 counts), and partial states must be merged.

## Still open

- Rebuild timings with the in-game clock instead of wall-clock time.
- Look at the one non-Fearless LEC series and the redraft games.
- Gold and XP curves by draft: needed for the "win probability over game time" idea.
