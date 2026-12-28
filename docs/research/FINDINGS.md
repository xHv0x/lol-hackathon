# Findings

The running summary of what the research has shown, kept short and up to date. Each finding links to the experiment behind it. This becomes the methodology write-up for the submission.

Aggregates only (`DECISIONS.md` D-005). Every number comes with its game count.

## Data and sample

- **The blue-side advantage isn't stable over time.** Blue won 51–54% of the games each training set saw, but 48.9% of the 560 confirmation-fold games (Draft universe, game level), and 40.4% of the 109 LCK confirmation games. With 560 games the standard error of a win rate is about 2 points, so the drop is roughly two standard errors: possibly a real shift (late 2025 and 2026, a different mix of leagues), possibly partly chance. The side term should be shrunk and allowed to vary by league and season, not fixed. (F4; Claude's recalculation, 2026-12-26.)
- **The feed's flaws were concentrated, and fixable.** Two table-building bugs were found and fixed (D-010). A draft-undo bug made 52 games look unusable, mostly in games 2–4 of a series; fixing it raised the Draft universe from 1,628 to 1,680 games. End-of-game clock spikes in 83 games froze everything recorded after them (late objective times, late gold readings); fixing it left G10 and G15 unchanged in every game. Clock regressions now affect 299 games, more in 2026 than in 2025, and don't change G15 (D-009). (F3.)
- **Roles are now inferred for every player, and pass outside checks.** The source tables had no roles at all; F2 infers them from early map positions, jungle and support items, early farm and each player's other games. All 1,680 Draft games have all 10 roles assigned with confidence ≥ 0.65; 24 of 24 well-known pros come out in their known role in 100% of their games (Claude's check); champions that are ≥90% one lane in 2026 land in the other lane in 0.0% of 2025 picks and 0.2% of 2026 picks. Roles are in-game facts: draft-time features must still use plausible roles, not these. (F2, 2026-12-27.)
- **Lane swaps were a 2025 thing.** A team's top and bot laners swapped lanes early in 23–46% of 2025 team-games, depending on league (LCK 37%, LEC 23%, LTA 24–46%; 3,394 team-games in all), and in none of 2026's. Why is not verified (a game patch is the likely cause). The early game was structurally different in 2025, a second reason (with the thin league-season overlap) that early-game work must let 2025 and 2026 differ. The per-team `lane_swap` flag is decided on the map, so it is never a pregame input; it may serve as an early-game scenario. (F2.)
- **Dragon kills are often recorded twice.** In `objectives.parquet`, 6,690 rows with the generic subtype `Dragon` each duplicate a specific drake row (same game, team and second); any dragon count must drop them. First-dragon timing is unaffected. No Atakhan is recorded in 2026, and 2026 games average about 3 Void Grubs against about 4.5 in 2025; whether these are game changes or feed changes is not verified. (A0, 2026-12-27; Claude's check.)
- **Flex picks are a minority.** 33 of 154 champions genuinely play more than one role; they make up 15.3% of picks, and about 4–5% of all picks are a champion in its secondary role. Champion-level analysis is adequate for Tier 1 (D-011). (F2.)

## The early game (G15 and alternatives)

- **Big leads stick, and the gold lead isn't just team strength.** In 1,346 development games, a lead above 1,500 gold at 15 minutes is lost by 20 in 4% of cases. In 2025 training and tuning games (758 games, 1,516 team-games), the win slope on G15 is 0.62 log-odds per 1,000 gold. Controlling for the A5 rating shrinks it only to 0.58, while the rating keeps a large slope of its own (0.72 per 100 Elo). At the same gold lead, stronger teams still win more: relevant to H7 (execution). Comeback rates at 15: 40% when behind by 500–1,500, 19% by 1,500–2,500, 14% by 2,500–4,000 (team-game level, 2025). In 2025, LEC's G15 slope (0.38) is flatter than LCK's (0.77). (A2a, descriptive, in-sample; Claude's recomputation matched.)
- **2026 is a faster game.** Combined gold at 15 minutes is about 7% higher than in 2025; the standard deviation of raw G15 rises 15% (2,016 → 2,317), relative G15 only 7%. Raw and relative gold may therefore behave differently across seasons; A2b tests this out of fold. G15 tails are moderately heavier than normal (Student-t df ≈ 15), and close to normal for relative gold. (A2a.)
- **Support for the recovery threshold.** At 15 minutes, 434 development team-games are behind by 2,000 or more and 299 by 2,500 or more. 2026 has fewer than 30 team-games below −4,000. (A2a.)

## What the draft explains

- **On confirmation folds nothing beats a coin flip so far.** Log loss on 580 games (258 series, tables rebuilt after D-010): constant 50% 0.6931, v0 retrained 0.6947, blue-side rate 0.6973. v0 vs. blue-side rate: −0.0027, 95% series-bootstrap interval [−0.0099, +0.0047]. On the 447 tuning games, v0 did better (0.6850 vs. 0.6895 for the blue-side rate and 0.6931 for 50%); its gain over the blue-side rate there is also within noise ([−0.0114, +0.0025]). Before the rebuild (560 / 444 games) the picture was the same. **Constant 50% is the bar every later model has to clear.** (F4.)
- **Team strength is the first thing that beats a coin flip.** An as-of lineup rating (Elo over each team's five players) scores log loss 0.6426 on 580 confirmation games (258 series) vs. 0.6931 for 50%: gain −0.0506, 95% series-bootstrap interval [−0.0892, −0.0131]. It puts 69% of games outside 40–60%. Rating lineups instead of teams helps a little (−0.0079 [−0.0192, +0.0022]); side and game number add nothing. Calibrated in 2025 (slope 0.93), overconfident in 2026 (0.59): ratings crossed the off-season undiscounted, which tuning on 2025 alone couldn't learn. Verdict inconclusive under the calibration rule; used as the context control (D-014). Any draft effect must show up on top of this. (A5, 2026-12-28; Claude's recomputation matched.)
- **v0's draft signal is small and overconfident.** Calibration slope on confirmation folds 0.56 (0.39 before the rebuild): its spread of predictions would need shrinking to about half to be calibrated. The fixed pooling strength of 100 games is too weak for this sample. (F4.)

## Exposure and recovery

- *(none yet)*

## Ideas the data did not support

- *(none yet)*
