# Analysis methodology (full scope)

Draft, 2026-12-19 (revised the same day). This covers how to analyze the GRID LoL data for the draft-risk project from end to end, with no scope cuts. What actually gets built for the deadline is decided separately (see `docs/IDEAS.md`, "Review notes"). Nothing here has been run yet. Figures quoted come from the first data audit in `docs/DATA.md`.

## The core question

The tool works for any team with enough data. Cloud9 is the natural team to demonstrate it with (§16), but nothing in the core analysis is specific to Cloud9.

The question is one any coach can ask during a draft:

> **Given our players, the opponent, and the picks already on the board, which next pick gives us a similar estimated chance of winning, with less dependence on a favorable early game?**

Answering it takes two numbers per candidate, kept apart (§10):

- **Exposure:** how likely the draft is to fall behind early.
- **Recovery:** how well it holds up once behind by a comparable amount.

Two drafts can both sit at a 55% pregame win probability and get there in different ways. The coach sees both numbers.

Estimates come from the full pool of comparable games first, then are personalized to the selected team, opponent and players where the evidence supports it (§6). Every personalized number shows how much of it rests on that team's own history.

## 0. Ground rules

1. **Decision first.** Every analysis answers a question a coach faces in draft or series prep. If it doesn't change a decision, it's lower priority.
2. **Lock the test set before looking.** Hold back the most recent period of games (the "vault") before any exploration. With about 1,700 valid games, it's easy to tune the analysis to noise without noticing. The vault is the one honest check, and it's opened once, at the end.
3. **Use only information available at the time.** A feature used to predict a game may only use what was known before that game's draft. When reconstructing a draft decision, use only what was known at that pick: the picks and bans already made, and the roles still plausible for each champion then. Ratings, player form and team tendencies come from rolling windows that stop before the match. What happened afterwards (the role a champion ended up playing, the lane matchup that resulted) can label outcomes, never inputs.
4. **Uncertainty is part of every output.** Every estimate carries an interval and its sample support.
5. **Associations, not causes.** Conditional win rates describe what tends to happen, not what an action causes. The wording of outputs reflects that.
6. **Declare comparisons in advance.** Write down targets, model variants and metrics before running them, and report all of them, including the ones that don't work.
7. **License.** Raw data, extracted tables, caches and fitted models stay local and git-ignored. Only aggregate results leave the machine. AI tools see the data only with training/retention opt-outs on.

## 1. From the raw feed to clean tables

### 1.1 Reading the feed

- Stream each `.zst` file line by line and never decompress everything at once.
- Split files into feed sessions (`grid-started-feed` to `grid-ended-feed`); `sequenceNumber` restarts in each session. For series 2885343, keep session 1 only.
- Replay events in order. Apply undo events (a `!` before the action, for example `series-!started-game`) by removing the matching earlier event.
- Merge partial state updates into a running state: a missing field means "unchanged", not "deleted". Use full-state events (`includesFullState: true`) as checkpoints and check that the running state agrees with them.
- Check the invariant `type == actor.type-action-target.type` and log any violations.

### 1.2 Cutting series into games

- Picks and bans come before each game's `series-started-game` event; attach them to the next game.
- Use the in-game clock (`games[].clock.currentSeconds`) for all timings. Wall-clock time includes pauses.
- Flag remakes and redrafts (games without exactly 10 picks and 10 bans, about 2%). Decide case by case: keep the final draft, drop the game, or keep it for draft-only analyses.

### 1.3 Resolving entities

- Join on IDs, not names (some names have trailing spaces).
- **Teams:** track renames, sponsor changes and league name changes across seasons so a team's history stays continuous. Keep the roster per game so a team can also be modeled as five players.
- **Players:** track team moves and substitutes. These are what separate player skill from team strength.
- **Champions:** stable IDs. Check whether `meta/characters.csv` carries attributes such as class.
- **Patch:** read as text ("15.1" is not "15.10"). Map each patch to its season and its game-rule regime (for example, Atakhan exists in 2025 only).

### 1.4 Roles: what was played vs. what was known at the pick

`meta/rosters.csv` has no role column, and roles matter for every layer. Keep two separate role fields, because they answer different questions.

**Realized role (after the game).** The role the champion actually played. Infer it per game from several signals and check that they agree:

- the player's usual role across their games (most players have one);
- early-game positions from event snapshots (top, mid, bot lane, jungle) in the first minutes;
- item and ability signals: Smite or jungle items, support item purchases;
- the constraint that each team has exactly one player per role.

Log disagreements; they also reveal role swaps. The realized role is used for outcome labels and for after-the-game descriptions, such as which lane won.

**Plausible roles at the pick (during the draft).** The roles a champion could still have filled when it was picked, given only what was on the board then:

- roles the champion is played in across the pool, from games before this one;
- roles the picking team still had open, and which of its players were still unassigned;
- the same for the opponent, for judging whether a lane matchup was known.

Store this as a set of roles or a probability over roles, not a single label. Derived flags follow from it:

- **Flex pick:** more than one role was still plausible at the pick.
- **Blind pick:** the opposing champion in the likely lane wasn't yet known.
- **Counter pick:** the likely lane opponent was already on the board.

If the matchup was ambiguous at the time, the record keeps it ambiguous. A champion flexed to mid but eventually played top is a pick with two plausible lanes, not a top-lane counter pick.

### 1.5 Validating results

- Compare the winner from the session's last full state with `meta/games.csv` (they agreed in 99.8% of games in the first audit) and investigate every disagreement.
- Filter on `session_valid`. Keep an exclusion log with each dropped game and the reason, and report the counts.
- Check the one LEC series that repeats a champion across games, the only exception to Fearless.

### 1.6 Analysis tables (local, git-ignored)

| Table | One row per | Main columns |
|---|---|---|
| games | game | league, split, date, patch, season, rule regime, blue and red team, winner, duration, game number, series format, exclusion flags |
| draft_actions | pick or ban | game, order, phase, side, type, champion; for picks: plausible roles at the pick, flex / blind / counter flags, picks and bans known at that moment; realized role and player, joined separately as outcomes |
| participants | player in a game | team, side, realized role, champion, role-inference confidence |
| objectives | objective event | game, clock time, team, type, subtype (dragon type and so on) |
| state_grid | team, game and minute | gold, XP, towers, kills, vision score, seconds since the last real snapshot |
| player_state_grid | player, game and minute | gold, XP, level, CS if available |
| series | series | teams, format, winner, games played, champions used per team per game |

`state_grid` is built by carrying event-time snapshots forward onto a fixed one-minute grid. Recording how stale each cell is (seconds since the last update) lets later analyses drop or downweight cells that can't be trusted.

### 1.7 Data quality report

Before any modeling, write one report covering:

- coverage of each field by game, league and season;
- snapshot staleness at 10, 15 and 20 minutes, with 15 minutes reported first (§3, stage 3);
- internal consistency: player gold sums to team gold, kill counts match the final box score;
- outliers;
- a quality flag per game and per target, which every later analysis uses.

## 2. Defining the outcomes

Define every target once, in code, together with its availability rule.

- **Game win.** The primary target.
- **Series win.** For Fearless and series analyses.
- **First objectives** (First Blood, First Tower, first Dragon, Herald, first Baron, first Inhibitor, first mid tower). Three outcomes: our team, the opponent, or neither. "Neither" is kept separate from "not available under these rules" and from "missing data".
- **Counts:** Void Grubs taken out of those available, dragons by a given minute, Dragon Soul, turret plates, Elder (and whether the game reached an Elder opportunity).
- **State at fixed horizons:** gold, XP and tower difference at 10, 15 and 20 minutes, overall and by role.
- **Timings:** first tower, first dragon, game length. Use survival methods (time to event, with the game ending as censoring) rather than averages over only the games where the event happened.
- **Early ends:** a game that ends before a horizon gets an explicit "ended" status at that horizon, never an invented state.

**Perspective.** For game-level models, use one row per game with blue-minus-red features and a model that is symmetric under swapping sides. That way each game counts once, and swapping sides flips the prediction. For team-level descriptions, two rows per game are fine as long as intervals account for the pairing.

## 3. Exploratory analysis (training period only)

The goal is to understand the structure and catch problems before modeling. Everything here uses the full training pool: all teams and leagues, non-vault period only. Where it's relevant, results are shown by league, patch or season, side, and team-strength tier, so a pattern isn't mistaken for one of those. No single team gets its own profile here; team-specific views belong to the case studies (§16).

**Order.** First validate the feed (§1.7), then lock the vault (§0.2). After that, **gold difference at 15 minutes (G15) is the first checkpoint**, because every resilience measure depends on it:

1. **G15 availability.** How many training games have a usable G15 reading? How old is the last real snapshot before 15:00 (staleness distribution)? How many games ended before 15:00 or have missing state? Output: a count table and a staleness histogram, with the exclusion reasons.
2. **Win rate against G15, with support.** The eventual win rate across G15 ranges, with an interval per range and **the number of distinct games behind each range** printed on the chart. Also as a smooth curve (logistic or spline) over the binned points.
3. **Comparable deficits.** From stage 2, decide which deficits are supported well enough to compare drafts at, for example "−3,000 to +3,000 has at least N games per range; beyond that, too sparse". These ranges become the common scenario set for §10.

Then the rest of the exploration:

4. **Other horizons.** The same availability and win-rate views at 10 and 20 minutes, and how G10, G15 and G20 relate (does a 15-minute deficit predict the 20-minute one?).
5. **Gold trajectories.** The distribution of gold difference over time, how fast it spreads, and whether its tails are heavy (snowballing).
6. **Sample structure.** Games per league, patch, team, champion, player, champion-role and player-champion pair, with heatmaps of where the data is sparse. (In the first audit, player-champion pairs had a median of 3 games.)
7. **Base rates with intervals.** Side advantage by league and season, game length, objective rates.
8. **Objective patterns.** Joint frequencies of the first objectives, the order they tend to happen in, the win rate within each joint pattern, and how much of each link remains after conditioning on G15.
9. **Draft structure,** using pick-time information (§1.4): presence (pick plus ban rate), first-pick priority, which roles are picked in which slot, how often picks are flex, blind or counter, and bans aimed at specific opponents.
10. **Team strength and selection.** Win rates and rating trajectories, and which teams pick which champions. Strong teams picking meta champions is the main confounder for champion effects.
11. **Patch and meta drift.** Champion presence and win rate across patches, and the 2025 to 2026 rule change.
12. **Fearless series patterns.** How picks shift from game 1 onward and how player pools deplete (descriptive; modeled in §11).
13. **Support for personalization.** For each team, player and player-champion pair: how many training games exist, and how that compares with the pooling strength the models will use (§6).

Output: a short findings document with charts (aggregates only) and a list of the modeling decisions each finding supports. The run order with charts and decisions is in §19.

## 4. Context baseline: team strength and situation

- **Team rating** from earlier games only: Elo or Glicko with a tuned update speed, or a dynamic Bradley-Terry model (team strength as a random walk over time). Compare a team-level rating with a roster-aware one built from player ratings, which handles roster changes better.
- **Leagues.** The data has no international events; only LTA Cross-Conference games cross leagues. Ratings are therefore comparable within a league, not across leagues. Since matches are within a league this rarely matters, but cross-league claims should be avoided.
- **Situation:** side, patch and season, game number in the series, series score, Fearless depletion so far.
- **Benchmarks** for everything that follows: 50%, the blue-side rate, and this context-only model.

## 5. Champion layer

The model for the win (the same structure applies to other targets):

logit P(blue wins) = context + Σ over blue picks of θ(champion, role) − Σ over red picks of θ(champion, role)

- **Partial pooling.** θ(champion, role) is drawn around the champion's overall effect, which is drawn around zero (or around a class mean, if class labels exist). Champions with few games are pulled toward the average.
- **Drift.** Let θ move across patches as a random walk, so recent patches count more without discarding older ones. A simpler version uses a deviation per season. Compare the two.
- **Draft position.** Include the pick slot and the pick-time flags from §1.4: flex, blind or counter. A champion picked last into a known matchup is a different bet than the same champion picked first. When the role was still ambiguous at the pick, average the champion's role effects over its plausible roles instead of using the role it was later played in.
- **Selection.** The team-rating term is what separates "this champion wins" from "strong teams pick this champion". Report how much champion effects shrink once team strength is in the model.

Fit with a Bayesian sampler (PyMC or NumPyro). A regularized logistic regression fitted first serves as a fast check that the Bayesian version agrees.

## 6. Player layer and personalization

**From the pool to the team.** Estimate everything from the full pool of comparable games first: champion effects, typical recovery from a deficit, objective patterns. Then bring in the selected team, the opponent and the players through their own earlier games. Estimates with few observations are pulled toward the broader average (partial pooling). The less own history there is, the closer the estimate stays to the pool.

**Showing the support.** Every personalized estimate reports where it comes from, so a coach can tell whether a recommendation rests on their own player's history or mostly on other players and teams:

- the number of the player's (or team's) own games behind it;
- the weight on own history, for example the shrinkage factor n / (n + κ) in a simple pooled model, or the ratio of posterior to prior variance in the full model;
- a plain label: **"own history"** (weight on own history above an agreed threshold), **"mixed"**, or **"mostly the pool"**.

With a median of 3 games per player-champion pair, most player-champion estimates will be "mostly the pool", and the tool should say so rather than hide it.

- **Player skill** by role, partially pooled, moving over time as a random walk (form).
- **Player-on-champion.** With a median of 3 games per pair, free effects can't be estimated. Use structured proxies instead and shrink them hard: pro games on the champion before the match, how recent they were, and the player's results on similar champions (same class or nearby in the learned embedding, see §7).
- **Identification.** Players on one team appear together, so player and team effects are hard to separate. The information comes from roster changes and substitutes. Report which players' effects are actually identified (posterior narrower than prior) and which are just the team rating split five ways.
- **Left truncation.** The data starts in January 2025, so earlier careers are invisible. "Games on champion" means "games in this data".

## 7. Composition layer

- **Pair terms:** same-team synergies (jungle and mid, the bot duo and so on) and lane counters (same role, opposite teams), only for pairs with enough support and under strong shrinkage (for example a horseshoe prior).
- **Low-rank interactions,** the data-efficient option: give each champion a short learned vector, and let the interaction between two champions be the dot product of their vectors (a factorization machine). This shares information across pairs that never met, and the vectors double as composition features and as inputs for precedent search.
- **Data-derived champion signatures:** for each champion, pooled estimates of its effect on gold at 10, 15 and 20 minutes, on game length and on each objective. These describe "early", "scaling" or "objective-focused" from the data itself rather than from labels.
- **Composition summaries:** sums and spreads of the signatures across the five picks, for example how front-loaded a comp's strength is.
- Test each addition on held-out log loss and keep only what helps.

## 8. Secondary objectives and game state

- **A likelihood suited to each target:** multinomial (us, opponent, neither) for firsts; binomial for grubs out of those available; Poisson or negative binomial for dragon counts; Gaussian or Student-t for gold difference; survival models for timings.
- **Sharing across targets:** either one model per target with shared priors, or one multi-output model where each champion has a single effect vector across targets. The shared version uses the data better and gives each champion a profile across objectives.
- **Dependence between targets:** a latent "early game" factor per game that drives all early objectives and gold, or a copula over the separate models. Check it by comparing predicted joint frequencies with observed ones. Never multiply marginal probabilities.

## 9. Temporal exposure

- **Gold paths:** model the gold difference at each minute as a function of the draft, with a mean curve m(D, t) and a spread s(D, t). A simple version is piecewise linear in t, with draft-specific early-game and mid-game slopes. A richer version uses a Gaussian process over time.
- **Fan charts** of the projected gold difference, with uncertainty.
- **Conditional win probability at time t:** P(W | D, gold difference at t). This conditions on the game lasting until t, which changes the population. Label it as conditional and keep it separate from the pregame probability.

## 10. Resilience and scenarios

### Scenarios

- **State scenarios:** gold difference at 15 minutes (continuous for estimation, binned only for display), plus 10 and 20 minutes.
- **Objective scenarios:** lost first dragon, lost Herald or the grubs majority, lost first tower.
- **Joint adverse scenarios:** behind at 15 and lost both early dragons, and similar combinations.

### Estimation

### Two numbers: exposure and recovery

The risk metric separates two things:

- **Exposure:** π_behind(D) = P(G15 ≤ −k | D). How likely the draft is to fall behind.
- **Recovery:** q(D | G15 = −k), the win probability once behind by a given amount. How well it holds up once behind.

Both feed the pregame probability, p(D) = Σ_s π_s(D) q_s(D), but they mean different things to a coach. A draft can reach 55% by rarely falling behind, or by recovering well when it does. The coach sees both numbers, never only their product.

**Comparing resilience directly.** Evaluate every candidate draft under the **same set of early-game scenarios**: the same fixed G15 values or ranges, chosen from the supported deficits in §3 (stage 3), with the same reference weights. Recovery is then compared at identical deficits. "Rarely falls behind" (low exposure) and "recovers well" (high recovery at the same deficit) stay distinguishable, instead of one hiding the other.

For each draft D, estimate the scenario probabilities π_s(D) (from §8 and §9) and the conditional win probabilities q_s(D).

The continuous version for gold difference at 15 minutes (G15):

- G15 ~ N(m(D), s(D)²)
- P(W | D, G15) = logistic(a(D) + b(D) · G15)

Here a(D) is the win chance from an even game, b(D) is how much the win depends on the early lead, m(D) is how far ahead the draft tends to get, and s(D) is how volatile its early game is. Exposure comes from m(D) and s(D); recovery at a fixed deficit −k comes from a(D) and b(D). The model keeps the two apart.

**Coherence check:** Σ π_s q_s (or the integral, in the continuous version) must match the pregame model's p(D). A gap is a diagnostic: one of the two models is wrong.

### Metrics, each with a posterior interval

- **Exposure:** P(G15 ≤ −k | D), the probability of falling behind by at least k.
- **Recovery at a fixed deficit:** P(W | D, G15 = −k), evaluated at the common scenario points.
- Scenario standard deviation, under natural weights and under standardized reference weights.
- Comeback probability: P(W | G15 ≤ −k). Note that this mixes recovery with how deep the deficits tend to be; for comparing drafts, use recovery at a fixed deficit.
- Lead conversion: P(W | G15 ≥ +k).
- Objective dependence: q(lost the objective) vs. q(won it).
- Downside: expected shortfall below a threshold the coach sets.
- Support: the effective number of games behind each conditional estimate.

### Robustness

- Check that differences in resilience survive changes to the threshold k, the horizon (10, 15 or 20 minutes) and the priors.
- A matching check: among held-out games with similar G15, do the drafts the model calls resilient actually win more often from behind?

## 11. Fearless and series

- **Reconstruct series:** champions used per team and game, and each player's remaining demonstrated pool (champions they've played in this data, minus those already used in the series).
- **Descriptives:** how picks shift from game 1 to game 5; whether pool depletion is associated with lower win rates once team strength is accounted for; which teams save champions for later games.
- **Draft policy model:** P(next action = champion | draft so far, team, opponent, remaining pools, patch), a conditional logit over the legal champions, with features such as presence, team and player tendencies, and pools. Evaluate with top-k accuracy and log loss. It's needed for opponent responses (§12) and for simulating series.
- **Opportunity cost:** simulate series forward (Monte Carlo over draft policies and game outcomes) to estimate how using a champion now changes the series-win probability later.

## 12. Draft decisions and the frontier

- **Incomplete drafts:** for each candidate pick or ban, sample likely completions from the policy model, evaluate p(D) and the risk metrics on each, and average. Show how sensitive the result is to the assumed opponent behavior.
- **Bans:** the value of a ban is how likely the opponent was to take that champion, times how much it would have improved their draft over their next-best option.
- **The core question as output:** for the picks already on the board, list candidates with a win probability close to the best available, and for each show exposure, recovery at the common deficits, and the support label from §6.
- **Frontier:** plot candidates by win probability and scenario risk, and mark the Pareto-efficient ones. Using posterior draws, report each candidate's probability of being on the frontier, so uncertainty stays visible.
- **Optional preference:** U = p − λ · risk, with λ set by the coach and labeled as a preference, not a prediction.

## 13. Macro layer

Only what the data supports (there are no ward events, and positions appear only with events):

- **Map orientation:** which side of the map early objectives are taken on, tower order, and coarse early jungle paths from position samples, only if sampling is dense enough.
- **Teamfights:** clusters of kills close in time and space, which team won each fight, and whether an objective followed within a window (conversion).
- **Team tendencies** from earlier games only: lead conversion, closing speed, objective trading.
- These serve as context for drafts (for example, a team that converts leads well gets more out of early comps). Information from the same game is never used as a pregame predictor.

First check: how dense position samples are in the first five minutes, per player, before relying on pathing.

## 14. Evaluation protocol

- **Splits.** The vault is the most recent period (for example the last split in the data; check that it contains enough games per league and for the teams planned as case studies). For the rest, use rolling-origin validation: train on everything before month k, test on month k, then move forward. Whole series stay together.
- **Metrics.** Log loss and Brier score (with its reliability and resolution parts), and calibration curves with bootstrap intervals. Multiclass log loss for three-outcome targets. CRPS and interval coverage for continuous targets. Conditional calibration within scenario bins for q_s.
- **Ladder of models:** base rate, then context, + champions, + players, + composition, + macro. Report each step's gain with a paired bootstrap over series, so it's clear whether the gain is real.
- **Bayesian checks:** prior predictive (do the priors imply sensible win rates?), posterior predictive (do simulated games look like real ones, in objective rates, gold spreads and joint patterns?), convergence diagnostics, sensitivity to priors.
- **Breakdowns** by league, season, patch age and team-strength tier, and by support label ("own history" vs. "mostly the pool"), to check that personalized estimates are calibrated too.
- **Leakage audit:** a checklist run on every feature, asking whether it was available at draft time for that game, and for draft-action features, at that pick.

## 15. Explanations and AI components

- **Contributions:** break down each prediction on the log-odds scale (team, each champion, player terms, interactions) and check that the parts add up to the prediction. Each personalized part carries its support label from §6. For nonlinear quantities such as resilience metrics, report the change when one pick is swapped for an alternative.
- **Rule-based lines:** each template has a numeric trigger and cites the number behind it. Unit tests confirm that every line is backed by the model output.
- **LLM layer:** a test set of model outputs, an automatic check that every number in the generated text appears in its input, a check for causal wording, and latency measurements.
- **Precedent search:** represent drafts by their risk profile and the learned champion vectors. Check that nearest neighbors have more similar outcomes than random drafts do, and that results are stable across reasonable feature scalings.
- **Intent to criteria:** a set of written coach intents with the criteria they should map to, checked by hand.

## 16. Case studies and user validation (optional)

The workflow is the same for any team with enough data. Cloud9 is the natural team to demonstrate it with (142 games in the data).

- **Team profile.** For the chosen team: the exploration views from §3 compared with league norms, plus its exposure and recovery profile and how much of it rests on its own history.
- Choose the case studies before seeing model outputs (for example, every game of the chosen team in the vault), so they can't be cherry-picked. Run at least one other team the same way, to show the tool isn't tuned to Cloud9.
- For each case: what the tool would have shown during the draft, and what happened.
- If possible, review with people who know pro drafting. Are the scenarios and metrics meaningful, and are the explanations understood?

## 17. Tools and reproducibility

- Python: polars or pandas for tables, NumPyro or PyMC with ArviZ for Bayesian models, scikit-learn for baselines.
- One command rebuilds every table from the raw data. Seeds are fixed and the environment is pinned.
- Exploration in notebooks in PyCharm or DataSpell; the pipeline and models as scripts with tests.
- A small synthetic dataset with the same schema is committed, so judges and tests can run the code without the licensed data.
- Fitted models and tables stay local; the repo has instructions to rebuild them.

## 18. Dependencies between steps

1. Tables and the quality report (§1–2) come before everything else.
2. Exploration (§3) and the context baseline (§4) come next.
3. The champion layer (§5) needs §4. Players (§6) and composition (§7) build on §5.
4. Objectives and state (§8) and temporal exposure (§9) can run alongside §5–7, sharing the champion structure.
5. Resilience (§10) needs §8–9 and the win model.
6. The draft policy model (§11) doesn't depend on §5–10 and can start early. Series simulation and the frontier (§12) need both.
7. Macro (§13) is independent and can be added at any point.
8. Evaluation (§14) runs at every step. The vault is opened once, at the end.

## 19. EDA run order in PyCharm

One notebook (or script) per stage, run in this order. Each stage writes its charts and tables to the git-ignored `derived/` folder; only aggregate figures go into the findings document.

| # | Stage | Question it answers | Chart or table | Modeling decision it informs |
|---|---|---|---|---|
| 0 | Feed validation (§1, §1.7) | Are games, timings, drafts and results trustworthy? | Exclusion log; data quality report; draft-count table (10 picks + 10 bans) | Which games enter the analysis; how to treat remakes and redrafts |
| 1 | Lock the vault (§0.2, §14) | Which games are held back, and is every league (and each planned case-study team) represented in it? | Games per league and team, training vs. vault | The split date; it doesn't move afterwards |
| 2 | G15 availability | How many training games have a usable 15-minute reading, how stale is it, how many ended early or are missing? | Count table by league and season; staleness histogram | Whether G15 is the resilience anchor; the staleness cutoff; how to treat early ends |
| 3 | Win rate vs. G15 | How does the eventual win rate change with the 15-minute gold difference? | Binned win rate with intervals and **distinct-game counts per range**, plus a smooth fitted curve; split by league, season, side and team-strength tier | Which deficits are comparable (the common scenario set for §10); whether a logistic-in-G15 form fits; which contexts need their own intercept or slope |
| 4 | Other horizons | Do 10 and 20 minutes tell a different story, and how do G10, G15 and G20 relate? | The stage 2–3 views at 10 and 20 minutes; G10 vs. G15 vs. G20 scatter | Whether to add horizons to the scenario set or stay with 15 |
| 5 | Gold trajectories | How fast do leads grow, and are the tails heavy? | Fan chart of gold difference over time; Q-Q plot of G15 | Normal vs. Student-t for G15 in §10; the shape of m(D, t) in §9 |
| 6 | Sample structure | Where is the data sparse? | Heatmaps of games per champion × role, champion × patch, player × champion; histogram of games per pair | The pooling hierarchy; minimum support before showing a number |
| 7 | Base rates | What are the benchmarks? | Side win rate by league and season; game length; objective rates, all with intervals | The benchmark models in §4; which objectives are frequent enough to model |
| 8 | Objective patterns | Which objectives move together, and how much of that is just G15? | Joint-frequency table of first objectives with win rates; dependence before and after conditioning on G15 | Which objective scenarios enter §10; latent factor vs. copula in §8 |
| 9 | Draft structure at pick time | How often are picks flex, blind or counter, and in which slots? | Pick slot × role tables using plausible roles at the pick; flex, blind and counter rates | How pick-time ambiguity enters §5; the policy-model features in §11 |
| 10 | Team strength and selection | How much do champion win rates reflect who picks them? | Raw vs. team-adjusted champion win rates; team rating trajectories | The rating model in §4; how much champion effects need adjusting |
| 11 | Patch and meta drift | How quickly do champion effects change? | Presence and win rate across patches for the top champions; 2025 vs. 2026 objective rules | Random walk over patches vs. a season term; which objectives to define per rule regime |
| 12 | Fearless series patterns | How do picks and pools change through a series? | Picks by game number; pool-depletion curves; win rate by depletion, adjusted for team strength | The scope and features of the series model in §11 |
| 13 | Personalization support | How much own history do teams, players and player-champion pairs have? | Distribution of own games vs. the pooling strength; share of estimates that would be "own history", "mixed" or "mostly the pool" | The support thresholds and labels in §6; what the tool can personalize honestly |
| 14 | Case-study selection (§16) | Which teams and games will be the demonstrations, fixed in advance? | Pre-registered list (Cloud9 plus at least one other team) | Nothing in the model; protects the demo from cherry-picking |
