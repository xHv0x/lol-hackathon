# Project ideas: draft as a risk exercise

**Working notes — updated 2026-12-28.** Concept development only; nothing here is built or validated yet. The numbers used as examples are illustrative, not estimates from GRID.

## Context

- **Hackathon:** Cloud9 x JetBrains "Sky's The Limit" Hackathon 2026 ([Devpost](https://cloud9.devpost.com/), [rules](https://cloud9.devpost.com/rules), [submission specifics](https://cloud9.devpost.com/details/submission-specifics)).
- **Category:** 2 (LoL), Macro Scouting & Draft Management System.
- **Users:** Cloud9's League of Legends coaches. The tool is intended for draft preparation and live draft decision support, not betting or wagering.
- **Data:** official pro-play esports data from GRID ([starter repository](https://github.com/cloud9esports/stl-hackathon-2026-grid-starter)). The starter repository describes 1,741 LoL games across 745 series in the 2025 and 2026 seasons. That is the advertised coverage, not yet the usable sample after cleaning.
- **Data license:** hackathon use only. Keep the licensed data, extracts, caches and any derivative containing or reconstructing the data out of Git, even in private repositories. The organizer's README permits aggregate results, charts and screenshots; the license permits showing results to the judges and limited excerpts necessary for the submission. Keep trained model artifacts local unless the organizers confirm their redistribution is permitted; provide reproducible training instructions rather than publish weights. Models trained, tuned or evaluated on this data must stay within the hackathon project and cannot be used after the hackathon period. See [LICENSE.md](https://github.com/cloud9esports/stl-hackathon-2026-grid-starter/blob/main/LICENSE.md) and the project's `CLAUDE.md` for the applicable rules.

## Core idea: risk-adjusted drafting

League of Legends ends in one of two outcomes: win or lose. The goal is to "price" the likelihood of each, the way a market prices risk, based on:

- the champions,
- the players,
- the compositions,

each taken alone and also combined, conditional on the team, opponent, patch, side and other relevant draft context.

The draft then becomes a risk exercise: every pick and ban changes the team's risk profile. But the purpose isn't just to identify the draft with the highest estimated win probability. It is to understand what needs to happen for that draft to win and how vulnerable it is if things don't go according to plan.

**Ceteris paribus, which composition (or next champion) offers the lowest exposure to adverse game scenarios for the same estimated win probability?**

Two compositions can both have an estimated 55% chance of winning. One could be heavily dependent on winning the early game while the other can give up objectives and still have a credible path to victory. The second is more resilient to those particular setbacks; that does not mean it is universally a better draft.

The coach should be able to decide whether to accept concentrated risk in exchange for more winning potential, or choose a composition with more room for error. The tool should explain the trade-off, not impose one optimal playing style.

## Secondary objectives and performance indicators

The same treatment applies to the smaller objectives during a game. These are not independent of the final result: some comps are built to win early objectives, while others are willing to concede them for advantages elsewhere or later in the game.

### In-game objectives

| Objective | Initial target to model | Priority |
|---|---|---|
| First Blood | Probability of securing it | High |
| First Tower | Probability of securing it | High |
| Void Grubs | Expected number secured; probability of securing a majority of those available | High |
| Rift Herald | Probability of securing it | High |
| First Dragon | Probability of securing it | High |
| Elemental Dragons | Expected count or advantage at a specified time | High |
| Dragon Soul | Probability of securing it | High |
| First Baron Nashor | Probability of securing it | High |
| First Mid Tower | Probability of taking the opponent's mid outer tower first between the two teams | Later |
| First Inhibitor | Probability of destroying one first | Later |
| Turret Plates | Expected plates taken by a patch-appropriate cutoff or time window | Later |
| Elder Dragon | Probability of securing it; probability the game reaches an Elder opportunity | Later |

First-objective outcomes should distinguish our team securing it, the opponent securing it and neither team securing it. An objective not taken is not the same thing as an objective not available under the patch or an event missing from the data. Repeated objectives also need sensible count or time-based definitions.

Patch changes matter. For example, Atakhan is relevant to 2025 games but was removed for 2026; Baron timing, turret mechanics and other objective rules changed ([Riot's 2026 gameplay preview](https://www.leagueoflegends.com/en-sg/news/dev/dev-2026-season-one-gameplay-preview/), [patch 26.1](https://www.leagueoflegends.com/en-au/news/game-updates/patch-26-1-notes/)). Define targets consistently within the relevant game rules, and avoid pooling incompatible outcomes.

### Economic and tempo indicators

Not every useful outcome is a neutral objective. Some indicators capture the magnitude or location of a team's advantage:

- Gold difference at 10, 15 and 20 minutes; initially prioritize 15 minutes.
- Gold, CS and experience differences by role at fixed time horizons.
- Probability of leading at 15 minutes and probability of a material deficit (e.g., 2,000 gold behind).
- Tower difference at fixed times and expected game duration.
- Distribution of objective-timing outcomes (not simply whether an objective was eventually secured).

These distinguish a composition that generates a small, consistent lead from one whose average is driven by a few dominant games. Validate that the GRID event/state fields reliably support each indicator before implementing it. If a game ends before a fixed horizon, mark that outcome explicitly rather than fabricate a later game state.

## What "risk" means here

A single win/lose outcome with probability p has variance p(1−p), which tells us nothing new about the risk of two drafts with identical p. A single realized match is still binary; we are not claiming to reduce its unconditional Bernoulli variance while holding p constant.

The useful risk sits in several places.

### 1. Uncertainty about p (estimation risk)

A pocket pick with limited pro-play observations and a widely played meta pick are different decisions, even if both show 55%. Show estimated probabilities together with credible intervals (for a Bayesian model), sample support and, where relevant, out-of-sample calibration. Partial pooling helps avoid treating small samples as definitive. Also distinguish parameter uncertainty from irreducible variation in actual match outcomes.

### 2. How risk is spread over the game (temporal exposure)

An early-game comp and a scaling comp can have the same overall win chance but very different projected game trajectories.

- Plot expected gold advantage (and uncertainty) against game time.
- Show the likelihood of being ahead or behind at meaningful time horizons.
- Show conditional win probabilities for hypothetical game states at those horizons.

A draft-only pregame win probability should not mechanically rise or fall merely as time passes. A live win-probability model would require observed in-game states, and conditioning on a game still being active at a given time changes the population being analyzed. Keep those concepts separate in the UI and methodology.

### 3. How outcomes move together (joint exposure)

Track how objectives and economic outcomes interact with each other and with the final win. For example:

- Rift Herald control, tower pressure and gold advantage may move together.
- Early dragon control may come at the cost of a top-side objective, or a strong top-side composition may be comfortable conceding the first dragon.
- A composition may rely on several early objectives going its way simultaneously.

These are hypotheses, not assumed facts. Estimate joint outcomes and dependencies from data. Do not simply multiply independent marginal probabilities, and do not interpret raw correlation as a causal relationship.

### 4. Composition resilience (scenario and downside risk)

This is the central addition to the project. The important question isn't just which objectives we expect to win; it's how much our prospects change if we lose them.

Some candidate conditional outcomes:

- **Comeback probability:** chance of winning when behind at 15 minutes.
- **Lead conversion:** chance of winning after building a lead.
- **Objective dependence:** chance of winning despite losing an objective (e.g., first dragon, Herald, or first Baron).
- **Joint adverse scenarios:** chance of winning despite multiple setbacks, e.g., trailing in gold and conceding both early dragons.
- **Objective trade-offs:** chance of winning in a game where we concede one side of the map but secure an objective on the other.
- **Closing potential:** likelihood of converting a meaningful mid-game advantage into a win; time to close if relevant.

The model should estimate both the likelihood of a scenario and the conditional win probability within it. A disastrous scenario that almost never occurs is different from one the draft is particularly likely to encounter.

#### A first formalization

Let D denote the draft, X the known context, W the final win and S a game scenario. Define:

- p(D, X) = P(W = 1 | D, X), the pregame probability of winning.
- q_s(D, X) = P(W = 1 | D, X, S = s), the conditional win probability in scenario s.
- pi_s(D, X) = P(S = s | D, X), the probability that this draft reaches scenario s.

For a mutually exclusive, collectively exhaustive scenario partition, a coherent model satisfies:

p(D, X) = Σ_s pi_s(D, X) q_s(D, X).

We can distinguish two ways to analyze risk:

1. **Natural exposure:** weight scenarios by their estimated probabilities under the draft. The spread of conditional win probabilities measures how much of total outcome uncertainty is associated with different paths the game can take. By the law of total variance, Var(W | D, X) = E[q_S(1−q_S) | D, X] + Var(q_S | D, X). For the same p, the total Bernoulli variance is fixed; the second term measures exposure to scenario variation, not a reduction in total binary uncertainty.
2. **Standardized stress test:** use the same scenario definitions and reference weights for all candidate drafts. This compares resilience under comparable conditions, independently of how frequently each composition reaches those conditions. The standardized mean is a separate scenario-test statistic, not automatically the pregame win probability.

For either set of weights w_s, define the scenario standard deviation as:

sigma_scenario(D) = sqrt(Σ_s w_s [q_s(D, X) − mu_w(D, X)]²),

where mu_w = Σ_s w_s q_s and the weights sum to one.

Illustration only (common scenario weights of 25% behind, 50% even, 25% ahead; these are not observed GRID estimates):

| Game scenario at 15 minutes | Early-game comp A | Balanced comp B |
|---|---:|---:|
| Behind | 25% | 45% |
| Even | 55% | 55% |
| Ahead | 85% | 65% |
| Standardized mean | 55% | 55% |
| Scenario standard deviation | 21.2 pp | 7.1 pp |

For these particular scenarios and weights, B is less sensitive to changes in game state. We should also track downside risk because extreme upside is not necessarily a bad thing. Options to test later include expected shortfall below a coach's chosen win-probability threshold, conditional downside severity and the worst well-supported stress scenario. A conditional expected-shortfall/CVaR-style metric could be useful, but I would not make it a requirement for the first model.

Caveats:

- Conditional probabilities are associations, not causal effects. Losing a dragon may reflect an already weaker game state rather than the dragon itself causing defeat.
- Rare scenarios, unseen combinations and weakly supported champion/player interactions must show uncertainty or be withheld. Apparent low sensitivity can simply reflect an underfit model.
- Consider balanced scenario definitions from the perspective of the team, and account for early finishes when defining time-based partitions.
- Avoid information leakage: the live draft prediction only uses information available during the draft. Future observations enter labels or hypothetical scenarios, not predictors for the actual game's pregame prediction.

### 5. Fearless Draft (series risk)

Across a series, choosing a champion today can remove that option tomorrow, so risk carries between games. A pick might be excellent in Game 1 but costly if it consumes one of a player's few reliable answers to another champion.

Initially: track the eligible champion pool, game number, prior picks and the tournament's actual Fearless Draft rules. Show remaining demonstrated player proficiency, depleted roles and reliance on a shrinking champion pool.

Later: estimate the opportunity cost of a pick or ban in future games, model opponent responses, and evaluate series-winning probability across plausible draft sequences. This is naturally a sequential decision problem, not simply a collection of independent games. Do not assume every tournament uses the same draft restrictions.

## Modeling direction (tentative)

The model has four conceptual layers. They represent distinct sources of information, not necessarily four separate models or manually assigned weights.

### Champion layer — the first building block

- Champion effect by role, patch and context.
- Baseline strengths at different points in the game and across objective categories.
- Appropriate adjustments for game-side effects, overall team strength, league and patch; otherwise champion strength may merely reflect which teams tend to select it.

### Player layer

- Baseline player effect, preferably role-aware and partially pooled.
- Player-on-champion adjustment: mastery, consistency and fit beyond the average champion or average player.
- Recent form or time-dependent proficiency where the available sample supports it.
- Player and champion effects should not be confused with team strength; include relevant team/opponent context.

### Composition layer

- Interactions among the champions, roles and players on each team.
- A small number of regularized same-team synergy and opposing-team counter terms, particularly same-role and plausibly meaningful cross-role interactions.
- Exposure to shared strengths or weaknesses and conditional sensitivity to adverse scenarios.
- Full five-champion combinations are likely too sparse to model as independent categories; partially pool interaction terms or use compact composition features.

### Macro layer — later development

This is a separate family of characteristics that may strengthen the player and composition models:

- Top-side versus bot-side orientation; early objective setups, and jungle pathing tendencies if supported by reliable positional data.
- Map pressure, lane priority, split-pushing and siege effectiveness.
- Teamfight tendencies and how reliably teams convert fights into objectives.
- Lead conversion, closing efficiency and adaptability when the original game plan fails.
- Opponent-specific macro patterns, ideally measured with recent, pre-match information.

Macro features can be used to contextualize a draft matchup, rather than feeding future in-game realizations directly into a pregame predictor. We should only develop complex trajectory or fight definitions after establishing a robust baseline; the schema documents objective and kill events and player positions, but this doesn't establish reliable coverage for every proposed macro feature.

### Estimation

Start with a transparent regularized logistic baseline, then consider a Bayesian hierarchical logistic model with partial pooling. Add champion terms, then players and player-on-champion terms, then a limited set of composition interactions.

Estimate objective and state probabilities with suitable likelihoods (binary/multinomial outcomes, count distributions or continuous targets). For the first resilience model, use a small set of mutually exclusive gold-at-15-minute scenarios, estimate their prevalence and conditional win probabilities, then compare the implied marginal win probability with the direct pregame model. A coherent joint or multistate model can come later.

**Requirement:** every prediction should carry an honest breakdown of the contributions to it, available sample support and uncertainty. For additive logistic models, explain contributions on the log-odds scale or evaluate the change in predicted probability between specified alternatives; probability contributions are not necessarily additive.

### Model evaluation

Open question: how much of the result does the draft explain? Measure it on GRID data rather than relying on numbers quoted from papers.

- Context-only baseline (team and opponent strength estimated using past games, patch, league, side).
- Context + champions.
- Context + champions + players / player-on-champion adjustments.
- Add composition interactions.
- Add macro context if it improves out-of-sample performance.

Use chronological train/validation/test splits with entire series kept together; all rolling statistics must use only data available before the match. Compare log loss, Brier score and calibration for win and key objective probabilities, not just classification accuracy. For continuous targets, use appropriate error and interval coverage measures. Test scenario predictions separately, including rare-event support, rather than assuming a well-calibrated overall win model implies calibrated conditional outputs.

A few parameters with reliable evidence are more valuable than dozens of noisy interaction terms. The advertised dataset size is a warning against an overly ambitious model: once split by patch, role, league and player-champion combination, many cells may be sparse.

## Decision framework: an efficient draft frontier

A coach choosing the next champion faces a distribution of possible completed drafts, including opponent responses. We need to distinguish a fully specified evaluation of two compositions from recommendations during an incomplete draft.

Initially, compare complete drafts or a few explicit, legal completion scenarios. For more advanced live recommendations, estimate likely opponent/team completions from historical tendencies, marginalize win probability and risk across those completions, and expose sensitivity to the assumed response distribution. A ban removes an option; its value depends on how likely that option was and what alternatives the opponent retains.

For each feasible candidate pick, report:

- Estimated win probability and change versus the relevant baseline.
- Scenario/downside risk and change versus the baseline.
- Key objective exposures and role-specific trade-offs.
- Estimation uncertainty and sample support.
- Remaining Fearless Draft flexibility, when applicable.

Plot expected win probability against scenario risk. A candidate is Pareto-efficient if no available candidate offers at least as much winning potential with no more scenario risk and is strictly better in at least one dimension. This is the draft version of an efficient frontier.

The frontier is preferable to a single arbitrary score initially. An optional coach risk preference could subsequently select among candidates: U(D) = p(D) − lambda × sigma_scenario(D), with a clearly labeled risk measure and lambda in compatible units. This is a decision preference, not a factual prediction or an assertion that low volatility is always desirable. Series flexibility could become another constraint or dimension later. Do not collapse uncertainty, resilience and series risk into one number without explaining the weighting.

## Demo concept

A live draft board updates the risk profile as each pick or ban comes in:

- Estimated win probability, credible interval and change since the previous draft decision.
- Objective probabilities/counts and projected gold-advantage profile over game time.
- Conditional scenario table showing comeback potential, lead conversion and objective dependence, with sample support.
- A small set of candidate picks and their win-probability/risk trade-offs (the draft efficiency frontier).
- Historical precedent and opponent context, subject to data coverage.
- Fearless Draft eligibility tracking and remaining pool constraints.
- **Opponent panel (added by the owner, 2026-12-30).** Answers the coaching questions the category brief says judges look for: "What pick/ban tendencies repeat most often for this opponent?" and "How does the opponent's draft strategy shift in a Fearless Draft Game 3, 4, or 5 scenario?". For a chosen opponent: most frequent picks and bans (with counts and games), first-pick and first-ban priorities, side-dependent choices, and how these shift by game number in Fearless series, including how the shrinking pool changes their options. Descriptive counting over the opponent's recent games, shown with sample sizes (and the D-021 evidence tag where a comparison is made). Aggregates only, so it fits D-020's hosted demo. Small build cost (about half a day), high fit with the judges' brief.

It would add portfolio-style one-liners, such as "this pick hedges your early game", "you're doubling down on late-game risk", or "you can concede first dragon more comfortably with this comp." These expressions should be backed by explicit estimated scenario comparisons. The system could occasionally ask the coach for their intent: e.g., prioritize early pressure, play through bot, or preserve flexible options for a later game.

The Category 2 brief lists "Live Draft Winrate Impact" and "Data-Backed 'How to Win' Insights" as ways to stand out. This concept addresses both. The demo must show a decision that is useful specifically to Cloud9's coaches, rather than just a generic model dashboard. Use a real, permitted historical example with uncertainty and evidence where available.

## AI explanation layer (the cherry on top)

A built-in AI interface explains the risk profile in short one-liners, so coaches and other non-experts can read it quickly.

The design rules:

1. **The model calculates; the AI explains.** The AI receives the model's structured output, including each pick's change and its breakdown, and puts it into words. It never invents numbers or treats conditional associations as causal.
2. **Rules come first, and the AI improves on them.** Rule-based one-liners work offline. The AI adds smoother phrasing, answers to follow-up questions ("why is this risky?"), and combined effects across several picks.
3. **Uncertainty shows up in the wording.** For example: "Strong on paper, but only 9 pro games on this pick." This is an illustrative phrasing, not a real sample count.
4. **Latency.** Compute/calculate likely candidate changes in advance or cache reusable components, then keep the explanations short enough for live draft decisions. Measure latency rather than assuming a fixed timer across tournament formats.
5. **Data protection.** AI inputs should be restricted to authorized information. Default to synthetic inputs for cloud agent development and rule-based explanations for licensed data until the tool's terms and privacy settings have been checked. Use the organizer's AI policy and enable offered training/retention opt-outs.
6. **Coach interaction.** The coach may express an intended game plan, risk tolerance or priority. The AI translates that into explicit criteria or constraints for the model and asks for clarification if necessary; it should not silently alter model weights or generate an unsupported optimal pick.

### Inspiration and a second direction: language in, picks out

The AI-layer idea came from MongoDB's [movie recommendation engine with Hugging Face and Voyage AI](https://www.mongodb.com/company/blog/technical/building-a-movie-recommendation-engine-with-hugging-face-and-voyage-ai). The original notes identified its locally runnable `voyage-4-nano` embedding model (reported as Apache 2.0 in the original research; verify the model card before adoption). The key pattern is semantic retrieval using embeddings rather than an LLM generating recommendations.

How it carries over to drafting:

- **Language in, picks out.** A coach states an intent, e.g., "safe early game, outscale after 25 minutes." Convert the intent into concrete criteria (early deficit probability, late-game conditional resilience, etc.) and find candidates matching them. A text embedding can help interpret vague language; the actual numerical ranking should remain traceable to the explicit risk criteria.
- **Precedent search.** Each draft's risk profile is already a vector. Find comparable past professional drafts and show how they turned out, with the number of relevant examples. Historical similarity is supporting evidence, not proof of a causal effect.
- **Practical notes:** local open-weight embeddings can avoid API costs if their license allows use; a small dataset doesn't require a vector database. NumPy, scikit-learn or FAISS may be sufficient. Restrict the candidate pool by relevant patch/rules, league and role before similarity search where appropriate; handle small pools by widening filters transparently. Normalize numerical features so that one scale does not dominate the distance.
- The semantic AI component is a stretch goal, not a dependency for the statistical model or judge-accessible demo.

## Proposed build order (scope rather than commitments)

1. **Data audit and reproducible pipeline.** Inspect GRID events and snapshots, deduplicate event/undo semantics, resolve player/role/champion/team/patch IDs, validate game and series results, and build consistent labels in local ignored storage. Confirm actual data support before ranking targets.
2. **Baseline prediction.** Context-only then champion-layer win model, calibrated on chronological held-out games. Implement a reproducible training/evaluation script.
3. **Secondary outcomes.** First Blood, First Tower, first Dragon, Void Grubs, Herald, first Baron and gold-at-15 where coverage supports them; add Dragon Soul if reliable. Keep the initial display compact.
4. **Resilience prototype.** A gold-at-15 scenario partition with prevalence, conditional win probabilities, uncertainty and one or two objective-dependent scenarios. Demonstrate two alternative drafts and the trade-offs under common stress conditions.
5. **Player and composition effects.** Add only those adjustments and interactions supported by validation, and assess their incremental benefit. If time is tight, this step can start alongside the baseline and be kept deliberately small.
6. **Draft interface.** Implement correct pick/ban and Fearless eligibility, the opponent panel (tendencies and Fearless game-number shifts; in scope since 2026-12-30), compare a limited set of legal candidate completions, show the probability/risk frontier and produce rule-based explanations. Capture JetBrains usage as development progresses.
7. **Stretch goals.** More scenarios and downside measures, joint objective modeling, opponent-specific macro patterns, series opportunity cost, semantic intent interpretation and precedent retrieval, then an optional AI-powered explanation layer.

The minimum compelling demo is not a massive multi-output neural network. It is a working, calibrated model that shows two feasible draft decisions, their estimated winning potential and different exposure to one or more meaningful scenarios — and explains that difference to a coach.

## Constraints from the rules (checked 2026-12-19)

- **JetBrains tool required.** Build with at least one JetBrains IDE (PyCharm is the intended primary environment), JetBrains Air or Junie. Stage 1 is pass/fail on reasonable application of the tools and fit with the theme. The submission needs a tooling explanation; share safe project configuration from `.idea`, `.junie` or `.air` only where genuinely used, after checking for sensitive content.
- **External AI APIs are not categorically banned.** Third-party APIs, SDKs and data are allowed when their terms permit the use. The GRID license additionally requires choosing AI tools whose terms do not give their providers rights to publish, redistribute or train on the Data, and enabling offered training/retention opt-outs. An AI privacy toggle does not alone establish zero third-party retention.
- **Judges must be able to run it.** The project must be available for free testing through the judging period. Provide instructions for obtaining the licensed dataset from its official source, running local preprocessing/training and starting the app, plus a small synthetic demonstration or test fixture. Use rule-based explanations if an optional external AI service is unavailable; never commit keys.
- **Public, open-source repository.** Include a visible license file for our own code. Do not include or relicense proprietary GRID data. Review tracked files, including notebooks, logs and IDE/agent configuration.
- **Submission package:** demonstration video under three minutes on YouTube, methodology write-up, tooling explanation, and a working demo or a judge-accessible build with instructions.
- **Riot Games developer policies apply.** See [Riot's policies](https://developer.riotgames.com/policies/general).
- **Judging criteria, equally weighted:** technological implementation (including JetBrains tools), design, potential impact, quality of the idea and presentation.
- **Optional bonus ($1k):** Best AI-Powered Workflow Story. A dedicated `AI_SHOWCASE.md` can document actual JetBrains IDE/Air/Junie use, with permitted screenshots and verified examples.
- **Deadline:** January 12, 2027, 11:00 am Pacific Time. Judging runs January 27–February 3, and winners are announced around February 8, subject to organizer updates.

## Game-informed hypotheses (owner, 2026-12-28)

From the owner's knowledge of pro play, refined with a second AI. These are hypotheses, not facts; how each is tested is in `docs/research/PROPOSAL_2026-12-28.md` §3.

- **H1.** Compositions relying on scaling carries are more exposed to early-game punishment.
- **H2.** Compositions without enough engage struggle to capitalize on opponents' mistakes when behind.
- **H3.** Engage and crowd-control synergy contributes to recovery.
- **H4.** Some junglers depend disproportionately on their laners' performance.
- **H5.** Champion suitability is contextual: matchups, patch, interactions with other champions.
- **H6.** Team-champion and player-champion fit differ from general team or player strength.
- **H7.** Superior execution and team synergy may explain recovery independently of drafting.

Direction agreed the same day (`docs/research/DECISIONS.md` D-012): the primary risk objective is **downside resilience**, not symmetric volatility. Measures to compare: lower-tail conditional win probability, downside semideviation, expected shortfall. Downside is reported under the draft's own predicted state distribution and under a common reference distribution. The coach should eventually be able to set risk appetite without retraining the models. Stronger teams are not assumed to prefer riskier drafts.

## Open questions

- What is the actual usable sample for each outcome and how many games contain reliable state at 15 minutes?
- Which features distinguish champion strength from player, team, patch and league effects?
- Can a simple conditional risk model outperform descriptive scenario rates and remain calibrated on unseen games?
- How should we define the standardized stress scenarios and downside measures so that coaches find them meaningful?
- How should we handle incomplete drafts, flexible role assignments and the opponent's possible responses?
- Which data and model artifacts may the judges receive or reconstruct locally without violating the license?
- Can we get real coaching feedback on the decision criteria or validate usability with people familiar with professional drafting?

The working research question:

**Which available draft decision offers the best balance between winning potential, resilience to adverse game conditions and flexibility for subsequent games?**

## Review notes (Claude, 2026-12-19)

Suggestions on the notes above. Nothing here is decided; the owner chooses what to adopt.

### 1. Scope for the deadline

- About 24 days remain at the time of writing. Treat the "minimum compelling demo" above as the plan and everything else as a stretch goal.
- Suggested cuts for version 1: player-on-champion terms, composition interactions, the macro layer, Fearless opportunity cost, embeddings and precedent search, and most of the objective table. Keep the win, gold difference at 15 minutes, and at most one objective (first dragon or Void Grubs).
- Rough timeline:
  - **Dec 20–26:** data pipeline, context and champion baselines, and the go/no-go test below.
  - **Dec 27–Jan 2:** the resilience model.
  - **Jan 3–9:** draft board and rule-based explanations.
  - **Jan 10–12:** methodology write-up, video and buffer.

### 2. A continuous early-game scenario instead of bins

Splitting ~1,700 games into three gold-at-15 bins and estimating a draft-specific win rate in each asks a lot of the data. A champion's main effect on winning is already noisy; its effect *conditional on being behind* is an interaction and needs far more games. The likely failure is that partial pooling shrinks every draft to the same resilience, so differences between drafts disappear.

A more data-efficient version uses the gold difference at 15 minutes, G15, as a continuous scenario variable:

- **m(D):** expected G15 for the draft. How reliably it gets ahead early.
- **P(W = 1 | D, G15) = logistic(a(D) + b(D) · G15).** Here a(D) is the log-odds of winning from an even game, and b(D) is how strongly the win depends on the early lead: the draft's "beta" to the early game.
- **p(D) = E[logistic(a(D) + b(D) · G15)]** with G15 ~ N(m(D), s²). Coherent with the scenario decomposition by construction.

An early-game comp would show high m and high b; a scaling comp, low b and a higher a. The scenario table and standardized stress test come from evaluating the curve at fixed points (for example G15 = −2,000, 0, +2,000). Every game contributes to every parameter, and each champion needs only one extra pooled term. D must include both teams' drafts, since a comp only scales relative to its opponent. The normal distribution for G15 is an assumption to check against the data (snowballing may give heavy tails).

### 3. A go/no-go test in week 1

Compare held-out log loss (chronological splits, series kept together) between (i) one shared slope b and (ii) a slope that varies with the draft through pooled champion terms. If (ii) doesn't improve on (i), tell the resilience story at a coarser level, such as champion classes or game-length tendencies. Also confirm how many games have a usable gold state at 15:00 (open question 1).

### 4. Team strength first

In pro play, a champion's win rate partly reflects which teams pick it. The context-only baseline (team and opponent strength from earlier games) should be the first model, with champion terms measured on top of it.

### 5. What the data audit already shows (`docs/DATA.md`)

- No ward events, so vision-based macro features are not possible.
- Gold and XP appear in state snapshots, so G15 looks feasible; per-game coverage still needs confirming.
- Every multi-game series in the data was Fearless (inferred from no champion repeats).
- The 2025 and 2026 rule changes split an already small sample. A season term within one pooled model is likely better than separate models.

### 6. Presentation

- One headline for coaches: "Two drafts at 55%, and one of them only wins from ahead."
- The win-probability vs. scenario-risk frontier is the main visual.
- A real Cloud9 example would be strongest; check §7 of the data license before showing team names or logos.

### 7. JetBrains from day one

All project code needs to be visibly built in PyCharm, Air or Junie from the first pipeline step, not from step 6. Keep a running log of how each tool was used; it feeds the tooling explanation and a possible `AI_SHOWCASE.md`.
