# Project ideas: draft as a risk exercise

Working notes, last updated 2026-12-18. Nothing here is built yet.

## Context

- **Hackathon:** Cloud9 x JetBrains "Sky's The Limit" Hackathon 2026 ([Devpost](https://cloud9.devpost.com/), [rules](https://cloud9.devpost.com/rules), [submission specifics](https://cloud9.devpost.com/details/submission-specifics)).
- **Category:** 2 (LoL), Macro Scouting & Draft Management System.
- **Users:** Cloud9's League of Legends coaches. Treat the tool as decision support for the draft, not as betting odds.
- **Data:** official pro-play esports data from GRID ([starter repo](https://github.com/cloud9esports/stl-hackathon-2026-grid-starter)). It's optional. Its license was checked on 2026-12-19: hackathon use only, and the data and anything derived from it must never be committed. See `CLAUDE.md` for the full rules.

## Core idea

League of Legends ends in one of two outcomes: win or lose. The goal is to "price" the likelihood of each, the way a market prices risk, based on:

- the champions,
- the players,
- the compositions,

each taken alone and also combined. The draft then becomes a risk exercise: every pick and ban changes the team's risk profile.

## Secondary objectives

The same treatment applies to the smaller objectives during a game:

- First Blood
- First Tower
- Void Grubs
- Dragons
- Baron Nashor

These are linked to the final result. Some comps are built to win early objectives and give up late ones. It helps to think of them as side bets on the main outcome, which is where the pricing metaphor fits best.

## What "risk" means here

A single win/lose outcome with probability *p* has variance *p(1−p)*, which tells you nothing new. The useful risk sits in three places:

1. **Uncertainty about *p*.** A pocket pick with 12 games behind it and a meta pick with 2,000 games are different bets, even if both show 55%. Show ranges, not single numbers.
2. **How risk is spread over the game.** Plot win probability against game time. An early-game comp and a scaling comp can have the same overall win chance but opposite curves.
3. **How outcomes move together.** Track how the objectives correlate with each other and with the win.

Fearless Draft adds a fourth: across a series, each game uses up part of the champion pool, so the risk carries over from game to game.

## Modeling direction (tentative)

- Use a Bayesian model with partial pooling, so that small samples are pulled toward an average. Its terms would be:
  - a baseline per champion,
  - an adjustment per player and per player-on-champion,
  - a few pairwise synergy and counter terms, rather than full five-champion comps.
- Model each objective separately, or use one model with several outputs.
- **Requirement:** every prediction carries a breakdown of what contributed to it, so the AI layer below has something true to explain.
- Open question: how much of the result does the draft explain? Measure it on GRID data by comparing a model that sees only champions with one that also sees players. Don't rely on numbers quoted from papers.

## Demo concept

A draft board where every pick or ban updates the risk profile live:

- win probability, with a confidence range,
- a win-probability curve over game time,
- the probability of each objective.

It would add portfolio-style one-liners, such as "this pick hedges your early game" or "you're doubling down on late-game risk."

The Category 2 brief lists "Live Draft Winrate Impact" and "Data-Backed 'How to Win' Insights" as ways to stand out. This concept covers both.

## AI explanation layer (the cherry on top)

A built-in AI interface explains the risk profile in short one-liners, so coaches and other non-experts can read it quickly.

The design rules:

1. **The model calculates; the AI explains.** The AI receives the model's structured output, including each pick's change and its breakdown, and puts it into words. It never invents numbers.
2. **Rules come first, and the AI improves on them.** Rule-based one-liners work offline and can't make things up. The AI adds smoother phrasing, answers to follow-up questions ("why is this risky?"), and combined effects across several picks.
3. **Uncertainty shows up in the wording.** For example: "Strong on paper, but only 9 pro games on this pick."
4. **Latency.** A pro draft allows about 30 seconds per pick, so compute the risk changes for likely candidates in advance and keep the AI's output short.

### Inspiration and a second direction: language in, picks out

The AI-layer idea came from MongoDB's [movie recommendation engine with Hugging Face and Voyage AI](https://www.mongodb.com/company/blog/technical/building-a-movie-recommendation-engine-with-hugging-face-and-voyage-ai). That engine embeds a free-text "mood" with `voyage-4-nano`, an open-weight model under the Apache 2.0 license. It then runs a vector search over movie plots to find matches. It uses no LLM to generate text; the whole thing is semantic search.

How it carries over to drafting:

- **Language in, picks out.** This mirrors the AI layer above, which goes from numbers to words. A coach states an intent, such as "safe early game, outscale after 25 minutes." The tool then finds candidate picks or past drafts that match that risk profile.
- **Precedent search.** Each draft's risk profile is already a vector, so similar drafts can be found without any text. The tool would surface the closest past pro drafts and how they turned out. That's evidence a coach can check, and the brief asks for exactly that.
- **Practical notes:**
  - An open-weight embedding model runs locally, so judges can test for free and no API key is needed.
  - A few thousand pro games don't need a vector database; numpy or FAISS is enough.
  - Filter by patch or league *before* the search. Filtering afterwards can leave few or no results.
  - The article notes that vague queries match weakly, so turn intents into concrete descriptions first.

## Constraints from the rules (checked 2026-12-18)

- **JetBrains tool required.** You must build with at least one: a JetBrains IDE (for example PyCharm or WebStorm), JetBrains Air, or Junie. Stage 1 of judging is a pass/fail check that the tools were "reasonably applied". The submission also needs a tooling explanation, and the rules encourage committing the `.idea` / `.junie` / `.air` folders.
- **External AI APIs are not banned.** Third-party APIs, SDKs and data are allowed if we hold the necessary rights and follow their terms.
- **Judges must be able to run it.** The project has to be available for testing "free of charge and without any restriction" until judging ends (Feb 3, 2027). An AI layer that depends on a paid API key needs to stay running for judges, or fall back to the rule-based lines. Never commit keys.
- **Public, open-source repository.** It needs a visible license file.
- **Submission package:** a demo video under 3 minutes on YouTube, a methodology write-up, a tooling explanation, and a working demo link or a build judges can access.
- **Riot Games developer policies apply.**
- **Judging criteria, equally weighted:** technological implementation (including use of JetBrains tools), design, potential impact, quality of the idea, and presentation.
- **Optional bonus ($1k):** Best AI-Powered Workflow Story, for example an `AI_SHOWCASE.md` on how JetBrains AI tools were used to build the project.
- **Deadline:** January 12, 2027, 11:00 am Pacific Time. Judging runs Jan 27 – Feb 3, and winners are announced around Feb 8.

## Open questions

- What the GRID data contains beyond its README: whether it has wards and gold/XP over time, how often positions are sampled, and which series were Fearless. The README lists 1,741 games and objective events with timestamps.
- Which JetBrains tool(s) to use and how to show their use.
- Which AI provider to use, and how to keep it running for judges.
