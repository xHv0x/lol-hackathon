# v0 brief for Junie: a draft board that runs on this computer

Written 2026-12-21. **Goal: something clickable by the end of one day.** The numbers are allowed to be bad. The board has to work.

## How to use this brief (owner)

Work through the four steps in order, one Junie request per step. For example:

> Read docs/V0_BRIEF.md and do step 1 only. Then stop and tell me how to check it.

Look at the result before asking for the next step. When the day ends, stop, however ugly it is.

## Rules (Junie)

- Do only the step you are asked for. Don't add features that aren't listed here.
- For this task, this brief overrides the run order in `docs/METHODOLOGY.md`. The data license rules in `.junie/AGENTS.md` still apply in full.
- Runs on this computer only. Don't deploy it, and don't commit or push.
- Read the existing tables in `derived/`. Don't change `src/build_tables.py`, and don't write any new data files. Calculate everything when the app starts and keep it in memory.
- Don't use team, league or game logos, or champion art. Champion names as text are enough.
- Call the numbers "win chance", never "odds". This is decision support for coaches, not betting.

## What it does

A web page on this computer shows a blue side and a red side. You click through the 20 bans and picks. After each one, three numbers update for each team:

1. **Win chance**
2. **Behind at 15**: the chance of having less gold than the opponent at 15 minutes
3. **Win chance when behind**: the chance of winning once behind at 15

## Files

| File | Purpose |
|---|---|
| `src/pricing_v0.py` | The engine. No screen code. |
| `src/test_pricing_v0.py` | Tests. |
| `src/app.py` | The board. No calculations. |
| `.streamlit/config.toml` | Keeps the page private to this computer. |

**The most important design rule:** the board gets all its numbers from `price_draft` and the champion list from `list_champions`. Later we'll replace the engine without touching the board.

```python
list_champions() -> list[str]
price_draft(blue_picks: list[str], red_picks: list[str]) -> dict
```

`price_draft` returns this for `"blue"` and `"red"`, and must work with zero to five picks per side:

```python
{
    "win": 0.5233,
    "behind_15": 0.4650,
    "win_when_behind": 0.2987,
    "contributions": [
        {"champion": "...", "games": 0, "win_change": 0.0},
    ],
}
```

## Step 1: the engine

**Games to use.** Join tables on `series_id`, `session`, `game_id`. Keep games where `draft_eligible` is true in `quality_flags.parquet`. That should be **1,628 games**.

**Inputs**
- Picks: `draft_actions.parquet`, rows where `action_type` is `pick`. Use `side` and `champion_name`.
- Winner: `winner_team_id` against `blue_team_id` in `games.parquet`.
- Gold at 15: `state_grid.parquet`, rows where `minute` is 15, column `gold`. A team is behind if its gold is lower than the opponent's.

**Ratings.** Give each champion three ratings, all made the same way. Every pick counts as one row, seen from that champion's own team.

```
adjusted rate = (successes + 100 * average) / (rows + 100)
rating        = logit(adjusted rate) - logit(average)
```

| Rating | Success means | Rows used | Average |
|---|---|---|---|
| win | team won | all picks | mean over those rows |
| behind | team was behind at 15 | all picks | mean over those rows |
| recovery | team won | only picks where the team was behind at 15 | mean over those rows |

A champion with no data gets a rating of 0.

**Prices.** Here `blue` and `red` mean the sum of that side's ratings, and `inv_logit` turns the result back into a probability.

```
blue win             = inv_logit(logit(blue win rate)        + 0.5 * (blue win ratings - red win ratings))
blue behind_15       = inv_logit(logit(blue behind rate)     + 0.5 * (blue behind ratings - red behind ratings))
blue win_when_behind = inv_logit(logit(recovery average)     + 0.5 * blue recovery ratings)
red win_when_behind  = inv_logit(logit(recovery average)     + 0.5 * red recovery ratings)
red win              = 1 - blue win
red behind_15        = 1 - blue behind_15
```

**Contributions.** For each picked champion, `win_change` is its team's win chance with the champion minus the same number with that champion removed. `games` is how many picks it has in the data.

**Expected answers** (from an independent calculation on 2026-12-21; match within 0.001):

| Draft | Side | Win | Behind at 15 | Win when behind |
|---|---|---|---|---|
| Empty board | Blue | 0.5233 | 0.4650 | 0.2987 |
| Empty board | Red | 0.4767 | 0.5350 | 0.2987 |
| Example | Blue | 0.5321 | 0.5061 | 0.3357 |
| Example | Red | 0.4679 | 0.4939 | 0.3004 |

Example draft. Blue: Xin Zhao, Ezreal, Azir, Rell, Taliyah. Red: Rumble, Corki, Alistar, Rakan, Ambessa.

**Done when:** the tests pass, including the table above. If the numbers don't match, say so and stop. Don't adjust the formula to make them fit.

## Step 2: the board

Use Streamlit. Add it to `requirements.txt` and install it in `.venv`. On 2026-12-21 a trial run showed that version 1.68.0 installs without changing the existing packages.

Create `.streamlit/config.toml`, so that other devices on the network can't open the page and no usage statistics are sent:

```toml
[server]
address = "localhost"

[browser]
gatherUsageStats = false
```

**Draft order when blue starts** (B = blue, R = red):

| Phase | Order |
|---|---|
| Bans 1 | B R B R B R |
| Picks 1 | B R R B B R |
| Bans 2 | R B R B |
| Picks 2 | R B B R |

Add a "Which side starts?" choice. If red starts, swap B and R throughout. Changing it resets the board.

**On the page**
- Whose turn it is, and whether it's a ban or a pick.
- A searchable champion list, without the champions already picked or banned.
- Each side's bans and picks.
- The three numbers for each side.
- **Undo** and **Reset** buttons.
- This notice at the top: "v0: deliberately crude. Based only on champion averages. Not for real draft decisions."

**Done when:** you can complete all 20 steps, undo back to the start and reset, without an error.

## Step 3: explanation and suggestions

- **What each pick added:** a small table per side from `contributions`: champion, games, change in win chance in percentage points.
- **One sentence per side**, from a fixed template with no AI: "Blue has a 53% win chance. It is behind at 15 in 51% of games and wins 34% of those."
- **Suggestions**, on pick turns only: the five available champions with the highest win chance for the team picking, showing all three numbers and the games count. Skip champions with fewer than 50 games. Get the numbers by calling `price_draft` with each candidate added.

**Done when:** the sentence, the table and the three numbers agree with each other.

## Step 4: finish

- Add a short "Run the v0 board" section to `README.md` with this command:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src\app.py
```

- Run all the tests.
- Save a screenshot of a finished draft to `derived/`.

## Left out on purpose

Roles, players, team strength, patches, synergies, counters, Fearless, objectives, the AI layer, and the clock investigation.

## Known flaws, to fix after v0

- **It barely beats knowing nothing.** Trained on the oldest 1,302 games and tested on the latest 326, its log loss on wins was 0.687, against 0.690 for always quoting blue side's average (lower is better). A gap that small, on one split, could be luck.
- **The suggestions hardly react to the board.** Ratings simply add up, so the ranking stays the same apart from champions already taken.
- **The three numbers don't reconcile.** They're calculated separately. The real model should satisfy win = sum over scenarios of (chance of the scenario × win chance within it).
- **"Behind" means any gold deficit.** The methodology compares teams at the same fixed deficit.
- **Champion ratings partly reflect which teams pick them,** because team strength isn't included.
- **382 of the 1,697 valid games have gold readings still flagged for review.** v0 uses the ones in its 1,628 games anyway.
