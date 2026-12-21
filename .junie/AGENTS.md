# Guidelines for Junie

A hackathon project: a League of Legends draft tool that treats each pick as a risk decision, built for the Cloud9 x JetBrains "Sky's The Limit" Hackathon (deadline January 12, 2027).

## Read first

- [ ] Read `CLAUDE.md` (project context, rules, status) and `docs/METHODOLOGY.md` (the analysis plan, with the stage-by-stage EDA order in §19) before starting a task.
- [ ] The owner is an economist and statistician who is new to programming. Explain each step in plain words, and say what to click or run in PyCharm.
- [ ] Don't commit or push anything until the owner has reviewed it.

## Data license: hard rules (breaking them can disqualify the project)

The data is the GRID esports dataset, licensed only for this hackathon.

- **Never copy the data into this project, and never commit or push the data or anything derived from it.** That includes `.zst` and `.jsonl` files, copies of the `meta/` CSVs, extracted tables, caches, databases and fitted models.
- Read the data from where it lives: the path in the `STL_DATA_DIR` environment variable, defaulting to `../stl-hackathon-2026-grid-starter`.
- Write all generated tables and files to `derived/`, which git ignores.
- Stream the compressed `.zst` files line by line. Never decompress them all at once; uncompressed they are 50 to 150 times larger.
- Notebooks: show only aggregates (counts, rates, charts), never raw rows. Clear outputs before any commit.
- Before every commit, run `git diff --cached --name-only` and check the list. Never use `git add -A` or `git add .`.
- No commercial or betting use.

## Data facts that cause bugs

- Picks and bans come **before** each game's `series-started-game` event. Attach them to the next game.
- Use the in-game clock (`games[].clock.currentSeconds`), not wall-clock time, which includes pauses.
- Read `patch` as text: "15.1" and "15.10" are different patches.
- Join on IDs, not names; some names have trailing spaces.
- State updates are partial: a missing field means "unchanged", not "deleted".
- Filter on `session_valid`. Series 2885343 has two sessions; only session 1 counts.
- When reconstructing a draft decision, use only what was known at that pick. Keep the role a champion was played in separate from the roles still possible when it was picked.

## Environment

- Windows, PyCharm, Python 3.13 in `.venv` (has `zstandard` and `pandas`; add packages to it as needed).
- Pipeline code goes in `src/`, exploration notebooks in `notebooks/` (`01_...`, `02_...`, numbered by EDA stage).

## Working style

- Small, targeted changes. If something is unclear, ask before assuming.
- Report every number with the count of games behind it.
- Don't state figures from memory as fact. Measure them on the data or say they're unverified.
