# Guidelines for Junie

A hackathon project: a League of Legends draft tool that treats each pick as a risk decision, built for the Cloud9 x JetBrains "Sky's The Limit" Hackathon (deadline January 12, 2027).

> **Status 2026-12-30 (`docs/research/DECISIONS.md` D-019):** Junie's JetBrains AI credits ran out during C0. Claude now writes the project code and the owner runs it in PyCharm. These guidelines still bind whoever writes the code; if credits return, Junie picks up from the latest brief.

## Read first

- [ ] Read `CLAUDE.md` (project context, rules, status) before starting a task.
- [ ] Research work happens on branch `v0.1`. Read `docs/research/PROTOCOL.md` (binding evaluation rules) and `research/README.md` (how experiments are run and recorded). `docs/research/RESEARCH_PLAN.md` lists the experiments; `docs/METHODOLOGY.md` is background, and its §19 stage order no longer applies.
- [ ] Never switch to or change branch `v0` or tag `v0-benchmark`: v0 is frozen as the benchmark.
- [ ] The owner is an economist and statistician who is new to programming. Explain each step in plain words, and say what to click or run in PyCharm.
- [ ] Don't commit or push anything until the owner has reviewed it.

## Data license: hard rules (breaking them can disqualify the project)

The data is the GRID esports dataset, licensed only for this hackathon.

- **Never copy the data into this project, and never commit or push the data or anything derived from it.** That includes `.zst` and `.jsonl` files, copies of the `meta/` CSVs, extracted tables, caches, databases and fitted models.
- Read the data from where it lives: the path in the `STL_DATA_DIR` environment variable, defaulting to `../stl-hackathon-2026-grid-starter`.
- Write all generated tables and files to `derived/`, which git ignores.
- Stream the compressed `.zst` files line by line. Never decompress them all at once; uncompressed they are 50 to 150 times larger.
- Notebooks: show only aggregates (counts, rates, charts), never raw rows. Clear outputs before any commit.
- Aggregate results and charts may be committed (in `RESULT.md`, `FINDINGS.md`). Rows, extracts, lists of series or game IDs, and fitted models may not; they go in `derived/`.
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
- Pipeline code goes in `src/`. Shared research code (splits, as-of features, metrics, benchmarks) goes in `src/research/`. Each experiment's code and write-up go in its own folder `research/<ID>_<name>/`, its outputs in `derived/research/<ID>/`.
- Games are assigned to the vault and folds only by `src/research/splits.py`. Pregame features only come from `src/research/asof.py`. Don't score anything on the vault.
- Don't change `src/app.py` or `src/pricing_v0.py`; research code may import from `pricing_v0.py` but not edit it.

## Working style

- Small, targeted changes. If something is unclear, ask before assuming.
- Report every number with the count of games behind it.
- Logic goes in tested `.py` files in `src/research/`. The runner for an experiment is a notebook whenever the owner needs to look at results or decide (Track A, F2, F3, B and C results); `run.py` only for behind-the-scenes steps.
- Exploration notebooks are for the owner to run and change: follow the notebook conventions in `research/README.md` (parameters cell, small cells with Markdown, level and denominator on every output, `INCLUDE_VAULT = False` for anything with an outcome, no raw rows).
- Every count says whether it counts games, teams or picks. Never treat the two team rows or ten pick rows of a game as independent observations (`docs/research/PROTOCOL.md` §1a).
- Write an experiment's `PLAN.md` and stop for the owner's review before running it. Record null and failed results the same way as successes.
- Don't state figures from memory as fact. Measure them on the data or say they're unverified.
