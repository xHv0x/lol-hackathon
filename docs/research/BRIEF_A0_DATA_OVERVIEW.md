# Brief for Junie: A0, data overview notebook

Written 2026-12-26 from the owner's Track A prompt. Branch **`v0.1`**. Run it **after the groundwork** (F0–F4 in `BRIEF_F_GROUNDWORK.md`), so the vault flags and fold assignment exist.

This is a research environment, not an application. The owner will explore the data in this notebook, with your help. The notebook is the deliverable; it should be pleasant to run cell by cell and change.

## How to use this brief (owner)

> Read docs/research/BRIEF_A0_DATA_OVERVIEW.md and build the A0 notebook. Then show me how to open and run it in PyCharm, and stop.

Run it, explore, and discuss the findings with Claude or Junie **before** any next notebook is started.

## Rules (Junie)

- Read `CLAUDE.md`, `.junie/AGENTS.md`, `docs/research/PROTOCOL.md` (especially §1a, levels of observation, and §3, vault rule for exploration), `docs/research/RESEARCH_PLAN.md`, `docs/DATA.md` and `research/README.md` (notebook conventions).
- **Don't** train models, change `src/pricing_v0.py` or `src/app.py`, or change or rewrite the tables in `derived/`. Read them only.
- Don't install anything without the owner's yes (F0 should already have settled the packages).
- **No raw rows** in any output: structure through column types, null counts and key checks; content through aggregates. No `head()` or `sample()` of real data.
- Shared helpers (loading the tables with the vault and fold flags joined, standard plots with counts) go in `src/research/`, with tests on made-up data.

## The notebook: `notebooks/A0_data_overview.ipynb`

**Setup cells:** imports; load all tables once; join the fold assignment from `derived/research/splits/`.

**Parameters cell**, read by every later cell:

```python
UNIVERSE = "state"          # "state" (analysis_eligible) or "draft" (draft_eligible)
INCLUDE_VAULT = False       # True only for views with no outcome (PROTOCOL §3)
LEAGUE_GROUPS = ["LCK", "LEC", "LCS", "LTA"]
SEASONS = [2025, 2026]
INCLUDE_FLAGGED_CLOCK = True
MIN_SUPPORT = 20            # games, for sparsity views
HORIZON_MIN = 15            # minute, for state coverage views
```

**Sections.** Each one: a Markdown cell (what it measures, why it matters for the project), then small cells that run on their own after setup. Every table and chart states its **level** (game / team / pick), its **count and denominator**, and whether vault games are in.

1. **Tables and how they connect.** For each table: rows, columns, column types, the key, which level it is (game, team, team-minute, pick, player, event). A diagram or table of the joins. Key uniqueness and orphan checks (reuse F1's). Also write this as a data dictionary, `docs/research/TABLES.md` (table, level, key, columns with type and meaning, known gaps), with no data values in it.
2. **Game counts and eligibility.** From all valid games down to the State and Draft universes, with the count lost at each step and why (a waterfall table or chart).
3. **Missing values, duplicates and coverage.** Null share per column per table, highlighting fields that are completely empty (roles, phase, rule regime, unless F2 has filled roles). Duplicate keys.
4. **Games across time, leagues, teams and patches.** Games per month by league group (stacked); league group × season table; games per team (with roster changes noted); games per patch, with patch read as text. Mark the vault windows on the time chart.
5. **Champion and player representation.** Picks and bans per champion (pick level, also shown as distinct games); share of champions below `MIN_SUPPORT`; games per player; games per player-champion pair (distribution, median, share ≥ 10). These are counts, so vault games may be included when `INCLUDE_VAULT` is True.
6. **Minute-level and objective coverage.** Share of games with a gold reading at each minute; staleness at 10, 15 and 20 minutes; game duration distribution (how many games are still running at each minute); objectives per game by type and rule regime (2025 vs. 2026 objectives such as Atakhan).
7. **Data quality flags.** Prevalence of each flag in `quality_flags.parquet`, overall and by league group and season; how often flags occur together.

**End with a "What we found" Markdown cell** left for the owner to fill in during the discussion, and a short `research/A0_data_overview/RESULT.md` summarizing the aggregate findings.

## Show the owner how to run it

Plain steps: how to open the notebook in PyCharm, how to pick the `.venv` interpreter as the kernel, how to run one cell and all cells, how to change a parameter and re-run, and how to clear outputs before a commit.

**Done when:** every cell runs top to bottom without errors on the real tables, the counts in sections 2–7 match the Stage 0 report and `docs/DATA.md` (any difference explained), and nothing in the output shows a raw row.
