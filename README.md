# LoL Hackathon

A League of Legends hackathon project, built in public.

## Stage 0: feed validation

Keep the GRID starter repository **outside** this project, alongside it. The script reads
`STL_DATA_DIR` if set; otherwise it uses the sibling folder
`stl-hackathon-2026-grid-starter`. It reads compressed feeds line by line and writes its
results only to the ignored `derived/` folder. Never commit or share the input data or the
generated tables, even in a private repository.

In PyCharm, select the project's `.venv` Python interpreter. In its Terminal, install the
dependencies once:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If the data is not in the default sibling folder, add `STL_DATA_DIR` to the environment
variables in the PyCharm run configuration, with the path to the data repository as its value.
Then right-click `src/build_tables.py` and select **Run 'build_tables'**. Alternatively,
run this in the PyCharm Terminal:

```powershell
.\.venv\Scripts\python.exe src\build_tables.py
```

Review `derived/data_quality_report.json`, `derived/exclusion_log.csv`,
`derived/feed_diagnostics.csv`, and `derived/draft_counts.csv` before using the data.
The five parquet tables and per-game coverage, consistency and quality flags are also in
`derived/`. A game with `analysis_eligible = false` is not suitable for analysis without
review; incomplete drafts are flagged separately, not automatically excluded. No cutoff
is imposed on snapshot age. Gold is total earned, and each grid field has its own age;
the 15-minute report uses the older team's gold reading.
Games whose clocks move backward are flagged for timing review; the grid never moves a
later event earlier than the highest game time already observed. The gold-target
`review_required` flags also account for availability and final gold consistency.
Checkpoint differences are flagged by field for the whole feed session; they require
investigation before relying on the affected fields.

Roles, draft phases, and rule regimes are not inferred at this stage. They remain empty
until a defensible method is established. Player associations in the draft table are
after-game outcomes, not information available at the time of the pick.

To run the tests using synthetic data only, use:

```powershell
.\.venv\Scripts\python.exe -m pytest src\test_build_tables.py -q --basetemp=derived\test_tmp
```

## Run the v0 board

The v0 board is a deliberately crude draft page that runs on this computer only. It reads
the tables in `derived/`, so run Stage 0 first. In the PyCharm Terminal:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src\app.py
```

Then open the address it prints (`http://localhost:8501`) in a browser.
