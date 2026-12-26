# F0: Environment check — result

Run: 2026-12-26 · Code: `derived/research/F0/env_check.ipynb` · Seed: n/a · Verdict: done

## What ran
Checked `.venv` (Python 3.13.5) on branch `v0.1` against the package list in `docs/research/BRIEF_F_GROUNDWORK.md`, ran `pip install --dry-run` for the four missing packages (`seaborn`, `scipy`, `statsmodels`, `scikit-learn`), obtained the owner's approval, installed them into `.venv`, pinned all project and Jupyter packages in `requirements.txt`, and ran a verification notebook (`derived/research/F0/env_check.ipynb`) inside PyCharm using the `.venv` kernel.

## Results
- **Existing packages confirmed in `.venv`:** `numpy==2.5.5`, `pandas==3.1.2`, `pyarrow==26.0.1`, `matplotlib==3.11.2`, `zstandard==0.26.0`, `pytest==9.2.0`, `streamlit==1.68.0`, `jupyter==1.1.1`, `jupyterlab==4.7.0`, `notebook==7.7.0`, `ipykernel==7.4.0`.
- **Dry-run impact on existing packages:** 0 existing packages upgraded, downgraded, or removed.
- **Installed after owner approval:** `seaborn==0.13.2`, `scipy==1.18.1`, `statsmodels==0.15.0`, `scikit-learn==1.10.0` (plus 7 transitive dependencies: `cloudpickle==3.1.3`, `formulaic==1.2.2`, `interface-meta==2.0.1`, `joblib==1.6.0`, `patsy==1.0.3`, `threadpoolctl==3.8.0`, `wrapt==2.6.0.dev1`).
- **PyCharm notebook check:** `derived/research/F0/env_check.ipynb` executed cleanly in PyCharm with kernel `C:\Users\57301\Claude Code\LoL Hackaton\.venv\Scripts\python.exe` (Python 3.13.5) and imported all 10 verified packages without error.
- **`requirements.txt`:** updated with pinned versions for all 15 top-level data, modeling, app, test, and Jupyter packages.
- **Games analyzed:** 0 (environment check only; no data read).

## Follow-up (2026-12-26, Claude, owner approved)
`wrapt` had come in as the pre-release `2.6.0.dev1` (required by `formulaic`, a dependency of `statsmodels`). Replaced with the stable `wrapt==2.5.2` and pinned it in `requirements.txt`. Afterwards: `pip check` reports no broken requirements, all packages import, and the 21 existing tests pass.

## Verdict
Environment is ready for groundwork experiments F1–F4 and Track A notebooks in PyCharm using `.venv`.

## What it changes
- `requirements.txt` now pins the full research environment including Jupyter and the four newly installed statistical/ML packages.
- Unblocks F1 (Vault and folds) as the next step.

## JetBrains tools used
Executed and verified `derived/research/F0/env_check.ipynb` directly inside PyCharm 2026.3.1 using the `.venv` Jupyter kernel via Junie's IDE notebook integration.
