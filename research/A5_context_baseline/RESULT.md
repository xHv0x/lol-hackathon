# A5: Context baseline (team strength) — result

Run: 2026-12-28 (`2026-12-28T13:27:45Z`, after `PLAN.md`) · Code: `src/research/ratings.py`, `src/research/asof.py`, `research/A5_context_baseline/run.py`, `research/A5_context_baseline/A5_context.ipynb` · Seed: `42` (2,000 paired whole-series bootstrap resamples) · Verdict: **inconclusive**

## What ran

1. Wrote `research/A5_context_baseline/PLAN.md` first (copied from `docs/research/BRIEF_A5_CONTEXT_BASELINE.md`), before running any code on the data.
2. Implemented as-of Team Elo (M3), Lineup Elo (M4), empirical-Bayes shrunk side term (M2), and combined context model (M5) in `src/research/ratings.py`, registered `team_elo` and `lineup_elo` in `src/research/asof.py` (`compute_all_asof_features`), and verified all unit tests and future-shuffle leakage tests in `src/research/test_ratings.py` and `src/research/test_asof.py`.
3. Executed `research/A5_context_baseline/run.py`:
   - **Phase 1 (Tuning only, Blocks 3–5, Draft universe, n = 447 games, 210 series, all 2025):** tuned M2 shrinkage `m ∈ {10, 25, 50, 100, 200, 500, 1000, inf}` and M3/M4 `K ∈ {8, 16, 24, 32, 48, 64} × r ∈ {0, 0.25, 0.5, 0.75}`, and selected the winning context model strictly by lowest pooled tuning log loss.
   - **Selected & frozen on tuning:** M2 `m* = 100`, M3 `K* = 32, r* = 0`, M4 `K* = 24, r* = 0`, M5 base = `M4`, and **overall best context model = M4 (Lineup Elo)**.
   - **Phase 2 (Confirmation once, Blocks 6–9, Draft universe, n = 580 games, 258 series, 2025–2026):** scored M0–M5 once with all constants and model choice frozen.
   - **Phase 3 (Secondary check, State universe, n = 588 confirmation games, 258 series):** scored M0–M5 with the exact same frozen constants.
   - Saved git-ignored outputs to `derived/research/A5/` (`ratings_asof.parquet` covering all 1,697 State games, `predictions_M0..M5.parquet` for dev blocks only, and `summary.json`). **Vault games were never scored and vault outcomes were never read** (vault rows in `ratings_asof.parquet` use only non-vault games strictly before each league group's vault window start).
4. Built `research/A5_context_baseline/A5_context.ipynb` (with shared plotting helpers in `src/research/plotting.py`), verified all cells execute cleanly, and cleared all saved outputs.
5. **Deviations from `PLAN.md`:** None.

## Results

All tables below are at the **game level** (`1` row per game) in the **Draft universe** (`draft_eligible == True`; denominators = 447 tuning games / 580 confirmation games; **vault excluded**), except Section 5 which reports the **State universe** secondary check (588 confirmation games). F4's `v0_retrained` is included as a reference benchmark (`PROTOCOL.md` §6).

### 1. Tuning folds summary (Blocks 3–5, Draft universe, n = 447 games, 210 series, 2025 only)

| Model | Frozen constants (from tuning) | Games (series) | Log loss | Brier | Cal. intercept | Cal. slope | Outside 40–60% |
|---|---|---:|---:|---:|---:|---:|---:|
| M0 (`constant_50`) | — | 447 (210) | 0.6931 | 0.2500 | n/a | n/a | 0.0% |
| M1 (`blue_side_rate`) | — | 447 (210) | 0.6895 | 0.2482 | +1.7572* | -10.3638* | 0.0% |
| M2 (`shrunk_side`) | `m* = 100` | 447 (210) | 0.6888 | 0.2478 | +0.0737 | 0.7675 | 0.0% |
| M3 (`team_elo`) | `K* = 32, r* = 0` | 447 (210) | 0.5972 | 0.2053 | +0.1371 | 0.9234 | 70.5% |
| **M4 (`lineup_elo`, selected best)** | **`K* = 24, r* = 0`** | **447 (210)** | **0.5962** | **0.2048** | **+0.1450** | **0.9026** | **70.5%** |
| M5 (`M4 + M2 side + game#`) | `M4 + m* = 100` | 447 (210) | 0.6028 | 0.2072 | +0.2156 | 0.8862 | 67.1% |
| *Ref: F4 `v0_retrained`* | *(F4 benchmark)* | 447 (210) | 0.6850 | 0.2460 | -0.0230 | 1.2301 | — |

\* M1 is constant within each block and barely varies across blocks, so its logistic calibration slope is uninformative (read as n/a).

### 2. Confirmation folds — pooled scores (Blocks 6–9, Draft universe, n = 580 games, 258 series, 2025–2026)

| Model | Games (series) | Log loss | Brier | Cal. intercept | Cal. slope | Outside 40–60% |
|---|---:|---:|---:|---:|---:|---:|
| M0 (`constant_50`) | 580 (258) | 0.6931 | 0.2500 | n/a | n/a | 0.0% (0/580) |
| M1 (`blue_side_rate`) | 580 (258) | 0.6973 | 0.2521 | +0.3479* | -4.1222* | 0.0% (0/580) |
| M2 (`shrunk_side`, `m* = 100`) | 580 (258) | 0.6980 | 0.2524 | -0.0067* | -0.3176* | 0.0% (0/580) |
| M3 (`team_elo`, `K* = 32, r* = 0`) | 580 (258) | 0.6504 | 0.2284 | -0.1642 | 0.7214 | 71.6% (415/580) |
| **M4 (`lineup_elo`, `K* = 24, r* = 0`, frozen best)** | **580 (258)** | **0.6426** | **0.2256** | **-0.1726** | **0.7629** | **68.6% (398/580)** |
| M5 (`M4 + M2 side + game#`) | 580 (258) | 0.6405 | 0.2247 | -0.1342 | 0.7705 | 64.8% (376/580) |
| *Ref: F4 `v0_retrained`* | 580 (258) | 0.6947 | 0.2507 | -0.0937 | 0.5596 | — |

\* M1 and M2 predictions cluster tightly near 0.50 (zero games outside 40–60%), so their pooled calibration slopes are noisy/uninformative.

**M4 prediction spread on confirmation (n = 580 games):** min `0.054`, 10th percentile `0.244`, mean `0.534` (vs. observed confirmation blue win rate `0.489`), 90th percentile `0.817`, max `0.961`, SD `0.206`. **68.6% of games (398 / 580)** lie outside the 40–60% band.

### 3. Paired series bootstraps on confirmation (Draft universe, 2,000 resamples, seed `42`)

Negative log-loss differences mean the first model is better (lower loss).

#### Pooled (n = 580 games, 258 series)

| Comparison | Role | Games (series) | Log-loss diff | 95% CI | Excludes 0? |
|---|---|---:|---:|---:|---|
| **M4 (best) − M0 (`constant_50`)** | **Primary (H-A5)** | **580 (258)** | **-0.0506** | **[-0.0892, -0.0131]** | **Yes** |
| M4 (best) − M1 (`blue_side_rate`) | Secondary | 580 (258) | -0.0548 | [-0.0933, -0.0178] | Yes |
| M4 (`lineup_elo`) − M3 (`team_elo`) | Secondary | 580 (258) | -0.0079 | [-0.0192, +0.0022] | No |
| M5 (`combined`) − M4 (`base`) | Secondary | 580 (258) | -0.0021 | [-0.0080, +0.0038] | No |

#### By league group (denominator = 580 confirmation games)

| League group | Games (series) | M4 − M0 LL diff [95% CI] | M4 − M1 LL diff [95% CI] | M4 − M3 LL diff [95% CI] | M5 − M4 LL diff [95% CI] |
|---|---:|---:|---:|---:|---:|
| LCK | 112 (45) | -0.0849 [-0.1777, +0.0023] | -0.1014 [-0.1981, -0.0122] | +0.0003 [-0.0077, +0.0088] | +0.0016 [-0.0093, +0.0126] |
| LEC | 206 (117) | -0.0519 [-0.1136, +0.0161] | -0.0524 [-0.1134, +0.0140] | -0.0168 [-0.0382, +0.0040] | +0.0018 [-0.0058, +0.0089] |
| LCS | 166 (62) | -0.0390 [-0.1020, +0.0201] | -0.0361 [-0.0980, +0.0216] | -0.0091 [-0.0336, +0.0160] | +0.0031 [-0.0045, +0.0106] |
| LTA | 96 (34) | -0.0276 [-0.1358, +0.0652] | -0.0377 [-0.1438, +0.0554] | +0.0037 [-0.0047, +0.0135] | -0.0237 [-0.0478, -0.0005] |

#### By season (denominator = 580 confirmation games)

| Season | Games (series) | M4 − M0 LL diff [95% CI] | M4 − M1 LL diff [95% CI] | M4 − M3 LL diff [95% CI] | M5 − M4 LL diff [95% CI] |
|---|---:|---:|---:|---:|---:|
| 2025 | 291 (109) | -0.0793 [-0.1356, -0.0242] | -0.0889 [-0.1462, -0.0339] | -0.0063 [-0.0166, +0.0026] | -0.0052 [-0.0146, +0.0042] |
| 2026 | 289 (149) | -0.0217 [-0.0726, +0.0332] | -0.0204 [-0.0701, +0.0334] | -0.0094 [-0.0287, +0.0086] | +0.0010 [-0.0052, +0.0072] |

### 4. Confirmation scores by league group and by season (level: game, Draft universe)

#### By league group (M0–M5 log loss; M4 Brier, calibration slope, and share outside 40–60%)

| League group | Games (series) | M0 LL | M1 LL | M2 LL | M3 LL | M4 LL | M5 LL | M4 Brier | M4 cal. slope | M4 outside 40–60% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LCK | 112 (45) | 0.6931 | 0.7096 | 0.7151 | 0.6079 | 0.6082 | 0.6098 | 0.2130 | 0.8756 | 75.0% (84/112) |
| LEC | 206 (117) | 0.6931 | 0.6936 | 0.6981 | 0.6580 | 0.6412 | 0.6430 | 0.2231 | 0.8008 | 66.5% (137/206) |
| LCS | 166 (62) | 0.6931 | 0.6903 | 0.6902 | 0.6632 | 0.6541 | 0.6572 | 0.2292 | 0.6741 | 65.7% (109/166) |
| LTA | 96 (34) | 0.6931 | 0.7033 | 0.6914 | 0.6618 | 0.6655 | 0.6419 | 0.2396 | 0.7234 | 70.8% (68/96) |

#### By season and league group × season (diagnosing the calibration slope)

| Slice | Games (series) | M0 LL | M3 LL (slope) | M4 LL (Brier) | M4 cal. slope | M5 LL (slope) | M4 outside 40–60% |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Season 2025 (pooled)** | **291 (109)** | 0.6931 | 0.6201 (0.951) | **0.6138 (0.2153)** | **0.9312** | 0.6087 (0.930) | 70.1% |
| **Season 2026 (pooled)** | **289 (149)** | 0.6931 | 0.6809 (0.530) | **0.6715 (0.2361)** | **0.5892** | 0.6725 (0.589) | 67.1% |
| LCK 2025 | 112 (45) | 0.6931 | 0.6079 (0.924) | 0.6082 (0.2130) | 0.8756 | 0.6098 (0.845) | 75.0% |
| LEC 2025 | 83 (30) | 0.6931 | 0.5885 (1.365) | 0.5617 (0.1902) | 1.3156 | 0.5688 (1.317) | — |
| LTA 2025 | 96 (34) | 0.6931 | 0.6618 (0.734) | 0.6655 (0.2396) | 0.7234 | 0.6419 (0.758) | 70.8% |
| LCS 2026 | 166 (62) | 0.6931 | 0.6632 (0.599) | 0.6541 (0.2292) | 0.6741 | 0.6572 (0.663) | 65.7% |
| LEC 2026 | 123 (87) | 0.6931 | 0.7048 (0.460) | 0.6949 (0.2453) | 0.5241 | 0.6931 (0.514) | — |

### 5. Secondary check — State universe confirmation (Blocks 6–9, n = 588 games, 258 series, frozen constants)

Results on the State universe (`analysis_eligible == True`, adding the 8 non-Draft confirmation games) match the Draft universe to the fourth decimal place:

- **M4 (Lineup Elo):** log loss `0.6424`, Brier `0.2257`, calibration slope `0.7627`, share outside 40–60% `68.5%`.
- **M3 (Team Elo):** log loss `0.6501`, Brier `0.2284`, calibration slope `0.7221`.
- **M5 (Combined):** log loss `0.6406`, Brier `0.2248`, calibration slope `0.7701`.
- **Paired series bootstraps (State confirmation, n = 588 games, 258 series, seed `42`):**
  - `M4 − M0`: `-0.0507 [-0.0891, -0.0136]`
  - `M4 − M1`: `-0.0546 [-0.0928, -0.0184]`
  - `M4 − M3`: `-0.0077 [-0.0189, +0.0023]`
  - `M5 − M4`: `-0.0018 [-0.0079, +0.0040]`

### 6. Known limitations

- **No cross-league matches:** No league plays another in this dataset, so Elo ratings compare teams only within a league. Because every game is within a league, this does not bias predictions.
- **LCS exists only in 2026 (confirmation blocks):** LCS has zero games in training/tuning blocks 1–5. Seven LCS 2026 franchises (and 36 players) carry shared IDs from LTA 2025 and enter with their 2025 ratings (un-regressed because `r* = 0`), while the five new LCS franchises and 26 new players start cold at the league/team mean.
- **All tuning blocks (Blocks 3–5) are 2025 games:** Tuning never observed a season-to-season offseason (2025 → 2026), which directly explains why tuning chose `r* = 0` and why 2026 confirmation predictions were overconfident.

## Verdict

**Inconclusive** (under the pre-registered `PLAN.md` / `PROTOCOL.md` §7 verdict rule). Pregame context explains a substantial, statistically reliable share of winning: the tuning-selected best model, **M4 (Lineup Elo, `K* = 24, r* = 0`)**, beats constant 50% (M0) on Draft confirmation folds (n = 580 games, 258 series) by **-0.0506 log loss** (`95% CI [-0.0892, -0.0131]`, cleanly excluding 0) and beats the empirical blue-side rate (M1) by **-0.0548** (`[-0.0933, -0.0178]`), placing **68.6%** of predictions outside the 40–60% band (vs. `0.6947` for F4's `v0_retrained`). However, M4's pooled confirmation calibration slope is **0.7629**, just below the pre-registered `0.8–1.2` calibration window, which triggers an **inconclusive** rather than **supported** verdict. The season split diagnoses the exact cause: on 2025 confirmation games (n = 291 games, 109 series), M4 is both strongly predictive (`-0.0793 [-0.1356, -0.0242]`) and well calibrated (`slope = 0.9312`), whereas on 2026 confirmation games (n = 289 games, 149 series) the `r* = 0` chosen on 2025-only tuning blocks carried stale 2025 ratings straight across the offseason without regression, causing overconfidence (`slope = 0.5892`; especially LEC 2026 at `0.6949` log loss and `0.5241` slope). Among secondary comparisons, Lineup Elo (M4) improves over Team Elo (M3) by `-0.0079 [-0.0192, +0.0022]` overall (strongest in LEC `-0.0168` and LCS `-0.0091`), and adding M2's shrunk side term + game number in series (M5) gives `-0.0021 [-0.0080, +0.0038]` over M4 while slightly improving calibration (`intercept -0.1726 → -0.1342`, `slope 0.7629 → 0.7705`).

## What it changes

- **Do not freeze `r = 0` downstream without review:** Stopping here per the A5 brief for Claude and the owner to review the calibration diagnostic before any Track A/B/C experiment consumes `derived/research/A5/ratings_asof.parquet`.
- **Clear candidate methodological question for review (not run here, to protect confirmation integrity):** separating within-season split regression from cross-season (offseason) regression, or shrinking the logistic recalibration slope, before using Elo as the fixed context control in A2b, A6, C0, B1, B4, and B5.
- **Reusable infrastructure delivered:** `src/research/ratings.py` (with future-shuffle leakage tests in `src/research/asof.py` / `test_asof.py` and 16 unit tests in `test_ratings.py`) and `derived/research/A5/ratings_asof.parquet` (all 1,697 State games, vault outcomes untouched).

## JetBrains tools used

Built `src/research/ratings.py`, `src/research/test_ratings.py`, future-shuffle updates in `src/research/asof.py` and `src/research/test_asof.py`, shared chart helpers in `src/research/plotting.py`, `research/A5_context_baseline/run.py`, and the interactive review notebook `research/A5_context_baseline/A5_context.ipynb` (created and verified via the IDE Jupyter notebook tools) using Junie in PyCharm with the `.venv` Python 3.13.5 interpreter.
