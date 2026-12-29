# A2b: Early-state information scorecard — result

Run: 2026-12-28 · Code: `src/research/state_features.py`, `src/research/test_state_features.py`, `research/A2b_state_scorecard/run.py`, `research/A2b_state_scorecard/A2b_scorecard.ipynb` · Plan: `research/A2b_state_scorecard/PLAN.md` (written before run) · Bootstrap: `2,000` whole-series resamples, seed `42` · Status: **done** (Verdicts at minute 15 confirmation: **C1 supported; C2, C3, C4 not supported**).

> **Conditional-model notice:** Every model below is a **conditional model** of `P(blue wins)` given pregame context and an in-game state at minute *t* ∈ {10, 15, 20}. No state variable is ever a pregame feature, and all associations are predictive, not causal.

## Scope and protocol confirmation

- **Vault rule (`PROTOCOL.md` §3):** **0 vault games** read or scored (`vault_read: false`).
- **Universe and level:** State universe (`analysis_eligible == True`), **game level** (blue perspective), **1,346** development games (**617** series) across blocks 1–9:
  - Train-only (blocks 1–2, all 2025): **307** games
  - Tuning (blocks 3–5, all 2025): **451** games (**210** series)
  - Confirmation (blocks 6–9, late 2025 & 2026): **588** games (**258** series; Season 2025: **295** games / 109 series; Season 2026: **293** games / 149 series; LCK: **112** / 45, LEC: **210** / 117, LCS: **169** / 62, LTA: **97** / 34).
- **Comparable samples:** Every model at minutes 10, 15, and 20 uses the **exact same games** (all 1,346 development games reach minute 21.87+).
- **Context (`DECISIONS.md` D-014):** A5 M4 lineup-Elo rating difference (`lineup_elo_diff`, `K = 24, r = 0`) plus an intercept, both re-estimated and left unpenalized inside each block's training games (`blocks < b`).
- **Primary checkpoint:** Minute **15** fixed by decision (`DECISIONS.md` D-015), not chosen by predictive performance.

## Pre-registered tuning choices (Blocks 3–5 only, minute 15, n = 451 games / 210 series, all 2025)

All choices were made strictly on tuning blocks 3–5 at minute 15, then frozen and applied unchanged to confirmation (blocks 6–9) and to minutes 10 and 20:

1. **Gold representation (`g*`):** `S1r` (`gold_raw`) tuning LL = **0.51480** vs. `S1q` (`gold_rel`) = **0.51491** (`|diff| = 0.000105 < 0.0005` tie tolerance) → **`g* = gold_raw`** (by tie-breaker). (`S0` tuning LL = `0.59562`.)
2. **Extra variables (`S2*`):** Ranked `S2-x` tuning gains over `S1` (`LL(S1) − LL(S2-x)`, threshold `≥ 0.0010`):
   - **`dragons`**: LL `0.49425`, marginal gain **`+0.02055`** → **accepted (1st)**.
   - **`xp`**: LL `0.50884`, marginal gain **`+0.00596`**; added on top of `S1 + dragons`, LL `0.49126`, incremental gain **`+0.00299 ≥ 0.0010`** → **accepted (2nd)**.
   - All remaining six candidates failed the threshold: `heralds` (`+0.00000`; identically 0 at minutes 10 and 15 because Rift Herald spawns at 16:00), `kills` (`-0.00020`), `structures` (`-0.00100`), `towers` (`-0.00137`), `kills_recent` (`-0.00351`), `grubs` (`-0.00601`).
   - Frozen **`S2* = S1 + dragons + xp`** (tuning LL `0.49126`, total tuning gain `+0.02354`).
3. **Ridge penalties (`λ ∈ {0.3, 1, 3, 10, 30, 100, 300, 1000}`):**
   - **`S3` (`λ* = 3`, LL `0.49554`):** grid LLs `0.3: 0.49917`, `1: 0.49716`, **`3: 0.49554`**, `10: 0.49568`, `30: 0.49772`, `100: 0.50707`, `300: 0.52778`, `1000: 0.55804`.
   - **`H` (`λ* = 10`, LL `0.51284`):** grid LLs `0.3: 0.51499`, `1: 0.51459`, `3: 0.51381`, **`10: 0.51284`**, `30: 0.51293`, `100: 0.51382`, `300: 0.51441`, `1000: 0.51467`. (Descriptive reference: `H` with `gold_rel` also picks `λ = 10`.)

---

## Pre-registered claims — Confirmation at minute 15 (Blocks 6–9, n = 588 games / 258 series)

| Claim | Comparison | Cand. LL | Base LL | LL gain (`Base − Cand`) | 95% series CI | Brier (Cand / Base) | Cand. cal. int. | Cand. cal. slope | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| **C1** | `S1` vs. `S0` (gold beyond context) | 0.5239 | 0.6424 | **+0.1185** | `[+0.0839, +0.1522]` | 0.1746 / 0.2257 | −0.247 | **0.964** | **supported** |
| **C2** | `S2*` (`+dragons+xp`) vs. `S1` | 0.5111 | 0.5239 | +0.0128 | `[-0.0051, +0.0300]` | 0.1705 / 0.1746 | −0.268 | 0.907 | **not supported** |
| **C3** | `S3` (all vars, `λ=3`) vs. `S1` | 0.5150 | 0.5239 | +0.0090 | `[-0.0095, +0.0261]` | 0.1720 / 0.1746 | −0.263 | 0.896 | **not supported** |
| **C4** | `H` (pooled slopes, `λ=10`) vs. `S1` | 0.5263 | 0.5239 | −0.0024 | `[-0.0063, +0.0015]` | 0.1754 / 0.1746 | −0.248 | 0.934 | **not supported** |

### Why each verdict turned out as it did

- **C1 (supported):** Minute-15 gold adds a large, well-calibrated gain over pregame context alone (`+0.1185`, CI well above 0; calibration slope `0.964`, comfortably inside `0.8–1.2`). Crucially, even though context-only `S0` is overconfident in 2026 (`cal_slope = 0.609` vs. `0.906` in 2025, echoing A5's `r = 0` off-season issue), conditioning on minute-15 gold brings **2026 calibration back inside `0.8–1.2`** (`S1` slope = **0.882** in 2026 vs. **1.048** in 2025), and `S1` beats `S0` cleanly in both seasons and all four league groups.
- **C2 (not supported):** Although `S2*` has a positive confirmation point estimate (`+0.0128`), its 95% series-bootstrap CI crosses zero (`[-0.0051, +0.0300]`). Decomposing the two selected extras shows virtually all of the signal comes from **`dragons`** (`S2-dragons`: `+0.0139 [-0.0034, +0.0306]`), while **`xp`** adds nothing out of fold (`S2-xp`: `-0.0010 [-0.0091, +0.0066]`). Moreover, `S2*` is positive in LEC (`+0.0176`), LCS (`+0.0270`), and LTA (`+0.0255`), but **negative in LCK confirmation** (`-0.0284 [-0.0793, +0.0191]`, n = 112 games).
- **C3 (not supported):** Ridge-penalizing all 9 state variables (`S3`, `λ = 3`) yields `+0.0090 [-0.0095, +0.0261]` — slightly worse than `S2*`. Full-dev standardized weights confirm only `gold_raw` (`+1.080`), `dragons` (`+0.456`), and `xp` (`+0.198`) carry appreciable weight; `towers` (`-0.069`), `kills` (`-0.040`), `kills_recent` (`+0.040`), `structures` (`-0.032`), `grubs` (`+0.052`), and `heralds` (`0.000`) add little beyond gold.
- **C4 (not supported):** Partially pooled league-season gold slopes (`H`, `λ = 10`) slightly hurt confirmation log loss (`-0.0024 [-0.0063, +0.0015]`) in both 2025 (`-0.0034`) and 2026 (`-0.0014`). Two structural reasons explain why: (1) LEC's noticeably flatter gold slope in 2025 (`0.969` per +1 SD) **did not persist into LEC 2026** (`1.238` per +1 SD, right at the pooled mean `1.250`); and (2) in rolling-origin folds, new league-seasons (`LCS_2026` in block 8, `LEC_2026` in block 7–8) have zero or tiny prior training samples, so `H` falls back to the shared slope until late block 9 anyway.

---

## Season and league-group breakdowns at minute 15 confirmation (n = 588 games / 258 series)

### By season (`DECISIONS.md` D-014)

| Slice | n games (series) | `S0` LL (slope) | `S1` LL (slope) | `S1 vs. S0` gain [95% CI] | `S2* vs. S1` gain [95% CI] | `S3 vs. S1` gain [95% CI] | `H vs. S1` gain [95% CI] |
|---|---:|---:|---:|---|---|---|---|
| **2025** (blocks 6–7) | 295 (109) | 0.6174 (0.906) | 0.5151 (1.048) | **+0.1022** `[+0.0565, +0.1415]` | +0.0088 `[-0.0188, +0.0349]` | +0.0053 `[-0.0216, +0.0313]` | −0.0034 `[-0.0106, +0.0038]` |
| **2026** (blocks 7–9) | 293 (149) | 0.6676 (0.609) | 0.5327 (0.882) | **+0.1349** `[+0.0795, +0.1886]` | +0.0169 `[-0.0046, +0.0391]` | +0.0126 `[-0.0107, +0.0364]` | −0.0014 `[-0.0049, +0.0016]` |

### By league group

| League group | n games (series) | `S1 vs. S0` gain [95% CI] | `S1q vs. S1r` gain [95% CI] | `S2* vs. S1` gain [95% CI] | `S3 vs. S1` gain [95% CI] | `H vs. S1` gain [95% CI] |
|---|---:|---|---|---|---|---|
| **LCK** (2025) | 112 (45) | **+0.0744** `[+0.0028, +0.1417]` | +0.0004 `[-0.0012, +0.0020]` | −0.0284 `[-0.0793, +0.0191]` | −0.0297 `[-0.0784, +0.0168]` | −0.0044 `[-0.0175, +0.0076]` |
| **LEC** (2025–26) | 210 (117) | **+0.1302** `[+0.0739, +0.1939]` | −0.0013 `[-0.0046, +0.0022]` | +0.0176 `[-0.0079, +0.0407]` | +0.0113 `[-0.0144, +0.0351]` | −0.0042 `[-0.0116, +0.0039]` |
| **LCS** (2026) | 169 (62) | **+0.1199** `[+0.0536, +0.1843]` | −0.0004 `[-0.0035, +0.0026]` | +0.0270 `[-0.0048, +0.0571]` | +0.0239 `[-0.0087, +0.0556]` | −0.0017 `[-0.0067, +0.0028]` |
| **LTA** (2025) | 97 (34) | **+0.1417** `[+0.0658, +0.2205]` | +0.0022 `[+0.0002, +0.0042]` | +0.0255 `[-0.0233, +0.0764]` | +0.0225 `[-0.0260, +0.0737]` | +0.0024 `[-0.0022, +0.0068]` |

*(Per-block `S1` confirmation log loss and calibration slope: Block 6 `n=149 (54 series)`: LL `0.5111`, slope `1.292`; Block 7 `n=152 (61)`: LL `0.5135`, slope `0.954`; Block 8 `n=150 (91)`: LL `0.5505`, slope `0.813`; Block 9 `n=137 (52)`: LL `0.5202`, slope `0.924`.)*

---

## Descriptive checks (with 95% series-bootstrap intervals; no verdict)

### 1. Raw vs. relative gold (`S1q` vs. `S1r`) on confirmation at minute 15: does the 2026 tempo shift favour relative gold?

| Slice | n games (series) | `S1r` raw LL (slope) | `S1q` rel LL (slope) | Gain `S1r − S1q` | 95% series CI |
|---|---:|---:|---:|---:|---|
| **Overall** | 588 (258) | 0.5239 (0.964) | 0.5241 (0.981) | −0.0002 | `[-0.0017, +0.0015]` |
| **2025** | 295 (109) | 0.5151 (1.048) | 0.5144 (1.051) | +0.0008 | `[-0.0004, +0.0018]` |
| **2026** | 293 (149) | 0.5327 (0.882) | 0.5338 (0.909) | −0.0011 | `[-0.0040, +0.0021]` |

**Takeaway:** Despite 2026 games generating +6.8% more combined gold by minute 15 (A2a), relative gold (`S1q`) does **not** beat raw gold (`S1r`) on 2026 confirmation log loss (`-0.0011 [-0.0040, +0.0021]`), though it nudges 2026 calibration slope marginally closer to 1 (`0.909` vs. `0.882`). The two representations are practically indistinguishable at all three checkpoints (min 10: `+0.0003 [-0.0009, +0.0017]`; min 20: `+0.0007 [-0.0015, +0.0030]`).

### 2. League-season gold slope spread in `H` (blocks 1–9, n = 1,346 games / 617 series, `λ = 10`): does relative gold reduce heterogeneity?

| League-season | n games (series) | `H-raw` β_std [95% CI] | `H-raw` β per +1k g | `H-rel` β_std [95% CI] | `H-rel` β per +1% | Unpooled β_std (raw / rel) |
|---|---:|---|---:|---|---:|---|
| `LCK_2025` | 426 (168) | 1.417 `[1.151, 1.721]` | 0.680 | 1.397 `[1.137, 1.693]` | 0.340 | 1.477 / 1.450 |
| `LCS_2026` | 169 (62) | 1.270 `[0.968, 1.615]` | 0.609 | 1.294 `[0.993, 1.639]` | 0.315 | 1.257 / 1.297 |
| `LEC_2025` | 296 (140) | 0.969 `[0.719, 1.286]` | 0.465 | 0.944 `[0.699, 1.258]` | 0.230 | 0.886 / 0.860 |
| `LEC_2026` | 124 (87) | 1.238 `[0.914, 1.581]` | 0.594 | 1.269 `[0.941, 1.611]` | 0.309 | 1.240 / 1.295 |
| `LTA_2025` | 331 (160) | 1.355 `[1.091, 1.644]` | 0.650 | 1.329 `[1.068, 1.613]` | 0.323 | 1.425 / 1.388 |
| **Shared slope** | **1,346 (617)** | **1.250** | **0.600** | **1.246** | **0.303** | — |
| **Across-group spread** | — | **SD 0.154** `[0.088, 0.294]` · CV `0.123` · Max/Min `1.46×` | SD `0.074` | **SD 0.157** `[0.090, 0.296]` · CV `0.126` · Max/Min `1.48×` | SD `0.038` | SD `0.207` / `0.208` |

**Takeaway:** **No** — relative gold does **not** reduce cross-league-season slope heterogeneity (`SD(β_std) = 0.157` vs. `0.154`; `CV = 0.126` vs. `0.123`; `Max/Min = 1.48×` vs. `1.46×`). Moreover, `LEC_2025` is the lone outlier on the low side (`0.969` vs. `1.238–1.417` for the other four league-seasons), and `LEC_2026` reverted to the shared slope.

### 3. Full confirmation ladder at minutes 10, 15, and 20, plus information shares (n = 588 games / 258 series)

| Step | Min 10 LL (slope) | Min 10 gain [95% CI] | Min 15 LL (slope) | Min 15 gain [95% CI] | Min 20 LL (slope) | Min 20 gain [95% CI] |
|---|---:|---|---:|---|---:|---|
| `S0` (context) | 0.6424 (0.763) | — | 0.6424 (0.763) | — | 0.6424 (0.763) | — |
| `S1` (`gold_raw`, vs `S0`) | 0.5825 (0.863) | **+0.0599** `[+0.0318, +0.0863]` | 0.5239 (0.964) | **+0.1185** `[+0.0839, +0.1522]` | 0.4452 (0.920) | **+0.1972** `[+0.1512, +0.2430]` |
| `S1q` (`gold_rel`, vs `S1r`) | 0.5822 (0.875) | +0.0003 `[-0.0009, +0.0017]` | 0.5241 (0.981) | −0.0002 `[-0.0017, +0.0015]` | 0.4445 (0.949) | +0.0007 `[-0.0015, +0.0030]` |
| `S2*` (`+dragons+xp`, vs `S1`) | 0.5760 (0.853) | +0.0066 `[-0.0047, +0.0167]` | 0.5111 (0.907) | +0.0128 `[-0.0051, +0.0300]` | 0.4279 (0.910) | **+0.0174** `[+0.0022, +0.0337]` |
| `S3` (all, `λ=3`, vs `S1`) | 0.5800 (0.844) | +0.0025 `[-0.0090, +0.0135]` | 0.5150 (0.896) | +0.0090 `[-0.0095, +0.0261]` | 0.4310 (0.925) | +0.0143 `[-0.0022, +0.0312]` |
| `H` (pooled, `λ=10`, vs `S1`) | 0.5879 (0.810) | −0.0054 `[-0.0121, +0.0010]` | 0.5263 (0.934) | −0.0024 `[-0.0063, +0.0015]` | 0.4464 (0.923) | −0.0012 `[-0.0048, +0.0023]` |
| `S2-dragons` (vs `S1`) | 0.5770 (0.851) | +0.0055 `[-0.0040, +0.0148]` | 0.5100 (0.911) | +0.0139 `[-0.0034, +0.0306]` | 0.4283 (0.909) | **+0.0169** `[+0.0016, +0.0331]` |
| `S2-xp` (vs `S1`) | 0.5816 (0.868) | +0.0009 `[-0.0019, +0.0038]` | 0.5249 (0.948) | −0.0010 `[-0.0091, +0.0066]` | 0.4434 (0.923) | +0.0019 `[-0.0019, +0.0057]` |
| `S2-towers` (vs `S1`) | 0.5831 (0.860) | −0.0006 `[-0.0016, +0.0001]` | 0.5257 (0.928) | −0.0018 `[-0.0071, +0.0033]` | 0.4429 (0.916) | +0.0023 `[-0.0026, +0.0071]` |
| `S2-structures` (vs `S1`) | 0.5831 (0.860) | −0.0006 `[-0.0016, +0.0001]` | 0.5257 (0.924) | −0.0018 `[-0.0073, +0.0033]` | 0.4425 (0.917) | +0.0028 `[-0.0010, +0.0064]` |
| `S2-kills` [FLAG] (vs `S1`) | 0.5847 (0.852) | −0.0022 `[-0.0064, +0.0016]` | 0.5246 (0.959) | −0.0007 `[-0.0023, +0.0007]` | 0.4435 (0.927) | +0.0017 `[+0.0004, +0.0031]` |
| `S2-kills_recent` [FLAG] (vs `S1`) | 0.5832 (0.860) | −0.0007 `[-0.0032, +0.0018]` | 0.5238 (0.965) | +0.0001 `[-0.0002, +0.0004]` | 0.4457 (0.910) | −0.0004 `[-0.0049, +0.0042]` |
| `S2-grubs` (vs `S1`) | 0.5829 (0.862) | −0.0003 `[-0.0008, +0.0002]` | 0.5243 (0.962) | −0.0004 `[-0.0010, +0.0002]` | 0.4464 (0.911) | −0.0012 `[-0.0032, +0.0009]` |
| `S2-heralds` (vs `S1`) | 0.5825 (0.863) | 0.0000 `[0.0000, 0.0000]` | 0.5239 (0.964) | 0.0000 `[0.0000, 0.0000]` | 0.4453 (0.919) | −0.0001 `[-0.0013, +0.0012]` |

**Information share `(LL_S0 − LL_S1)_t / (LL_S0 − LL_S1)_20`:**

- **Confirmation overall (n = 588 games, 258 series):** Minute 10 = **30.4%** `[18.0%, 42.4%]` · Minute 15 = **60.1%** `[48.3%, 71.9%]` · Minute 20 = **100.0%**.
- **Confirmation by season:** 2025 (n = 295): min 10 **26.6%** `[11.0%, 42.1%]`, min 15 **52.4%** `[35.7%, 69.7%]` · 2026 (n = 293): min 10 **34.1%** `[14.6%, 55.3%]`, min 15 **67.7%** `[49.1%, 87.9%]`.
- **Confirmation by league group (min 15 share):** LCK **46.1%** `[1.6%, 109.2%]`, LTA **49.2%** `[32.6%, 60.4%]`, LEC **68.0%** `[48.8%, 92.6%]`, LCS **68.1%** `[40.8%, 98.4%]`.
- **Tuning reference (blocks 3–5, n = 451 games, all 2025):** Minute 10 = **32.0%** `[16.5%, 47.1%]` · Minute 15 = **49.7%** `[33.5%, 64.5%]` · Minute 20 = **100.0%**.

### 4. Kill sensitivity check (excluding 53 development games whose kill totals disagree)

Dropping the 53 flagged development games (18 train-only, 15 tuning, 20 confirmation) leaves **1,293** development games and **568** confirmation games (**257** series). With the frozen primary choices:

- **C2 clean (`S2*` vs. `S1`):** gain **+0.0136** `[-0.0039, +0.0307]`, cal. slope `0.903` → **not supported** (unchanged).
- **C3 clean (`S3` vs. `S1`):** gain **+0.0106** `[-0.0071, +0.0276]`, cal. slope `0.896` → **not supported** (unchanged).
- Re-running tuning selection on the 436 clean tuning games would still choose `g* = gold_raw` and `extras = ['dragons', 'xp']` (with `λ_S3 = 10` vs. `3`, a `0.00014` difference in tuning LL).

## Limitations & implications for B4 / B5

- **Tuning is 2025-only (blocks 3–5);** cross-season stability (including the 2026 tempo shift and cold-start `LCS_2026`) is observed only on confirmation blocks 6–9.
- **No composite early-state index is needed at minute 15:** `gold_raw` alone (`G15`) captures the overwhelming share of early-state win information (`+0.1185` log-loss gain over context) with strong calibration across both 2025 and 2026 (`0.964` pooled, `1.048` in 2025, `0.882` in 2026). Neither adding extra variables (`S2*`, `S3`) nor allowing league-season-specific gold slopes (`H`) cleared the pre-registered confirmation bar at minute 15. Dragons are the only plausible secondary state variable (showing `+0.0139 [-0.0034, +0.0306]` at min 15 and `+0.0169 [+0.0016, +0.0331]` at min 20), worth keeping in mind for Tier-2 work (A7 / C1) without complicating B4/B5 now.
- **Shared gold slope stands for B5:** `H` did not beat `S1`, and `LEC_2026` returned to the shared slope. Keeping a shared G15 slope (with sensitivity checks by season/league) is empirically supported by A2b.

## JetBrains tools used

Built and executed `research/A2b_state_scorecard/A2b_scorecard.ipynb` in PyCharm's integrated Jupyter notebook kernel (`.venv`, Python 3.13.5), visually inspected all three rendered charts, cleared all cell outputs, and validated `src/research/state_features.py` via `pytest`.
