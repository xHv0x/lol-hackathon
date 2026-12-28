# A2a: Early-game dynamics notebook — result

Run: 2026-12-28 · Code: `research/A2a_early_game/A2a_early_game.ipynb`, `src/research/early_game.py`, `src/research/test_early_game.py` · Bootstrap seed: `42` (`2,000` whole-series resamples) · Status: **done (descriptive only — no verdict, no model selection; awaiting owner exploration before A2b pre-registration)**

## Scope confirmation

- **Vault games:** **0** (`Vault: EXCLUDED` in every view; 351 vault games never touched).
- **Non-outcome views (Sections 2, 3, 5, 6):** **1,346** State-universe development games (**617** series) across **blocks 1–9** (**1,053** games in 2025; **293** games in 2026). Minimum game duration is **21.87 min**, so **100%** of games are still running at minutes 5, 10, 15, and 20.
- **Win-related views (Section 4):** **758** State-universe games (**1,516** team-games, **359** series) across **blocks 1–5 only** (`OUTCOME_BLOCKS = [1, 2, 3, 4, 5]`, all 2025: LCK 314, LTA 234, LEC 210; LCS = 0 because LCS is 2026-only). **Confirmation blocks 6–9 were NOT viewed for any outcome analysis.**
- **No champion, composition, or draft breakdowns** appear anywhere in A2a.
- **Conditional-state note:** G15 and every in-game state summarized below are **conditional variables**, never pregame features, and all associations with winning are **predictive**, not causal.

## Descriptive notes (aggregates only)

### 1. Size, tails, and tempo of early leads (Blocks 1–9, no outcomes, game level, n = 1,346 games / 617 series)

- **Spread grows steadily with minute, and is wider in 2026 than in 2025:**

| Minute | n games (2025 / 2026 / All) | Raw SD 2025 (g) | Raw SD 2026 (g) | Raw SD All (g) | Rel. SD 2025 (%) | Rel. SD 2026 (%) | Raw excess kurt. (All) | Raw Student-*t* df (All) | Raw ΔAIC (Norm − *t*) | Rel. excess kurt. (All) | Rel. ΔAIC (Norm − *t*) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 1,053 / 293 / 1,346 | 466 | 558 | 488 | 2.98% | 3.18% | +1.13 | 6.5 | +42.2 | +0.92 | +28.9 |
| 10 | 1,053 / 293 / 1,346 | 1,055 | 1,200 | 1,089 | 3.30% | 3.52% | +0.43 | 17.2 | +5.4 | +0.21 | +0.1 |
| 15 | 1,053 / 293 / 1,346 | 2,016 | 2,317 | 2,086 | 4.04% | 4.34% | +0.51 | 15.1 | +7.7 | +0.23 | +0.5 |
| 20 | 1,053 / 293 / 1,346 | 3,385 | 3,805 | 3,481 | 4.90% | 5.17% | +0.25 | 23.3 | +1.3 | +0.07 | −1.7 |

- **Tail shape:** Heavy tails are clear at minute 5 (Student-*t* `df = 6.5`, `ΔAIC = +42.2`) and moderate for raw gold at minutes 10–15 (`df = 15–17`, `ΔAIC = +5.4` to `+7.7`), then nearly Normal by minute 20. Relative gold differences are noticeably closer to Normal from minute 10 onward (`ΔAIC ≤ +0.5`).
- **Game tempo shifted upward in 2026:** Combined two-team earned gold is roughly **7% higher** in 2026 than in 2025 across checkpoints — at minute 15, mean combined gold is **49,214g** (3,281g/min, n = 1,053 games) in 2025 vs. **52,573g** (3,505g/min, n = 293 games) in 2026 (+6.8%); at minute 20, **68,077g** vs. **72,806g** (+6.9%). Because tempo is higher in 2026, raw gold SD rose **+14.9%** at minute 15 (2,016g → 2,317g) while relative gold SD rose only **+7.4%** (4.04% → 4.34%).

### 2. Lead persistence and reversals (Blocks 1–9, no outcomes, n = 1,346 games / 2,692 team-games)

- **Minute-15 leader fan chart (n = 1,345 non-tied games; 1 exact tie at min 15 excluded):** The minute-15 leader holds a median lead of **+149g** at min 5, **+643g** at min 10, **+1,333g** at min 15 (IQR +637g to +2,364g), and **+2,014g** at min 20 (IQR +387g to +3,889g; 10th percentile −1,117g).
- **Band transitions (±1,500g, team-game level, n = 2,692 team-games / 1,346 games):**
  - **10 → 15 min:** Teams ahead > 1,500g at min 10 (`n = 214` team-games) stay ahead > 1,500g **83.2%**, return to Even **16.8%**, and fall behind > 1,500g **0.0%** (symmetric for Behind > 1,500g). Even teams (`n = 2,264` team-games) stay Even **62.8%** and split **18.6% / 18.6%** into Ahead / Behind.
  - **15 → 20 min:** Teams ahead > 1,500g at min 15 (`n = 599` team-games) stay ahead > 1,500g **85.8%**, return to Even **13.4%**, and swing to Behind > 1,500g only **0.8%** (5 team-games). Even teams (`n = 1,494`) stay Even **51.3%** and split **24.4% / 24.4%**.
- **Reversal rates (game level):** Any non-zero lead reverses **20.7%** from 10→15 (`278 / 1,346`), **27.1%** from 10→20 (`365 / 1,346`), and **20.7%** from 15→20 (`279 / 1,345`; 2025: 21.6%, 2026: 17.7%). Leads **> 1,500g** rarely reverse: **1.4%** from 10→15 (`3 / 214`), **5.1%** from 10→20 (`11 / 214`), and **4.0%** from 15→20 (`24 / 599`; 2025: 3.5%, 2026: 5.7%).
- **Cross-checkpoint correlations (raw gold diff, game level, n = 1,346):** `r(5, 10) = 0.621`, `r(10, 15) = 0.777`, `r(15, 20) = 0.830`, `r(10, 20) = 0.631`.

### 3. Win given early state (Blocks 1–5 ONLY, team-game level, n = 1,516 team-games / 758 games / 359 series, all 2025)

- **Logistic slopes with vs. without A5 M4 lineup-Elo control (`DECISIONS.md` D-014, 95% whole-series bootstrap CI):**

| Minute | Uncontrolled β (per +1k gold) | 95% CI | M4-controlled β (per +1k gold) | 95% CI | Attenuation Δ% | M4 Elo β (per +100 Elo) | 95% CI |
|---:|---:|---|---:|---|---:|---:|---|
| 5 | 1.3672 | [1.0464, 1.7344] | 1.2806 | [0.9483, 1.6706] | −6.3% | 0.7947 | [0.6118, 1.0368] |
| 10 | 0.8299 | [0.6829, 0.9964] | 0.7778 | [0.6252, 0.9536] | −6.3% | 0.7594 | [0.5864, 0.9866] |
| 15 | 0.6157 | [0.5188, 0.7304] | 0.5835 | [0.4869, 0.6985] | −5.2% | 0.7227 | [0.5360, 0.9508] |
| 20 | 0.6032 | [0.5257, 0.6923] | 0.5903 | [0.5107, 0.6851] | −2.1% | 0.6536 | [0.4414, 0.8990] |

- Controlling for pregame M4 lineup Elo reduces the conditional gold slope only modestly (**−2.1% to −6.3%**), while M4 lineup Elo itself retains a large independent slope (**+0.65 to +0.79** log-odds per +100 Elo) even after conditioning on minute 15 or minute 20 gold.
- **Comeback win rates at minute 15 by deficit band (team-game level, blocks 1–5, n = 1,516 team-games / 758 games):**
  - `[-1,500, -500]`: **39.9%** (`n = 271` team-games, 197 series, 95% CI `[34.1%, 45.6%]`)
  - `[-2,500, -1,500]`: **18.6%** (`n = 161` team-games, 134 series, 95% CI `[12.8%, 24.9%]`)
  - `[-4,000, -2,500]`: **13.8%** (`n = 130` team-games, 115 series, 95% CI `[7.9%, 20.2%]`)
  - `< -4,000`: **4.5%** (`n = 44` team-games, 43 series, 95% CI `[0.0%, 11.9%]`)
- **Descriptive in-sample raw vs. relative log loss (same 758 games / 359 series; NO model selection — A2b scores out of fold):** Virtually indistinguishable within 2025 blocks 1–5: at min 15 state-only, raw `0.5613` vs. relative `0.5614` (diff `+0.0001`, 95% CI `[-0.0008, +0.0010]`); with M4 control, raw `0.5251` vs. relative `0.5250` (`-0.0001`, `[-0.0009, +0.0008]`). Note that the 2026 tempo shift is not present in blocks 1–5, so A2b will test raw vs. relative across seasons out of fold.
- **League-group slopes at minute 15 within blocks 1–5 (controlled for M4):** LCK `0.7695` (`n = 314` games, 123 series, CI `[0.5787, 1.0206]`), LTA `0.6330` (`n = 234` games, 126 series, CI `[0.4770, 0.8425]`), LEC `0.3768` (`n = 210` games, 110 series, CI `[0.2348, 0.5540]`). LEC 2025 shows a noticeably flatter minute-15 gold slope than LCK 2025.

### 4. Other early-state variables without outcomes (Blocks 1–9, game level, n = 1,346 games)

- **Correlations with raw gold difference (`state_grid.parquet`):**
  - **Relative gold diff:** `0.999` at minutes 10, 15, and 20 (nearly collinear within a fixed minute, though tempo shifts scale across seasons).
  - **XP diff:** `0.490` (min 10) → `0.780` (min 15) → `0.803` (min 20).
  - **Kills diff (`FLAG: kill totals disagree in 69/1,697 games, 53/1,346 dev`):** `0.849` (min 10), `0.846` (min 15), `0.876` (min 20). Sensitivity check dropping the 53 kill-disagreement games changes `corr(gold_diff, kills_diff)` by at most `+0.0028` (`0.8486` / `0.8490` / `0.8792`).
  - **Towers / Structures diff:** `0.110 / 0.110` (min 10, rare early towers) → `0.616 / 0.639` (min 15) → `0.826 / 0.856` (min 20).

### 5. Sample support for deficit threshold *k* (Blocks 1–9, no outcomes, team-game level, n = 2,692 team-games / 1,346 games; `MIN_BIN_GAMES = 30`)

- **At minute 15 (`G15`):**
  - **2025 (`n = 2,106` team-games / 1,053 games):** All 9 `DEFICIT_BANDS` meet `≥ 30` team-games (deepest band `< -4,000` has `n = 55`); 5th–95th percentile is `[-3,368g, +3,368g]`.
  - **2026 (`n = 586` team-games / 293 games):** 7 of 9 bands meet `≥ 30` team-games (`[-4,000, -2,500]` has `n = 57`, while `< -4,000` has `n = 22 < 30`); 5th–95th percentile is `[-3,587g, +3,587g]`.
  - **Cumulative deficit tail at minute 15 (`gold_diff <= k`):**
    - `k = -1,500g`: **599** team-games (**458** in 2025, **141** in 2026; 22.3% overall)
    - `k = -2,000g`: **434** team-games (**322** in 2025, **112** in 2026; 16.1% overall)
    - `k = -2,500g`: **299** team-games (**220** in 2025, **79** in 2026; 11.1% overall)
    - `k = -3,000g`: **193** team-games (**141** in 2025, **52** in 2026; 7.2% overall)
    - `k = -3,500g`: **129** team-games (**97** in 2025, **32** in 2026; 4.8% overall)
    - `k = -4,000g`: **77** team-games (**55** in 2025, **22** in 2026 — below 30 in 2026)

## Verdict

*(None — A2a is strictly descriptive. No model selection was made. Next step: owner exploration of `research/A2a_early_game/A2a_early_game.ipynb`, followed by discussion and pre-registration of **A2b**.)*

## JetBrains tools used

Built and executed `research/A2a_early_game/A2a_early_game.ipynb` in PyCharm's integrated Jupyter notebook kernel (`.venv`, Python 3.13.5), inspected rendered figures, cleared all cell outputs, and validated `src/research/early_game.py` via `pytest`.
