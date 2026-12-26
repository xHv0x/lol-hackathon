# F4: Evaluation harness and benchmarks — result

Run: 2026-12-26 (re-run 2026-12-26 after F3-fix / D-010; old numbers kept below as superseded) · Code: `src/research/metrics.py`, `src/research/asof.py`, `src/research/benchmarks.py`, `research/F4_evaluation_and_benchmarks/run.py` · Seed: `42` (2,000 paired series bootstrap resamples) · Verdict: done

## What ran
1. Built `src/research/metrics.py` (binary log loss, Brier score, logistic calibration intercept and slope, closed-form normal CRPS, empirical sample CRPS, interval coverage, and whole-series paired bootstrap) with synthetic-data unit tests in `src/research/test_metrics.py`.
2. Built `src/research/asof.py` (`filter_before_cutoff`, `champion_history_asof`, `compute_all_asof_features`, and `future_shuffle_df`) with strict `< cutoff` and `PROTOCOL.md` §5 future-shuffle tests in `src/research/test_asof.py`.
3. Built `src/research/benchmarks.py` with the three benchmarks (`ConstantHalfModel`, `BlueSideRateModel`, `V0RetrainedModel` using `pricing_v0.build_model` on each fold's training games only) and the rolling-origin harness `evaluate_model_on_folds` (which strictly rejects `"vault"`), plus synthetic-data unit tests in `src/research/test_benchmarks.py`.
4. Ran `research/F4_evaluation_and_benchmarks/run.py` on the **Draft universe** (`draft_eligible == True`). After F3-fix (D-010) recovered 52 draft-undo games, re-ran on **tuning** (Blocks 3–5: 447 games, 210 series, all 2025) and **confirmation** (Blocks 6–9: 580 games, 258 series, 2025 + 2026). **Nothing was scored on the vault** (350 Draft-universe vault games untouched). Predictions and summary JSON were saved to `derived/research/F4/` (git-ignored).

## Results (current — post-F3-fix, D-010)

All tables below are at the **game level** (`1` row per game) in the **Draft universe** (`draft_eligible == True`; denominator = 447 tuning games, 580 confirmation games; vault excluded). Note per `DECISIONS.md` D-008: all tuning folds are 2025 games; non-vault 2026 games (LCS 2026 and LEC 2026) appear only in confirmation folds.

### 1. Pooled benchmark scores (level: games)

| Split | Model | Games (series) | Log loss | Brier | Cal. intercept | Cal. slope |
|---|---|---:|---:|---:|---:|---:|
| Tuning (Blocks 3–5, 2025) | `constant_50` | 447 (210) | 0.6931 | 0.2500 | n/a | n/a |
| Tuning (Blocks 3–5, 2025) | `blue_side_rate` | 447 (210) | 0.6895 | 0.2482 | 1.7572* | -10.3638* |
| Tuning (Blocks 3–5, 2025) | `v0_retrained` | 447 (210) | 0.6850 | 0.2460 | -0.0230 | 1.2301 |
| Confirmation (Blocks 6–9, 2025–2026) | `constant_50` | 580 (258) | 0.6931 | 0.2500 | n/a | n/a |
| Confirmation (Blocks 6–9, 2025–2026) | `blue_side_rate` | 580 (258) | 0.6973 | 0.2521 | 0.3479* | -4.1222* |
| Confirmation (Blocks 6–9, 2025–2026) | `v0_retrained` | 580 (258) | 0.6947 | 0.2507 | -0.0937 | 0.5596 |

\* `constant_50` has zero variance in `logit(p)` (slope unidentified, `n/a`). `blue_side_rate` is constant within each block and varies only slightly across blocks, so its pooled calibration slope is noisy/uninformative (read as n/a).

### 2. Paired series bootstrap: `v0_retrained` minus `blue_side_rate`

Resampling **whole series** (2,000 resamples, seed `42`). Negative values mean `v0_retrained` has lower (better) loss than `blue_side_rate`.

| Split | Metric | Games (series) | Point diff | 95% CI | Includes 0? |
|---|---|---:|---:|---:|---|
| Confirmation (primary) | Log loss | 580 (258) | -0.0027 | [-0.0099, +0.0047] | Yes |
| Confirmation (primary) | Brier | 580 (258) | -0.0014 | [-0.0049, +0.0023] | Yes |
| Tuning (reference) | Log loss | 447 (210) | -0.0044 | [-0.0114, +0.0025] | Yes |
| Tuning (reference) | Brier | 447 (210) | -0.0022 | [-0.0056, +0.0012] | Yes |

### 3. Scores by league group (level: games)

**Tuning folds** (denominator = 447 Draft games; 2025 only — no LCS games in tuning):

| League group | Games (series) | `constant_50` LL / Brier | `blue_side_rate` LL / Brier | `v0_retrained` LL / Brier |
|---|---:|---:|---:|---:|
| LCK | 194 (80) | 0.6931 / 0.2500 | 0.6909 / 0.2489 | 0.6861 / 0.2464 |
| LEC | 103 (41) | 0.6931 / 0.2500 | 0.6741 / 0.2405 | 0.6618 / 0.2344 |
| LTA | 150 (89) | 0.6931 / 0.2500 | 0.6982 / 0.2525 | 0.6997 / 0.2532 |

**Confirmation folds** (denominator = 580 Draft games):

| League group | Games (series) | `constant_50` LL / Brier | `blue_side_rate` LL / Brier | `v0_retrained` LL / Brier |
|---|---:|---:|---:|---:|
| LCK | 112 (45) | 0.6931 / 0.2500 | 0.7096 / 0.2582 | 0.7048 / 0.2557 |
| LEC | 206 (117) | 0.6931 / 0.2500 | 0.6936 / 0.2502 | 0.6869 / 0.2469 |
| LCS | 166 (62) | 0.6931 / 0.2500 | 0.6903 / 0.2486 | 0.6911 / 0.2490 |
| LTA | 96 (34) | 0.6931 / 0.2500 | 0.7033 / 0.2551 | 0.7057 / 0.2562 |

### 4. Confirmation scores by league group and season (level: games)

*(Tuning folds contain 2025 games only, so their per-season table is identical to the tuning league-group table above.)*

| League group | Season | Games (series) | `constant_50` LL / Brier | `blue_side_rate` LL / Brier | `v0_retrained` LL / Brier |
|---|---:|---:|---:|---:|---:|
| LCK | 2025 | 112 (45) | 0.6931 / 0.2500 | 0.7096 / 0.2582 | 0.7048 / 0.2557 |
| LCS | 2026 | 166 (62) | 0.6931 / 0.2500 | 0.6903 / 0.2486 | 0.6911 / 0.2490 |
| LEC | 2025 | 83 (30) | 0.6931 / 0.2500 | 0.6930 / 0.2499 | 0.6845 / 0.2457 |
| LEC | 2026 | 123 (87) | 0.6931 / 0.2500 | 0.6940 / 0.2504 | 0.6886 / 0.2477 |
| LTA | 2025 | 96 (34) | 0.6931 / 0.2500 | 0.7033 / 0.2551 | 0.7057 / 0.2562 |

---

## Superseded results (pre-F3-fix, 444 tuning / 560 confirmation Draft games)

*Superseded on 2026-12-26 after F3-fix (`DECISIONS.md` D-010) recovered 52 draft-undo games (+3 tuning, +20 confirmation, +29 vault). Kept for auditability.*

All tables below are at the **game level** (`1` row per game) in the **Draft universe** (`draft_eligible == True`; denominator = 444 tuning games, 560 confirmation games; vault excluded). Note per `DECISIONS.md` D-008: all tuning folds are 2025 games; non-vault 2026 games (LCS 2026 and LEC 2026) appear only in confirmation folds.

### 1. Pooled benchmark scores (level: games)

| Split | Model | Games (series) | Log loss | Brier | Cal. intercept | Cal. slope |
|---|---|---:|---:|---:|---:|---:|
| Tuning (Blocks 3–5, 2025) | `constant_50` | 444 (209) | 0.6931 | 0.2500 | n/a | n/a |
| Tuning (Blocks 3–5, 2025) | `blue_side_rate` | 444 (209) | 0.6899 | 0.2484 | 1.3490* | -7.7696* |
| Tuning (Blocks 3–5, 2025) | `v0_retrained` | 444 (209) | 0.6856 | 0.2462 | -0.0346 | 1.2265 |
| Confirmation (Blocks 6–9, 2025–2026) | `constant_50` | 560 (250) | 0.6931 | 0.2500 | n/a | n/a |
| Confirmation (Blocks 6–9, 2025–2026) | `blue_side_rate` | 560 (250) | 0.6973 | 0.2521 | 0.3471* | -4.5017* |
| Confirmation (Blocks 6–9, 2025–2026) | `v0_retrained` | 560 (250) | 0.6959 | 0.2513 | -0.0753 | 0.3851 |

\* `constant_50` has zero variance in `logit(p)` (slope unidentified, `n/a`). `blue_side_rate` is constant within each block and varies only slightly across blocks, so its pooled calibration slope is noisy/uninformative.

### 2. Paired series bootstrap: `v0_retrained` minus `blue_side_rate`

Resampling **whole series** (2,000 resamples, seed `42`). Negative values mean `v0_retrained` has lower (better) loss than `blue_side_rate`.

| Split | Metric | Games (series) | Point diff | 95% CI | Includes 0? |
|---|---|---:|---:|---:|---|
| Confirmation (primary) | Log loss | 560 (250) | -0.0014 | [-0.0090, +0.0058] | Yes |
| Confirmation (primary) | Brier | 560 (250) | -0.0008 | [-0.0045, +0.0028] | Yes |
| Tuning (reference) | Log loss | 444 (209) | -0.0043 | [-0.0117, +0.0027] | Yes |
| Tuning (reference) | Brier | 444 (209) | -0.0022 | [-0.0058, +0.0013] | Yes |

### 3. Scores by league group (level: games)

**Tuning folds** (denominator = 444 Draft games; 2025 only — no LCS games in tuning):

| League group | Games (series) | `constant_50` LL / Brier | `blue_side_rate` LL / Brier | `v0_retrained` LL / Brier |
|---|---:|---:|---:|---:|
| LCK | 191 (79) | 0.6931 / 0.2500 | 0.6920 / 0.2494 | 0.6874 / 0.2471 |
| LEC | 103 (41) | 0.6931 / 0.2500 | 0.6741 / 0.2405 | 0.6618 / 0.2344 |
| LTA | 150 (89) | 0.6931 / 0.2500 | 0.6982 / 0.2525 | 0.6997 / 0.2532 |

**Confirmation folds** (denominator = 560 Draft games):

| League group | Games (series) | `constant_50` LL / Brier | `blue_side_rate` LL / Brier | `v0_retrained` LL / Brier |
|---|---:|---:|---:|---:|
| LCK | 109 (44) | 0.6931 / 0.2500 | 0.7098 / 0.2583 | 0.7074 / 0.2570 |
| LEC | 202 (115) | 0.6931 / 0.2500 | 0.6933 / 0.2501 | 0.6870 / 0.2469 |
| LCS | 155 (58) | 0.6931 / 0.2500 | 0.6905 / 0.2487 | 0.6932 / 0.2500 |
| LTA | 94 (33) | 0.6931 / 0.2500 | 0.7028 / 0.2548 | 0.7059 / 0.2564 |

### 4. Confirmation scores by league group and season (level: games)

*(Tuning folds contain 2025 games only, so their per-season table is identical to the tuning league-group table above.)*

| League group | Season | Games (series) | `constant_50` LL / Brier | `blue_side_rate` LL / Brier | `v0_retrained` LL / Brier |
|---|---:|---:|---:|---:|---:|
| LCK | 2025 | 109 (44) | 0.6931 / 0.2500 | 0.7098 / 0.2583 | 0.7074 / 0.2570 |
| LCS | 2026 | 155 (58) | 0.6931 / 0.2500 | 0.6905 / 0.2487 | 0.6932 / 0.2500 |
| LEC | 2025 | 83 (30) | 0.6931 / 0.2500 | 0.6929 / 0.2499 | 0.6857 / 0.2463 |
| LEC | 2026 | 119 (85) | 0.6931 / 0.2500 | 0.6935 / 0.2502 | 0.6879 / 0.2473 |
| LTA | 2025 | 94 (33) | 0.6931 / 0.2500 | 0.7028 / 0.2548 | 0.7059 / 0.2564 |

## Review notes (Claude, 2026-12-26)
- Independent recalculation of all three benchmarks matches these predictions exactly (largest difference about 1e-16, 1,004 games).
- The blue-side rate's calibration slopes (−7.77, −4.50) are meaningless because its prediction barely varies; read them as n/a. To fix in passing: report n/a when the spread of logit(p) is tiny, not only when it is zero.
- Blue won 48.9% of confirmation games against 51–54% in training, which is why constant 50% beats the blue-side rate there. Recorded in `docs/research/FINDINGS.md`.

## Verdict
The evaluation harness, metrics, as-of feature framework (with future-shuffle leakage check), and all three benchmarks are built and verified with 34/34 synthetic-data unit tests passing. On the current post-F3-fix Draft universe, retrained `v0` produces a log loss of **0.6850** on tuning folds (n = 447 games, 210 series) and **0.6947** on confirmation folds (n = 580 games, 258 series), right in the ~0.69 range reported in `docs/V0_BRIEF.md` (pre-F3-fix was 0.6856 / 0.6959). On confirmation folds, `v0_retrained` remains statistically indistinguishable from `blue_side_rate` (log loss difference `-0.0027`, 95% series-bootstrap CI `[-0.0099, +0.0047]`, calibration slope `0.5596`), confirming that v0 is a weak baseline for Track B models to beat.

## What it changes
- Shared evaluation infrastructure (`metrics.py`, `asof.py`, `benchmarks.py`) is now ready for Track B and Track C experiments without duplicating scoring or fold logic.
- Establishes the official F4 benchmark numbers on tuning (447 Draft games) and confirmation (580 Draft games) folds for all future comparison tables (`PROTOCOL.md` §6).

## JetBrains tools used
Implemented `src/research/metrics.py`, `src/research/asof.py`, `src/research/benchmarks.py`, their unit tests, and `research/F4_evaluation_and_benchmarks/run.py`, and executed `pytest` and the benchmark runner via Junie in PyCharm using the `.venv` Python 3.13.5 interpreter.
