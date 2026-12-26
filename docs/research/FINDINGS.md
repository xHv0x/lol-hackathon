# Findings

The running summary of what the research has shown, kept short and up to date. Each finding links to the experiment behind it. This becomes the methodology write-up for the submission.

Aggregates only (`DECISIONS.md` D-005). Every number comes with its game count.

## Data and sample

- **The blue-side advantage isn't stable over time.** Blue won 51–54% of the games each training set saw, but 48.9% of the 560 confirmation-fold games (Draft universe, game level), and 40.4% of the 109 LCK confirmation games. With 560 games the standard error of a win rate is about 2 points, so the drop is roughly two standard errors: possibly a real shift (late 2025 and 2026, a different mix of leagues), possibly partly chance. The side term should be shrunk and allowed to vary by league and season, not fixed. (F4; Claude's recalculation, 2026-12-26.)

## The early game (G15 and alternatives)

- *(none yet)*

## What the draft explains

- **On confirmation folds nothing beats a coin flip so far.** Log loss on 560 games (250 series): constant 50% 0.6931, v0 retrained 0.6959, blue-side rate 0.6973. v0 vs. blue-side rate: −0.0014, 95% series-bootstrap interval [−0.0090, +0.0058]. On the 444 tuning games, v0 did better (0.6856 vs. 0.6899 for the blue-side rate and 0.6931 for 50%); its gain over the blue-side rate there is also within noise ([−0.0117, +0.0027]). **Constant 50% is the bar every later model has to clear.** (F4.)
- **v0's draft signal is small and overconfident.** Calibration slope on confirmation folds 0.39: its spread of predictions would need shrinking to about 40% to be calibrated. The fixed pooling strength of 100 games is too weak for this sample. (F4.)

## Exposure and recovery

- *(none yet)*

## Ideas the data did not support

- *(none yet)*
