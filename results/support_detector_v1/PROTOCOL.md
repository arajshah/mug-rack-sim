# Stage 1 protocol: support-aware hanging detector

## Operational definition (experimental, not Skye's criterion)

Each property is measured separately over the terminal window, which is the last 0.6 s of a 15 s rollout and the same window the original detector uses.

| Property | Measurement |
| --- | --- |
| Engagement | `peg_frac`: fraction of window steps with any handle–peg contact (original detector quantity) |
| Peg support | `share_handle_peg`: mean upward contact force from pegs on handle geoms, divided by mug weight |
| Cup-on-peg support | `share_cup_peg` (not counted as hanging support) |
| Trunk support | `share_pole` |
| Base support | `share_base` |
| Floor support | `share_floor`; `floor_frac` (original) |
| Persistence | `hp_share_persist_frac`: fraction of window steps with handle–peg share ≥ 0.5 |
| Settling | original `settled` (speed thresholds), unchanged |
| Initial admissibility | initial penetration ≥ −4 mm, unchanged |
| Peg capability (counterfactual) | COM drop 1 s after disabling all pegs (`cf_no_pegs_drop_m`), the base (`cf_no_base_drop_m`), or the pole (`cf_no_pole_drop_m`), starting from the terminal state |

**Provisional support-aware hanging:** `share_handle_peg ≥ τ` and `peg_frac > 0.20` and `floor_frac < 0.05`. There is no origin-height test. A variant that keeps the 5 cm height test is reported alongside. τ is chosen on development cases only.

Weight shares are window means. Over a window in which the mug accelerates, the summed share equals \(1 + \bar a_z / g\). The code records both and checks that they agree.

## Validation data

The cases were constructed before any measurement (`cases()` in `run_support_detector.py`), across mug and rack variants: 96 cases in 10 design intents.

- clear hang: 26
- swing: 12
- low height: 6
- base rest: 12
- mixed: 8
- trunk lean: 8
- outside peg: 8
- cup on peg: 4
- floor: 6
- transient: 6

The development and held-out split is stratified by intent and ordered by a SHA-1 hash of the case id: 49 development cases, 47 held-out. A design intent is not a label.

Six supplementary held-out cases (long, lowered pegs) were added after the threshold was frozen, to look for low-height hangs that clear the base.

## Reference labels

1. **Visual review.** The agent reviewed final-state frames (two close views and one wide view per case) stamped only with a sequence number. No intent, measurement or detector output was visible. Labels: `hang`, `rest`, `mixed`, `unclear`. This is agent review, not human ground truth.
2. **Reference rule.** It was fixed before any measurement was read, and is implemented in `reference_label()`:
   - `hang` requires visual hang, a drop of at least 2 cm when the pegs are removed, and no base or floor contact during the window.
   - `not_hang` requires visual rest and a drop of less than 1 cm when the pegs are removed.
   - Everything else is `ambiguous`, and is excluded from accuracy and reported case by case.

## Procedure

Choose τ ∈ {0.05, …, 0.95} by maximizing balanced accuracy on development reference cases. Ties are broken by taking the median tied τ. Write `frozen_detector.json`, then score the held-out cases. The original detector is scored on the same cases.

## Commands

```bash
.venv/bin/python run_support_detector.py build
.venv/bin/python run_support_detector.py measure
.venv/bin/python run_support_detector.py sheets
# agent review -> review_labels.csv (blind)
.venv/bin/python run_support_detector.py evaluate
.venv/bin/python run_support_detector.py supplement
.venv/bin/python run_support_detector.py videos
.venv-psw/bin/python plot_support_detector.py
.venv/bin/python -m unittest tests.test_support_detector
```
