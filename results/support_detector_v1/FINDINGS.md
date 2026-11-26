# Stage 1 findings: support-aware hanging detector (PROVISIONAL)

## Result

The force measurement is verified. Total vertical contact support matches gravity to within \(1.4\times10^{-4}\) of the mug weight in all 102 cases. The sign convention is confirmed, and a second rollout reproduces the original to 1e-12 m.

Both the original detector and the support detector, frozen at τ = 0.60, are perfect on the clear reference cases:

| Split | Detector | TP | FN | FP | TN | Accuracy | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Development (39 clear) | original | 17 | 0 | 0 | 22 | 1.00 | 1.00 | 1.00 |
| Development | support, τ = 0.60 | 17 | 0 | 0 | 22 | 1.00 | 1.00 | 1.00 |
| Held-out (40 clear) | original | 18 | 0 | 0 | 22 | 1.00 | 1.00 | 1.00 |
| Held-out | support, τ = 0.60 | 18 | 0 | 0 | 22 | 1.00 | 1.00 | 1.00 |
| Held-out | support, τ = 0.60, with height test | 18 | 0 | 0 | 22 | 1.00 | 1.00 | 1.00 |

Every τ from 0.25 to 0.90 is perfect on the development clear cases (`threshold_sweep.csv`). τ = 0.60 is the median of that tie. The clear cases therefore do not validate a threshold, and they do not separate the two detectors.

## The cases that matter are the ambiguous ones

17 of 96 cases, plus all 6 supplementary cases, are ambiguous under the pre-registered reference rule. On these the detectors disagree, and no independent reference exists.

| Case | Original | Support (0.60) | Handle–peg share | Base share | Drop when pegs removed | Drop when base removed |
| --- | --- | --- | --- | --- | --- | --- |
| `mixed_01` (handle +25 mm, nominal rack) | hang | no | 0.11 | 0.87 | 6.2 cm | 0.8 cm |
| `mixed_05` (raised and extended handle) | hang | no | 0.25 | 0.73 | 5.3 cm | 0.5 cm |
| `clear_hang_21` (handle +15 mm, t = 0.75) | hang | no | 0.21 | 0.74 | 4.0 cm | 0.5 cm |
| `low_height_03` (short cup, peg −30 mm) | hang | no | 0.33 | 0.59 | 2.0 cm | 1.0 cm |
| `supp_low_03` (long peg −70 mm) | hang | no | 0.15 | 0.85 | 2.4 cm | — |
| `clear_hang_06`, `_14`, `_20` | hang | hang | 0.84–0.89 | 0.10–0.14 | 3.6–4.6 cm | ≤ 0.4 cm |
| `supp_low_00` | hang | hang | 0.64 | 0.36 | 0.5 cm | — |

The handle +25 mm and similar mugs are **base-loaded but peg-capable**. The base carries most of the weight, yet removing the base lowers the mug by less than 1 cm before the peg takes the load, while removing the pegs drops it 4–6 cm. Whether this counts as hanging depends on the task definition:

- under a load-based definition ("substantially supported by the peg"), it is not hanging;
- under a capability-based definition ("the peg would hold it"), it is.

This requires human adjudication. The revised detector implements the load-based reading the request described.

Threshold sensitivity on ambiguous cases: their handle–peg shares are 0.09–0.58 and 0.64–1.00, so every τ in (0.58, 0.64] gives the same classifications. The frozen 0.60 sits 0.02 above two cases (0.57 and 0.58), both rejected by both detectors anyway because they also fail other criteria. τ = 0.65–0.79 would additionally reject `supp_low_00`.

## Coverage gaps and failure cases

- **Low-height genuine hangs:** none could be constructed. Lowering the peg (−30 to −90 mm, including 1.5× longer pegs) always brought the cup onto the base plate or the floor. On this rack, low origin height and non-peg support are confounded. The original 5 cm height test acted mainly as an indirect detector of base or floor support. The case for removing it rests on the handle-raised mugs, which are base-loaded and still pass the height test (origin 7–8 cm). No genuinely low hang was observed for the height test to reject.
- **Swinging hangs:** only 2 of 12 roll-perturbed hangs were still moving at 15 s. Both detectors accept them; the settling metric reports the motion separately.
- **Transient catches:** neither design produced a mug still caught at the window. Both ended on the floor or base.
- **Visual review error:** I labeled `supp_low_02` "hang" from frames, but 99% of its weight is on the floor. Visual review cannot judge contact or load reliably, which is why the force measurement and counterfactuals are needed.

## Status

The revised detector is **provisional**. Its measurements are verified, and it agrees with the original detector on every clear case. Its distinguishing decisions concern base-loaded configurations, and no independent ground truth exists for them. Those configurations, listed above and in `validation_cases.csv` under reference `ambiguous`, need human adjudication of the intended task definition.

Downstream stages report the original detector, the support-aware detector at τ = 0.60, and the support shares, so readers can apply either definition.

## Files

- `cases.json`, `supplementary_cases.json`, `scenes/`, `measurements/`
- `review_sheets/` (unlabeled), `review_labels.csv`, `review_labels_supplement.csv`
- `validation_cases.csv`, `validation_summary.json`, `threshold_sweep.csv`, `frozen_detector.json`
- `support_shares_and_threshold.png`
- `videos/`: clear hang, swing, base rest, base-loaded handle +25 mm, base-only, original/support disagreement, floor, transient, low peg, and the frame-review error
- Tests: `tests/test_support_detector.py`, 10 passing
- Runtime: about 0.4 s per case on one core (rollout, second pass and three counterfactuals); 102 cases in about 12 s with 10 workers.
