# Stage 2 findings: reassessment under the provisional support detector

The detector is provisional (Stage 1). Numbers below use τ = 0.60. Replay of the original detector matches the stored label in every row: 240/240, 176/176, 224/224, 256/256, and 1107/1107, after reading Experiments 1 and 2's stored "hanging" column as hanging and within the 4 mm tolerance.

## What changes

| Experiment | Original hanging | Revised hanging | Original admissible | Revised admissible | Hang to not-hang |
| --- | --- | --- | --- | --- | --- |
| v2 validation | 127/240 | 124/240 | 121/240 | 118/240 | 3 |
| Experiment 1 | 145/176 | 125/176 | 122/176 | 105/176 | 23 |
| Experiment 2 | 173/224 | 159/224 | 151/224 | 140/224 | 16 |
| Experiment 3 | 252/256 | 223/256 | 227/256 | 202/256 | 29 |
| Density baseline | 1107/1107 | 951/1107 | 947/1107 | 792/1107 | 156 |

Five rows move the other way (not hanging to hanging). All have origin height 4.3–4.9 cm, handle–peg share 0.72–0.76, and base share 0.28–0.33. The original detector rejected them for height. The support detector accepts them. They are base-contacting hangs and would be ambiguous under the Stage 1 reference rule.

The three v2 changes are `mug_scale_105/t002` (share 0.57, just under 0.60), `t003` (0.17), and `t038` (0.20). The 69 manually labeled v2 trials do not change: 33 visual successes stay hanging and 36 visual failures stay not hanging.

Per subset, admissible success falls by about 2/22 in Experiment 1 and 2/28 in Experiment 2 for handle–peg, cup–peg, and handle–peg+cup–peg alike. The tie between those three is unchanged. Experiment 3 handle–peg falls from 31/32 to 26/32 admissible; cup–peg from 25/32 to 23/32. Handle–peg remains ahead, by less.

## Demonstrations

| Demonstration | Used for | Revised status | Handle–peg share | Base share |
| --- | --- | --- | --- | --- |
| Exp 1 D0, Exp 2 D0/D1/D3/Dsame, Exp 3 D0, Dcup, Rpeg | selection | valid | ≥ 0.74 | 0 |
| Exp 2 D2 (peg −18 mm) | selection | **invalid** | 0.29 | 0.61 |
| Exp 3 Dhandle (handle +25 mm) | mug-only and combined selection | **invalid** | 0.15 | 0.82 |

Dhandle is the demonstration Stage 1 already flagged. Several feasibility references are also invalid, including Exp 1's angled-peg and lowered-peg references and Exp 3's raised-handle references. Two Exp 2 held-out racks (`hold_angle_+18`, `hold_dz_-0.030`) had no original admissible reference; the new search also found none. That is not a proof they cannot hang.

## Corrected selection

The replacement search found a support-aware hang for D2 (t = 0.85, yaw 0, handle–peg share 0.95, no base contact) and for Dhandle (t = 0.95, yaw 0, share 0.78, base share 0.19). The Dhandle replacement still touches the base, so it is a better demonstration than the original and is still not a clean peg hang. It is the first pose in the pre-registered grid that passes τ = 0.60.

**Experiment 2.** Replacing D2 changes the deployed subset for `three_diverse`, `four_diverse`, `two_peg_D0_D2`, and `two_peg_D1_D2` from handle–peg or handle–peg+cup–peg to cup–peg+cup–trunk. On the original feasible pool the corrected deployment scores 17/26 revised admissible against 18/26 for the originally deployed subset. The change is one geometry. It does not establish that the new subset is better, and it removes the earlier appearance that diverse rack demonstrations select handle–peg.

**Experiment 3.**

- `single_nominal` is unchanged: all seven subsets tied, name tie-break `cup-peg`. Held-out revised admissible 7/10 (was 8/10).
- `rack_only` still ties handle–peg, cup–peg, and handle–peg+cup–peg at 3.0 mm. The deployed name flips from handle–peg+cup–peg to handle–peg because a re-parsed Rpeg pose changes a rotation of about 10⁻⁶ degrees. That is tie-break noise. The three subsets score 8/10, 7/10, and 9/10 revised admissible on the same ten mugs.
- `mug_only` no longer isolates handle–peg. With the replacement demonstration, handle–peg's cross-demonstration error is 21 mm, cup–peg is 26 mm, and handle–peg+cup–peg is 24 mm. All three are inside the 5 mm tie tolerance. The original unique selection (2 mm versus 21 mm) depended on the base-supported demonstration. Held-out revised admissible is 8/10 for handle–peg and 9/10 for handle–peg+cup–peg.
- `mug_and_rack` likewise returns to a three-way tie.

## What still stands

- A single demonstration does not distinguish the seven subsets.
- Rack variation alone does not separate handle–peg from cup–peg. Both stay inside the tie.
- The claim that mug variation uniquely identifies handle–peg does **not** stand once the demonstration has to be peg-supported. The three peg-involving subsets tie again.
- Handle–peg still has a higher admissible rate than cup–peg on the Experiment 3 sweep (26/32 versus 23/32), but the held-out gap of 10/10 versus 8/10 shrinks to 8/10 versus 7/10, and handle–peg+cup–peg is 9/10.
- Eventual hanging remains higher than admissible success. Most of the new losses are base-supported poses the original detector called hangs, especially the raised-handle family and the density sweep (156 of 1107).

## Files

`paired_v2.csv`, `paired_exp1.csv`, `paired_exp2.csv`, `paired_exp3.csv`, `paired_density.csv`, `demonstrations.csv`, `reassessment_summary.json`, and `corrected/` (screening, selection, held-out). Runtime: 1814 scenes in about 70 s with 10 workers; screening 85 geometries in about 15 s.
