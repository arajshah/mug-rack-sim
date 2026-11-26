# Chamfer held-out pilot

Thirty-six alignments: three objectives, four geometries, three fresh point-count ratios, sampling seed 2. These are four geometries, not 36 independent cases. The development sweep was not rerun.

## Method

Objectives are the implementations in `mugrack/chamfer_costs.py` and `psw_density_alignment.py`. `original` is the upstream unsquared, label-pooled cost. `part` is unsquared Chamfer with equal weight on the cup and the handle. `squared_part` squares the distance and uses that same part average. Adam, learning rate 0.01, 100 steps, 180 initial rotations, and optimizer seed 1234 are unchanged. Per-axis scale is trained and then discarded from the pose.

Sampling is `resample` from `mugrack/density.py`: the sparser part has 48 fresh points and the denser part has 48 times the ratio. Ratios are cup:handle 1:5, 1:1, and 5:1. Seed 2 was not used in the 720.

Physical success uses `mugrack/capability.py` unchanged. A 15 s rollout is followed by two 15 s branches from that terminal state: remove `rack_base`, then remove `rack_base` and the intended peg. The window is the last 0.6 s. Passes require peg contact above 0.20, floor contact below 0.05, base-removed drop at most 0.05 m and slide at most 0.04 m, and peg-removed drop at least 0.03 m or floor contact at least 0.05. Admissible success also requires initial penetration no deeper than 4 mm. The 60% load rule is not the decision.

Error is the rigid distance from the predicted pose to T_HP. The fraction toward CP is the same projection used in the development analysis. It is undefined when HP and CP coincide.

## Geometries

Chosen from the section-8 list and the catalog by the HP–CP gap only. Development conditions, seeds 0 and 1, and the development clouds were excluded. No physical outcome was consulted.

| Geometry | Kind | HP vs CP |
| --- | --- | --- |
| `compatible_peg_dz_+0.018` | compatible | 0.00 mm, 0.000° |
| `conflict_handle_dz_+0.015` | raised_handle | 15.00 mm, 0.000° |
| `conflict_handle_dz_-0.015` | lowered_handle | 15.00 mm, 0.000° |
| `combined_cup_dy_-0.006_peg_dz_-0.015` | combined | 6.00 mm, 0.000° |

Leakage audit: pilot names found in `results/chamfer_density_v3/runs/`: [].

## References

- `compatible_peg_dz_+0.018` HP: original hang True, capability True, admissible True, penetration None, flag ``.
- `compatible_peg_dz_+0.018` CP: original hang True, capability True, admissible True, penetration None, flag ``.
- `conflict_handle_dz_+0.015` HP: original hang True, capability True, admissible True, penetration None, flag ``.
- `conflict_handle_dz_+0.015` CP: original hang True, capability True, admissible True, penetration -0.0027750221020683436, flag ``.
- `conflict_handle_dz_-0.015` HP: original hang True, capability True, admissible True, penetration None, flag ``.
- `conflict_handle_dz_-0.015` CP: original hang True, capability True, admissible True, penetration -0.002070945698602651, flag ``.
- `combined_cup_dy_-0.006_peg_dz_-0.015` HP: original hang True, capability False, admissible False, penetration None, flag `recatch`.
- `combined_cup_dy_-0.006_peg_dz_-0.015` CP: original hang True, capability True, admissible True, penetration None, flag ``.

No initial contact is inside the 4 mm tolerance. A first scoring pass treated that case as inadmissible. The rollouts were kept and the flag was corrected before these tables. The contact threshold was not changed.

## Results

Pooled medians are over 12 alignments and are pulled by the mix of near-zero and 15 mm conflicts. Read them with the per-geometry table.

| Method | Admissible | Capability hang | Original hang | Opt. failures | 180° flips | Median error to HP | Worst error to HP | Worst rotation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `original` | 10/12 | 10/12 | 12/12 | 0 | 0 | 4.41 mm | 15.31 mm | 3.72° |
| `part` | 10/12 | 11/12 | 12/12 | 0 | 0 | 6.86 mm | 15.96 mm | 3.51° |
| `squared_part` | 12/12 | 12/12 | 12/12 | 0 | 0 | 8.22 mm | 13.22 mm | 3.30° |

Counts are 12 alignments on 4 geometries. They are not a 12-geometry sample. Every original-detector hang is true, including the capability failures. Runtimes were 12.7–23.9 s. The largest trained scale deviation from 1 was 0.047 (`part`, lowered handle, 1:1). No failure coincided with a large scale, and scale was discarded from the pose, so scale is not identified as a cause.

### By geometry, admissible out of 3 ratios

| Geometry | original | part | squared_part |
| --- | --- | --- | --- |
| `compatible_peg_dz_+0.018` | 3 | 3 | 3 |
| `conflict_handle_dz_+0.015` | 3 | 2 | 3 |
| `conflict_handle_dz_-0.015` | 3 | 3 | 3 |
| `combined_cup_dy_-0.006_peg_dz_-0.015` | 1 | 2 | 3 |

Fraction toward CP on the three conflicts, in ratio order 1:5, 1:1, 5:1. Spread is the max minus the min.

| Geometry | original | part | squared_part |
| --- | --- | --- | --- |
| Raised handle, 15 mm | 0.04, 0.40, 1.00 (spread 0.96) | 1.02, 0.45, 0.39 (spread 0.63) | 0.78, 0.59, 0.54 (spread 0.25) |
| Lowered handle, 15 mm | 0.27, 0.46, 0.83 (spread 0.56) | 0.95, 0.47, 0.43 (spread 0.52) | 0.76, 0.58, 0.53 (spread 0.24) |
| Combined, 6 mm | 0.29, 0.24, 0.86 (spread 0.62) | 0.18, 0.45, 0.56 (spread 0.37) | 0.45, 0.58, 0.74 (spread 0.29) |

On the compatible peg, HP and CP coincide, so the fraction is undefined. Errors to that shared pose are 2.4–3.9 mm for `original`, 1.6–2.8 mm for `part`, and 0.17–0.44 mm for `squared_part`.

Most predicted poses have no initial contact: 9/12 `original`, 9/12 `part`, 11/12 `squared_part`. The deepest contacts are −2.57 mm (`original`), −4.20 mm (`part`), and −1.07 mm (`squared_part`).

### Cases where the objective changes admissible success

- Raised handle, cup:handle 1:5. `original` is 1.9 mm from HP (fraction 0.04) and admissible. `part` is 16.0 mm from HP (fraction 1.02), still capability-hanging, but the initial penetration is −4.20 mm, so it is not admissible. `squared_part` is 13.2 mm from HP (fraction 0.78), penetration −1.07 mm, admissible.
- Combined, 1:5. `original` and `part` sit 1.6 mm and 1.3 mm from HP and are flagged `recatch`. `squared_part` is 2.7 mm from HP (fraction 0.45) and is admissible.
- Combined, 1:1. `original` is 1.5 mm from HP and is a `recatch`. `part` (2.8 mm, fraction 0.45) and `squared_part` (3.4 mm, fraction 0.58) are admissible.

The other nine geometry-ratio cells agree: all three methods are admissible.

### Optimization failures

No non-finite pose, determinant failure, rotation above 90° from HP, or 180° flip. All 36 rotations are within 3.72° of T_HP.

## What the three comparisons say

These are observations on this pilot, not a general ranking.

On the compatible peg and the lowered handle, all three methods are admissible on all three ratios. `squared_part` is more accurate when the targets agree, and it moves less across ratios when they disagree, and neither change alters physical success.

On the raised handle, `original` moves from the HP end to the CP end as the cup gets more points, and every pose still hangs. Both targets are capability-admissible references, so the conflict does not decide the hang. `part` at the handle-heavy ratio goes to the CP end and crosses the 4 mm penetration line. That is the one cell where a less accurate pose makes admissible success worse. The hang itself still succeeds.

On the combined geometry, the HP reference is a `recatch` and is not capability-valid. Poses within about 2 mm of that reference fail the same way, even though the original height detector calls them hangs. Poses farther toward CP succeed. `squared_part` is admissible on all three ratios. Its error to HP is worse than the failures next to it. Here better agreement with HP makes physical success worse, because HP is the bad target.

## Research questions

1. `part` shrinks the ratio spread relative to `original` on all three conflicts, but it does not remove it. On the raised handle the handle-heavy cloud still lands on CP (fraction 1.02), which is the reversed resampling slope seen in development.
2. `squared_part` improves accuracy when HP and CP agree (sub-millimetre versus 2–4 mm). On physical transfer it is 12/12 admissible against 10/12 for the other two. The two extra successes are on the combined geometry, where leaving HP is what makes the placement capability-valid. It is not a general gain in hanging.
3. No 180° failure appeared in these 12 `squared_part` runs. That does not estimate how rare the development failures are.
4. Across the three ratios, `squared_part` has the smallest fraction spread on every conflict (0.25, 0.24, 0.29) and is the only method admissible on every cell. `original` is the most ratio-sensitive. `part` is in between and has the only penetration failure.
5. The HP–CP conflict explains the physical differences only where the two targets are not both valid hangs. On the raised and lowered handles both targets are capability-admissible, and ratio movement does not change the hang. On the combined mug-and-rack case only CP is capability-valid, and sitting near HP fails.
6. The differences are consistent inside this pilot and too narrow to justify treating any method as the default. A larger sweep that repeats geometries where both targets hang would mostly repeat a tie.

## Limitations

One sampling seed. Fresh points only, so the copy-bias result is not retested. The combined HP reference is not capability-valid; it was kept and reported rather than replaced. Scale is trained and discarded, with no fixed-scale control. The capability rule was not retuned. These alignments are oracle part clouds and oracle targets, not the learned warp model. Four geometries cannot support a general winner.

Plots: `plots/pose_error_to_hp.png`, `plots/toward_cp_by_ratio.png`, `plots/admissible_by_geometry.png`.

