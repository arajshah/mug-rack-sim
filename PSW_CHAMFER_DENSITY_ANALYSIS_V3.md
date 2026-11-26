# Chamfer density development sweep

The 720 runs are oracle part clouds and oracle handle–peg (HP) and cup–peg (CP) targets, aligned with the upstream pose optimizer. They are not the learned PSW pipeline. The files contain predicted poses only. No physical rollout was stored, so this note does not report hanging rates.

Raw runs: `results/chamfer_density_v3/runs/`. Tables and plots: `results/chamfer_density_v3_analysis/`.

## 1. What was held fixed, and what varied

Fixed for every run: Adam, learning rate 0.01, 100 steps, 180 random initial rotations (`n_angles=15`, `n_batches=12`), optimizer seed 1234, per-axis scale trained and then discarded from the reported pose, one-sided nearest-neighbour matching. The upstream code was not modified.

Varied:

| Factor | Levels | Count |
| --- | --- | --- |
| Objective | `original`, `part`, `density`, `combined`, `squared`, `squared_part` | 6 |
| Condition | `compatible_nominal`; `conflict_handle_dz_+0.025` (25 mm); `conflict_cup_radius_0.082` (9 mm, 1.5°); `conflict_low_handle_high_cup` (32 mm) | 4 |
| Point generation | `duplicate` (copies of one 48-point draw), `resample` (fresh points), `skew` (equal counts, cup density shifted toward the handle side) | 3 |
| Cup:handle count | 1:20, 1:2, 1:1, 2:1, 20:1 | 5 |
| Sampling seed | 0, 1 | 2 |

6 × 4 × 3 × 5 × 2 = 720. All 720 files exist. No NaN costs. Every rotation matrix has determinant 1 within `4×10⁻¹⁶`. These are 120 point clouds, each aligned six ways, not 720 independent geometries. The two seeds are repeats of the same geometry and ratio.

Objective definitions, from `mugrack/chamfer_costs.py`:

| Name | Distance | Matching | Normalization |
| --- | --- | --- | --- |
| `original` | unsquared | nearest neighbour inside each relational label, parts pooled | mean inside a label, then sum over the two labels. Upstream `mask_and_cost_batch_pt` |
| `part` | unsquared | nearest neighbour inside a label and inside a semantic part | mean over labels in a part, then mean over the two parts |
| `density` | unsquared | same as `part` | same part average, but points inside a label are weighted by the square of the clipped nearest-neighbour spacing |
| `combined` | same code path as `density` | same | same |
| `squared` | squared | same pools as `original` | sum of per-label means |
| `squared_part` | squared | same as `part` | mean over labels, then mean over parts |

`density` and `combined` are not two experiments. On all 120 clouds their translations are identical and their rotations differ by at most `2×10⁻⁶` degrees. There is no density-weighted run that keeps the original pooled labels.

Known-correspondence Kabsch was not in these 720 runs. The comparison below uses the earlier Kabsch result: with the fixed 288-cup/192-handle sampler, conflicting translations sat about 0.60 of the way from HP to CP.

## 2. Inventory checks

No failed file, no missing metric, no duplicate configuration. Scale is a real nuisance: the largest absolute deviation of a scale axis from 1 is 0.26 (`original`), 0.23 (`density`/`combined`), 0.21 (`squared`). The reported pose throws that scale away. Three squared runs converged to a 180° flip; see section 5.

Runtimes in the files mix the old Python implementation and the later vectorized one, so the `seconds` column is not a fair speed comparison.

## 3. Compatible targets

When HP and CP are the same pose, distance to that pose in millimetres:

| Objective | Median | 90th percentile | Maximum | Maximum rotation |
| --- | --- | --- | --- | --- |
| `squared_part` | 0.16 | 0.30 | 0.61 | 0.23° |
| `squared` | 0.19 | 0.28 | 0.39 | 0.25° |
| `part` | 1.87 | 3.74 | 4.37 | 0.43° |
| `original` | 2.20 | 3.02 | 3.44 | 0.65° |
| `density` / `combined` | 2.15 | 3.14 | 4.73 | 1.05° |

Squaring the distance, not part normalization, is what tightens the compatible fit. Part normalization does not help here and slightly raises the worst error.

## 4. Conflicting targets and point count

The fraction is the rigid motion's position from the HP target (0) toward the CP target (1), measured on the fixed evaluation cloud. Values are medians of the two seeds.

**Exact duplication.** `part` and `squared_part` do not move when the same points are copied:

| Conflict | `part`, all five ratios | `squared_part`, all five ratios | `original`, 1:20 → 20:1 |
| --- | --- | --- | --- |
| Handle +25 mm | 0.68 | 0.60 | 0.02, 0.10, 0.43, 0.97, 0.95 |
| Cup radius 82 mm | 0.53 | 0.57 | −0.04, 0.45, 0.50, 0.59, 0.90 |
| Low handle / high cup | 0.43 | 0.55 | 0.08, 0.06, 0.65, 1.02, 1.00 |

The standard deviation of that fraction across the five ratios, averaged over the three conflicts, is 0.377 for `original`, 0.268 for `squared`, and 0.000 for `part` and `squared_part`. `density`/`combined` is 0.056: nearly flat, but not the same constant as `part` (0.44, 0.47–0.50, and 0.40–0.70 on the three conflicts).

So on copies, the original unsquared cost does the endpoint snap seen earlier. Squaring softens it into a slope. Equal part weights remove the copy-count effect. The flat value is not 0.60. It depends on the geometry. `squared_part` lands at 0.55–0.60, which is the Kabsch compromise. Unsquared `part` lands at 0.43–0.68.

**Fresh points.** Part normalization does not remove the ratio effect. Mean standard deviation across ratios is 0.255 for `part`, 0.261 for `density`/`combined`, 0.171 for `squared_part`, and 0.380 for `original`. On the handle-raised mug, `part` goes from 0.90 at 1:20 to 0.04 at 20:1. More cup points move the pose toward HP, the opposite of the Kabsch count rule. That reversal is in both seeds. It is a property of nearest-neighbour matching on a new point set, not of the copy-count weight.

**Within-part skew**, equal counts. `original` still moves (mean standard deviation 0.198). `part` moves as well (0.215). `squared` moves least (0.071). Equal part weights do not correct density inside the cup.

Across all non-skew conflict runs, the share of solutions at an endpoint (fraction below 0.15 or above 0.85) is 0.60 for `original`, 0.28 for `squared`, 0.27 for `part`, 0.25 for `density`/`combined`, and 0.03 for `squared_part`. The share sitting between 0.30 and 0.70 is 0.85 for `squared_part` and 0.32 for `original`.

Seed-to-seed absolute differences in the fraction have median about 0.04–0.06 for every objective, and a 90th percentile of 0.23 (`original`) to 0.48 (`part`). Two seeds are enough to see that the endpoint choice is not stable, and not enough to estimate a rate.

Perpendicular translation, away from the HP–CP line, has median 1.3 mm for `original` and 6.5 mm for `squared_part` on conflicts. `squared_part` is stable along the line and less faithful to that line.

## 5. Failures

Three optimizations flipped about 180° and landed about 200 mm from both targets. All are squared distances, seed 0, skew sampling, low-handle mug:

- `squared__conflict_low_handle_high_cup__skew__c1h2__s0` (179.5°)
- `squared_part__conflict_low_handle_high_cup__skew__c1h1__s0` (179.6°)
- `squared_part__conflict_low_handle_high_cup__skew__c1h2__s0` (179.2°)

The matching seed-1 runs are ordinary poses, 12–14 mm from HP and 3–4° off. Scale on the failures is within 0.03 of 1, so this is not the scale degree of freedom running away. No unsquared run did this. Three failures in 720 is an optimization miss under random rotation starts, not a density law.

## 6. Physical reading

These files have no contact, penetration, or hanging fields. Nothing here shows that a flatter density curve hangs more often. The poses that are worth simulating first are the ones where objectives disagree by centimetres on the same cloud:

- Handle +25 mm, duplicate, 1:20: `original` fraction 0.02 versus `part` 0.68. About 16 mm apart on a 25 mm conflict.
- The same mug, resample, 20:1: `original` 0.94 versus `part` 0.04.
- The three 180° failures against their seed-1 twins.

Compatible poses differ by only a few millimetres. Those are unlikely to change hanging, and they are a weak physical test.

## 7. What to take to held-out data

Do not carry `combined` separately from `density`. They are the same objective.

| Keep | Why |
| --- | --- |
| `original` | The baseline. Endpoint snap under both copies and fresh points. Best documented failure. |
| `squared_part` | Only variant that is flat under point copies and rarely at an endpoint, and the most accurate when the targets agree. Still moves under fresh resampling and skew, and it produced two 180° failures. |
| `part` | Shows that equal part weights without squaring remove copy bias but not resampling bias, including the reversed slope. Needed so a held-out gain is not credited to the wrong change. |

`squared` still slopes with the count ratio, so it does not fix the bias. `density` changes the flat duplicate value relative to `part` and does not fix resampling. Leave both out of the first held-out round.

## 8. Held-out plan, not run

Development already used seeds 0 and 1, ratios 1:20, 1:2, 1:1, 2:1, 20:1, modes duplicate, resample, and skew, and the four conditions named above. Do not reuse those clouds.

Use one new seed, 2. Use ratios 1:5 and 5:1, which were not in the 720, plus 1:1 as a matched control. Use `duplicate` and `resample` only.

Geometries, all absent from the 720:

- Mugs, nominal rack: `cup_radius_0.070`, `cup_half_0.125`, `handle_extend_+0.025`, `opening_1.10`.
- Racks, nominal mug: peg height +18 mm, peg angle +10°, pole radius 50 mm.
- Combined: `cup_dy_-0.006` with peg height −15 mm; `handle_dz_-0.015` with peg length scale 0.80.

Methods: `original`, `part`, `squared_part`. Same optimizer budget.

For every predicted pose record penetration, original hanging, the 60% load rule, and the capability rule, separately. Also record the HP-to-CP fraction on the fixed evaluation cloud. A method wins on density robustness only if that fraction's spread across ratios is smaller on both `duplicate` and `resample`, on the held-out geometries, without a worse capability-admissible rate than `original`. Agreement of development loss is not a criterion.

## 9. Open points

Whether the reversed resampling slope survives on held-out mugs is unknown. Whether the 180° squared failures are rare enough to ignore is unknown; two seeds cannot answer that. Density weighting without part normalization was not run. Scale is still trained. None of this has been rolled out in the simulator, so transfer success is untouched.
