# Findings: sampling density and whole-object alignment

Oracle geometry, oracle per-relationship transforms, relationship set handle–peg + cup–peg (HP + CP). The detector is unchanged. Upstream code is commit `a3c67e1`, unmodified. See `IMPLEMENTATION_AUDIT.md` for formulas and line numbers, and `PROTOCOL.md` for the design.

## Summary

1. Neither whole-object objective normalizes per semantic part. Our Kabsch pools all points globally. Upstream `mask_and_cost_batch_pt` normalizes per relational label (near-the-other-part versus far), and both labels mix cup and handle points. This was established by reading the code and confirmed by unit tests on the upstream function.
2. When HP and CP agree, density has no effect. Kabsch is invariant to 1e-12 m. The upstream objective lands within 2.1 mm on average (5.4 mm at most) of the target at every ratio; that is optimizer noise, with no trend.
3. When HP and CP conflict, density decides the pose in both objectives. In both, increasing cup density moves the prediction toward the CP target and away from the HP target.
   - **Kabsch** gives a smooth weighted average that follows the cup's share of points.
   - **Upstream Chamfer** behaves like a switch: it snaps to the HP target when the handle is denser and to the CP target once the cup is 2:1 or denser. At 1:1 it is bistable across seeds.
4. Physically, the bias matters through initial penetration, not eventual hanging. Every conflicting placement eventually hangs. Cup-heavy placements fail the −4 mm tolerance.
5. Unexpected: the detector accepts mugs whose weight is mostly carried by the rack's base plate. This affects every handle-raised (+25 mm) trial here, and, on read-only inspection, Experiment 3's handle-raised mugs.

## 1. Geometric results

Fraction of the way from the HP target (0) to the CP target (1), duplicate mode. Kabsch is averaged over 5 seeds and the upstream objective over 3 seeds.

| cup:handle | 1:20 | 1:10 | 1:5 | 1:2 | 1:1 | 2:1 | 5:1 | 10:1 | 20:1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count share \(\rho/(\rho+1)\) | 0.05 | 0.09 | 0.17 | 0.33 | 0.50 | 0.67 | 0.83 | 0.91 | 0.95 |
| Kabsch, handle +25 mm | 0.17 | 0.25 | 0.34 | 0.45 | 0.53 | 0.63 | 0.77 | 0.85 | 0.92 |
| Kabsch, cup r 82 mm | 0.07 | 0.12 | 0.20 | 0.36 | 0.52 | 0.68 | 0.84 | 0.91 | 0.95 |
| Kabsch, low handle / high cup | 0.17 | 0.25 | 0.34 | 0.45 | 0.53 | 0.63 | 0.77 | 0.85 | 0.92 |
| upstream, handle +25 mm | 0.02 | −0.01 | 0.01 | 0.17 | 0.62 | 0.98 | 1.00 | 0.99 | 0.96 |
| upstream, cup r 82 mm | −0.02 | 0.19 | 0.34 | 0.43 | 0.49 | 0.56 | 0.97 | 0.96 | 0.99 |
| upstream, low handle / high cup | 0.07 | 0.08 | 0.03 | 0.05 | 0.75 | 1.00 | 1.02 | 0.98 | 0.98 |

Kabsch:

- Kabsch tracks the count share. Its residual departure, up to 0.12 at 1:20, comes from the rotation the solver adds when the two parts' centroids are offset across the conflict direction.
- Across the ratio sweep, the pose moves up to 13.4 mm and 4.9° from the 1:1 prediction on the handle-raised mug, and 16.7 mm and 6.6° on the low-handle mug.
- Duplication and resampling differ by at most 0.012 in the fraction toward CP. The effect is numerical weighting, not coverage.

Upstream objective:

- On the two 25–32 mm translation conflicts, every handle-heavy ratio stays within 0.17 of the HP target, and every ratio of 2:1 or more lands within 0.04 of the CP target.
- At 1:1 the seeds split: 0.41, 0.45, 0.99 on the handle-raised mug, and 0.38, 0.92, 0.96 on the low-handle mug.
- The smaller cup-radius conflict (9 mm, 1.5°) is gradual from 1:20 to 2:1, then jumps.
- Duplication and resampling differ by up to 0.19. Coverage matters more here, as expected for nearest-neighbour costs.
- The pose moves up to 25.1 mm and 32.1 mm from the 1:1 prediction, which is the full HP-to-CP separation.

Residuals on the fixed evaluation points move in opposite directions in both objectives (`residuals_vs_ratio.png`): the HP residual rises and the CP residual falls as cup density increases.

The trained per-axis scale deviates from 1 by up to 5% at 1:1 on conflicts (y 0.953 on the cup-radius mug, z 1.033 on the handle-raised mug), and stays within 0.3% at 1:20 and 20:1. Fixing the scale (`psw_chamfer_fixed_scale`, seed 0) keeps the switch. It moves the switch point: 1:1 gives 0.38 instead of 0.62 on the handle-raised mug, and 1.03 instead of 0.49 on the cup-radius mug. Scale training is not what causes the switch.

### Within-part density, with equal counts (skew mode)

- **Kabsch:** moving cup density toward the handle-side half shifts the pose modestly on the two z-conflicts, from 0.46 to 0.63. It has no effect on the cup-radius conflict, which stays at 0.52 for every skew. That conflict is mostly along y, and a centroid shift along y produces no rotational lever arm.
- **Upstream:** the response is large and non-monotonic.
  - Handle-raised mug: 0.05 to 0.81 across skews.
  - Low-handle mug: about 0.02 from 1:20 through 5:1, then 0.33 and 0.47 at 10:1 and 20:1.
  - With equal counts and uniform density, the low-handle mug lands on the HP target (0.01). Duplicate-mode 1:1, also equal counts but with 48 rather than 240 points, gives 0.75.

The upstream outcome near balance therefore depends on sampling details, not only on the count ratio.

## 2. Physical results

Counts are admissible / eventual hanging / trials, over the three conflicting conditions.

| Objective | Mode | Handle-heavy (1:20–1:2) | 1:1 | Cup-heavy (2:1–20:1) |
| --- | --- | --- | --- | --- |
| Kabsch | duplicate | 60 / 60 / 60 | 15 / 15 / 15 | 24 / 60 / 60 |
| Kabsch | resample | 60 / 60 / 60 | 15 / 15 / 15 | 23 / 60 / 60 |
| Kabsch | skew | 60 / 60 / 60 | 15 / 15 / 15 | 60 / 60 / 60 |
| upstream | duplicate | 36 / 36 / 36 | 6 / 9 / 9 | 5 / 36 / 36 |
| upstream | resample | 36 / 36 / 36 | 6 / 9 / 9 | 4 / 36 / 36 |
| upstream | skew | 35 / 36 / 36 | 7 / 9 / 9 | 32 / 36 / 36 |

The compatible conditions are admissible in every trial: 270/270 for Kabsch and 162/162 for the upstream objective.

Every lost admissible success in this experiment is an initial penetration deeper than 4 mm, and every one of those placements eventually hangs. Admissibility is lost once the pose is far enough toward the CP target:

- Kabsch keeps admissibility up to 0.65–0.87 toward CP, depending on the mug.
- Upstream CP-target placements start between −6 and −14 mm.

This repeats Experiment 3's pattern, where the cup–peg target itself penetrates on these mugs. Density bias therefore changes admissible transfer success without changing eventual hanging.

### Detector check: support from the rack base

Diagnostic columns in `physical_results.csv` record:

- `rack_base_frac`, the fraction of the detector window with mug contact on the rack base;
- `load_share_rack_base`, `load_share_peg`, `load_share_rack_pole`, and `load_share_floor`, the mean upward contact force from each part divided by the mug weight, over the same window;
- `diag_peg_supported_hanging`, which is true when the mug is hanging and less than 50% of its weight is on the rack base.

The detector outcome itself is not changed.

- Every trial on the handle-raised (+25 mm) mug, all 225 across all objectives, touches the rack base for the whole final window. Below 0.63 toward CP, the base carries 72–87% of the weight. At 0.77 or more, the base carries about 22%.
- The nominal, raised-peg, cup-radius, and low-handle conditions never touch the base. On the nominal mug, the peg carries 95% of the weight.
- No trial failed only the origin-height criterion, and no trial ended unsettled.

As a result, on the handle-raised mug, the HP-like placements counted as admissible successes are mostly resting on the base. Requiring peg support as well leaves:

- Kabsch: 18 of 135, all at cup-heavy ratios: 10 at 5:1, 7 at 10:1, and 1 at 2:1;
- upstream: 6 of 81, mostly at cup-heavy skew.

On this one mug, a cup-heavy density bias improves real hanging until penetration takes over. On the other two conflicting mugs it only hurts. The physical effect of density bias depends on the condition.

Experiment 3 was not modified. A read-only replay of its trial scenes shows:

- **Handle +25 mm, handle–peg:** 87% of the weight on the base, though reported as hanging. This mug was also Experiment 3's Stage 2 demonstration mug.
- **Handle +40 mm, handle–peg:** 83% of the weight on the base. This is the case Experiment 3 described as hanging but failing the 5 cm origin-height test.
- **Nominal, handle −25 mm, cup radius 82 mm, low handle / high cup:** no base contact.

## 3. Answers

1. **Is the upstream PSW objective susceptible?** Yes, in its final whole-object alignment, because relational-label pools mix cup and handle points. It is not normalized per semantic part, so the between-part count bias exists there. Per-part shape reconstruction and per-relationship `infer_relpose` cannot mix parts, so between-part counts do not affect them.
2. **Does our Kabsch show the effect?** Yes, more predictably. It is a count-weighted average. Experiment 3's HP + CP subset sat at 0.60 toward CP on all three conflicting mugs, exactly the 288/480 cup share of the fixed sampler.
3. **Geometry, physics, or both?** Geometry always, when the relationships conflict. Physics through admissibility (penetration), not through eventual hanging. On the handle-raised mug, the change in base versus peg support is masked by the detector.
4. **When does density matter?** Only when the selected relationships predict different poses. Kabsch effects scale with the conflict size (25–32 mm conflicts produce 13–17 mm shifts). For the upstream objective, the ratio decides which target wins. Near balance, its result also depends on sampling details and the optimizer seed.

## Established versus hypothesized

Established, in this oracle setting:

- the formulas and the normalization structure of each objective;
- invariance under compatible targets;
- the monotonic pull toward the denser part under conflict, in both objectives;
- the count-share law for Kabsch;
- switch-like upstream behaviour on these three mugs;
- the penetration-driven loss of admissibility;
- rack-base support on the handle-raised mugs.

Hypothesized, not tested:

- **Mechanism of the switch:** the upstream switch comes from the unsquared, one-sided, nearest-neighbour cost being mode-seeking, combined with label pools that let either part match the other.
- **Full pipeline:** the same behaviour occurs with learned reconstructions, where observation and constraint clouds differ and residuals at the correct pose are not zero.
- **Real ratios:** typical segmented mug scans produce cup:handle ratios in the switching range.

## Limitations

- **Pipeline scope:**
  - The full learned PSW pipeline was not run. No warp models or demonstrations ship with the repository.
  - The constraint and the observation use the same sampled points.
  - Relational labels are computed on the oracle sample.
- **Statistical precision:**
  - The upstream objective has 3 seeds; Kabsch has 5.
  - Repeated GPU runs differ by about 1 mm.
  - The upstream noise floor is about 2 mm.
- **Scope of conditions:**
  - Only the HP + CP relationship set was tested.
  - Skew varies density only inside the cup.
  - The conflicting conditions use the nominal rack.
- **Detector diagnostic:** the base-support diagnostic and its 50% load cut-off are new and have not been validated against labels.

## Files

- `IMPLEMENTATION_AUDIT.md`, `PROTOCOL.md`, `sampling_configs.json`
- `alignment_results.csv`: 1107 rows across three objectives
- `physical_results.csv`: same rows, with 809 distinct simulated poses
- `kabsch_predictions.json`, `psw_predictions.json`, `psw_predictions_fixed_scale.json`
- Plots:
  - `pose_toward_cp_vs_ratio.png`
  - `pose_displacement_vs_ratio.png`
  - `pose_rotation_vs_ratio.png`
  - `residuals_vs_ratio.png`
  - `penetration_vs_ratio.png`
  - `success_vs_ratio.png`
- `videos/`: low-handle mug at 1:20, 1:1, and 20:1 for both objectives; handle-raised mug clips that hang after penetrating and with base contact; `videos/frames/` holds stills used for review.

## Commands and tests

```bash
.venv/bin/python run_chamfer_density.py prepare
.venv-psw/bin/python psw_density_alignment.py --workers 2 --seeds 0,1,2
.venv-psw/bin/python psw_density_alignment.py --fixed-scale --workers 2 --seeds 0 --match conflict --match __duplicate__
.venv/bin/python run_chamfer_density.py evaluate
.venv-psw/bin/python plot_chamfer_density.py
.venv/bin/python run_chamfer_density.py videos
.venv/bin/python -m unittest tests.test_chamfer_density      # 13 tests, OK
.venv-psw/bin/python -m unittest tests.test_psw_objective    # 5 tests, OK
```

The earlier suites (`test_evaluation`, `test_part_relevance`, `_v2`, `_v3`: 27 tests) still pass. Earlier result directories were not written.
