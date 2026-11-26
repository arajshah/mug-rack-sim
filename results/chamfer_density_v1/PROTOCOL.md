# Protocol: sampling density in whole-object pose alignment

## Question

Does an alignment objective that weights individual points move the whole-object pose toward whichever semantic part has more points, or a denser sampling?

This is a hypothesis. A density effect on the predicted pose is a separate finding from a density effect on physical success.

## Fixed inside a condition

- Mug collision geometry, rack geometry, and mass properties (the Experiment 3 catalog).
- D0 interaction points, and the per-relationship transforms \(T_\text{HP}\) and \(T_\text{CP}\). These come from `align_mug` with a single relation. They do not depend on the sampled clouds below.
- The evaluation point sets: `sample_mug_parts(geom)`, 288 cup and 192 handle points on a fixed grid.
- Detector thresholds, 15 s rollouts, and the −4 mm penetration tolerance.

## Conditions

| Name | Kind | Mug | Rack | \(T_\text{HP}\) vs \(T_\text{CP}\) |
| --- | --- | --- | --- | --- |
| `compatible_nominal` | compatible | nominal | nominal | 0 mm, 0° |
| `compatible_raised_peg` | compatible | nominal | peg raised 25 mm | 0 mm, 0° |
| `conflict_handle_dz_+0.025` | conflicting | handle raised 25 mm | nominal | 25.0 mm, 0° |
| `conflict_cup_radius_0.082` | conflicting | cup radius 82 mm | nominal | 9.1 mm, 1.51° |
| `conflict_low_handle_high_cup` | conflicting | handle −20 mm, cup +12 mm | nominal | 32.0 mm, 0° |

The conflicting mugs are admissible Experiment 3 geometries for which handle–peg and cup–peg already disagreed.

## Sampling

Cup points are area-uniform on the lateral cylinder surface, with 4 mm inset from the rims. Handle points are area-uniform on the lateral surfaces of the four capsules, with each capsule chosen in proportion to its length. Caps are excluded in both, as in the existing sampler.

Cup:handle ratios are 1:1, 2:1, 5:1, 10:1, 20:1, and the reverses 1:2, 1:5, 1:10, 1:20. The sparser part always has 48 points.

| Mode | What changes |
| --- | --- |
| `duplicate` | One 48-point base sample per part, tiled k times. Coverage is identical across ratios; only numerical weight changes. |
| `resample` | Fresh area-uniform points, 48·k for the denser part. Weight and coverage both change. |
| `skew` | 240 cup and 240 handle points. The ratio is the cup's point density on its handle-side half (local y > 0) relative to the far half. Counts are equal between parts. This isolates within-part density from between-part count. |

Sampling seeds are 0–4. Ratio 1:1 at the same mode and seed is the balanced baseline.

## Objectives

1. `kabsch_local`: the existing whole-object step, `kabsch(vstack(cup, handle), vstack(T_CP·cup, T_HP·handle))`, using the same `kabsch` function as Experiments 1–3. It is closed-form and deterministic. Runs all 5 seeds.
2. `psw_chamfer`: the upstream final alignment from `examples/identify_relevant_parts.py:test_heuristic`, executed from the unmodified upstream source. The relevant parts are `[(handle, branch), (cup, branch)]`. The constraint is each sampled part moved by its oracle relationship transform. The observation is the same sampled parts in the mug frame, at identity pose. Labels are `utils.get_part_labels` on the sampled pair, with canonical labels equal to observed labels because the clouds are shared. Optimizer settings are upstream: Adam, lr 0.01, 100 steps, 180 random initial rotations, lowest-cost result, per-axis scale trained, scale discarded. The optimizer seed is fixed (1234) for every run, so initial rotations are identical across conditions. The device is CUDA, as upstream.

Because of runtime (a 20:1 run takes 46 s on the GPU), `psw_chamfer` runs seeds 0–2 only. This was decided from timing, before any `psw_chamfer` result was inspected.

3. `psw_chamfer_fixed_scale` is a diagnostic. It is identical to `psw_chamfer` except that `train_scales=False`, and it runs only the conflicting conditions, in duplicate mode, with seed 0. It was added after a smoke-test run on the balanced handle-raised conflict ended with a per-axis scale of (0.99, 1.04, 1.10). That suggested the trained scale can absorb part of the conflict.

### Limitation

`psw_chamfer` is the upstream final-alignment objective and optimizer. It is not the full PSW pipeline. The repository ships no pretrained warp models or demonstrations (`example_data/` is absent), so these upstream steps are replaced by oracle quantities:

- learned part reconstruction
- `infer_relpose` from warped interaction points
- relational labels computed on canonical shapes

## Measurements

The alignment table records:

- point counts, total and unique
- predicted pose
- change from the balanced baseline
- distance to each target
- HP and CP residuals
- the objective value
- the fraction toward CP

The HP residual is the mean of \(\lVert T x - T_\text{HP} x\rVert\) over the fixed handle evaluation points. The CP residual is the same over the fixed cup evaluation points.

The fraction toward CP is defined over all fixed evaluation points \(x\):

\[
\lambda = \frac{\sum_x (T x - T_\text{HP} x)\cdot(T_\text{CP} x - T_\text{HP} x)}{\sum_x \lVert T_\text{CP} x - T_\text{HP} x\rVert^2}.
\]

It is 0 at the HP target and 1 at the CP target, and undefined for compatible conditions.

The physical table records, for each predicted pose:

- initial penetration
- whether the pose is within the 4 mm tolerance
- hanging and settling
- admissible success (within tolerance and hanging)
- eventual hanging
- contact fractions

Identical poses share one simulation.

## Detector safeguards

The detector is unchanged. Each trial is flagged when:

- it fails only the 5 cm origin-height test, while peg contact exceeds 0.20 and floor contact is below 0.05 (the Experiment 3 limitation);
- it hangs but does not settle;
- it hangs only after starting deeper than 4 mm.

Flagged and representative trials are rendered for visual review.

## Commands

```bash
.venv/bin/python run_chamfer_density.py prepare
.venv-psw/bin/python psw_density_alignment.py --workers 2 --seeds 0,1,2
.venv-psw/bin/python psw_density_alignment.py --fixed-scale --workers 2 --seeds 0 --match conflict --match __duplicate__
.venv/bin/python run_chamfer_density.py evaluate
.venv-psw/bin/python plot_chamfer_density.py
.venv/bin/python run_chamfer_density.py videos
.venv/bin/python -m unittest tests.test_chamfer_density
.venv-psw/bin/python -m unittest tests.test_psw_objective
```

`.venv-psw` is a separate environment with PyTorch 2.11 (CUDA 12.8), scipy, scikit-learn, trimesh, plotly, cycpd, and matplotlib. It exists only to import the upstream code. The simulator environment `.venv` is unchanged.
