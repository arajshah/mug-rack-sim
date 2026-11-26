# Experiment 3 protocol

Written before the transfer sweep. Detector thresholds are the frozen values in `mugrack/detector.py`. Experiment 1 and Experiment 2 outputs are not inputs to any choice below.

## Question

Can independent changes to the cup and the handle make handle–peg and cup–peg predict different mug poses, and different hanging outcomes, after rack-only changes left them tied?

This is a hypothesis. A higher success rate is not treated as proof that a relationship is the unique cause of hanging.

## What is reused

- Demonstration D0 pose: position `[0.115, -0.102, 0.128]`, identity orientation.
- Interaction distance 0.055 m, cap 100 pairs, Kabsch with the same SVD fix, minimum 3 pairs.
- Tie tolerances: 5 mm and 5 degrees.
- Initial penetration tolerance: −4 mm.
- Hanging and settling thresholds, and the 15 s rollout.
- The seven subsets that have interaction points on D0. Subsets that include handle–trunk have none and stay ineligible.

## What changes

The mug collision geometry can change. Correspondences extracted on a source mug are retargeted into the target mug frame:

- Cup anchors are stored as cylindrical coordinates about the source cup and replayed with the target radius, height, and center. On the original mug this map is the identity.
- Handle anchors are stored in the frame of the nearest source handle capsule and replayed on the matching target capsule. A radius change scales only the radial offset.

The parent side is still the stored peg or trunk parameter, realized on the target rack. The rigid pose is the same two-step Kabsch as Experiment 1: one fit per relation, then a fit on the transformed part clouds.

Modified mugs are drawn with the same primitives that collide. The nominal mug keeps the original visual mesh and the original inertia constants. A `fixed` inertia mode repeats the nominal mass, center of mass, and diagonal inertia so a geometry change can be compared with and without the inertia update. The inertia of a scaled mug is a cylinder plus capsule approximation; off-diagonal products are recorded and not applied, because the body inertia is diagonal in the body frame.

## Interventions

The catalog is `geometry_catalog()` in `mugrack/mug_geom.py`. It was fixed before any rollout. A geometry is admissible only if:

1. Both handle roots intersect the cup.
2. The nominal opening center, moved with the handle centerlines, clears the cup and the handle by more than 4 mm for a peg centerline.
3. An independent reference placement hangs for 15 s with initial penetration no worse than −4 mm. The reference puts that opening center on the +X peg. It is not a predicted relationship pose.

Infeasible geometries are stored and are not used as demonstrations or tests.

## Stages

Stage 1. From D0 only, predict every eligible subset and the unadapted D0 pose on every admissible mug. Then simulate those poses.

Stage 2 selection uses only demonstration poses, and it is written before held-out success is scored:

- `single_nominal`: reconstruct D0.
- `rack_only`: D0 and the same mug on a peg raised by 25 mm.
- `mug_only`: D0, `handle_dz_+0.025`, and `cup_radius_0.082`.
- `mug_and_rack`: those three mugs plus the raised peg.

Held-out mugs are disjoint from the demonstrations. The list fixed with the catalog was `cup_radius_0.070`, `cup_half_0.125`, `cup_dy_-0.006`, `handle_dz_-0.025`, `handle_extend_+0.025`, `opening_1.20`, `handle_radius_0.012`, `cup_short_handle_out`, `cup_shift_thick`, `low_handle_high_cup`. The opening check, run before any relationship was scored, rejected `handle_radius_0.012` and `cup_shift_thick`. They stay in the infeasible table. Their replacements, taken from the same pre-fixed catalog, are `handle_radius_0.008` and `raised_handle_extended`.

Held-out transfer uses the D0 interaction points and the subset that the strategy selected. Stage 1 already rolls those poses out; the held-out table does not choose a new subset after seeing them.

## Scores

Admissible transfer success: initial distance ≥ −4 mm, finite state, and hanging at 15 s.

Eventual hanging success: hanging at 15 s, including placements that start interpenetrating. This is diagnostic only.

## Commands

```bash
.venv/bin/python run_part_relevance_v3.py
.venv/bin/python -m unittest tests.test_part_relevance_v3
```
