# Findings

Oracle geometry, known correspondences, and Kabsch. No shape model was trained. Detector thresholds are unchanged.

Admissible mugs: 32 of 38. Rejected before scoring because the handle opening clearance fell to 4 mm or below: cup_radius_0.092, cup_dy_+0.010, handle_radius_0.012, handle_radius_0.012_fixed_inertia, cup092_handle_up, cup_shift_thick.

## Do mug changes separate handle-peg from cup-peg?

On 29 of 32 admissible mugs the two predicted translations differ by more than 5 mm. They stay inside the 5 mm / 5 degree tie on: nominal, nominal_fixed_inertia, cup_dy_+0.004.
The nominal controls stay numerically identical, as they should. A 4 mm cup shift (`cup_dy_+0.004`) stays inside the tie tolerance. Larger cup shifts, cup radius, cup height, handle height, handle extension, opening scale, and handle thickness move the predictions apart.
Handle-only changes leave the cup-peg prediction on the D0 pose and move the handle-peg prediction with the handle. Cup-only changes do the opposite. Combined changes move both, and the two poses still disagree.

## Transfer

Stage 1 admissible success: handle-peg 31/32, cup-peg 25/32, cup-trunk 27/32, handle-peg+cup-peg 31/32, all three 30/32, no adaptation 27/32.
Eventual hanging: handle-peg 31/32, cup-peg 32/32.
Cup-peg eventually hangs on every admissible mug. Its seven admissible failures are initial penetrations deeper than 4 mm, which the simulator then resolves. Those are not counted as admissible transfer.
Handle-peg is admissible on 31/32. The miss is `handle_dz_+0.040`: the mug settles with peg contact fraction 1 and mean body height 0.039 m, below the 0.05 m hanging threshold, and the initial penetration is within tolerance. Moving the handle 40 mm is enough to separate the prediction, and it is also enough for that prediction to miss the hanging test.

Cases where the two relationships do not share an outcome:

- `cup_radius_0.082`: handle-peg admissible True, eventual True, penetration none; cup-peg admissible False, eventual True, penetration -0.005645030303849588.
- `cup_radius_0.082_fixed_inertia`: handle-peg admissible True, eventual True, penetration none; cup-peg admissible False, eventual True, penetration -0.005645030303849588.
- `handle_dz_+0.025`: handle-peg admissible True, eventual True, penetration none; cup-peg admissible False, eventual True, penetration -0.0058522417429313165.
- `handle_dz_+0.025_fixed_inertia`: handle-peg admissible True, eventual True, penetration none; cup-peg admissible False, eventual True, penetration -0.0058522417429313165.
- `handle_dz_+0.040`: handle-peg admissible False, eventual False, penetration none; cup-peg admissible False, eventual True, penetration -0.016932373148336677.
- `handle_dz_-0.025`: handle-peg admissible True, eventual True, penetration none; cup-peg admissible False, eventual True, penetration -0.008238724588658845.
- `low_handle_high_cup`: handle-peg admissible True, eventual True, penetration none; cup-peg admissible False, eventual True, penetration -0.01255616981169823.

Adding cup-peg or cup-trunk to handle-peg does not raise admissible success above handle-peg alone. On this sweep the cup relations are not complementary to the handle relation. Used alone, they produce the penetrations above.

## Cross-demonstration selection

Single-demonstration reconstruction still ties all seven subsets at numerical zero. The reported selection `cup-peg` is the subset-name tie break, not a lower error.
Rack variation alone leaves three subsets tied: handle-peg, cup-peg, and handle-peg+cup-peg. The name tie break selects handle-peg+cup-peg. This repeats the Experiment 2 ambiguity.
Mug variation, alone or with the raised peg, leaves a single subset inside the tie tolerance: handle-peg. Its mean cross-demonstration score is about 2 mm and a fraction of a degree. Cup-peg is about 2 cm and 1 degree.

- `single_nominal` deploys `cup-peg` (7 subsets tied). Held-out admissible 8/10, eventual 10/10.
- `rack_only` deploys `handle-peg+cup-peg` (3 subsets tied). Held-out admissible 10/10, eventual 10/10.
- `mug_only` deploys `handle-peg` (1 subset tied). Held-out admissible 10/10, eventual 10/10.
- `mug_and_rack` deploys `handle-peg` (1 subset tied). Held-out admissible 10/10, eventual 10/10.

The held-out gain from 8/10 to 10/10 is the two cup-peg placements that hang only after penetrating (`handle_dz_-0.025` at −8.2 mm and `low_handle_high_cup` at −12.6 mm). Selecting handle-peg avoids those two. That is a better admissible rate. It is not evidence that the handle relation is the unique cause of hanging.

## Inertia

The fixed-inertia twins of the nominal mug, `cup_radius_0.082`, `cup_half_0.125`, and `handle_dz_+0.025` match the scaled-inertia twins on both relationships, for admissible success and eventual hanging. The handle-peg versus cup-peg gap on the radius and handle-height twins is still there when mass, center of mass, and diagonal inertia are held at the nominal values. The inertia update does not explain that gap.

## Assumptions and limits

Correspondences are retargeted by cylindrical coordinates on the cup and by the nearest handle capsule. That map is the identity on the original mug, which was checked against Experiment 1.
A larger cup (`cup_radius_0.092`) and a thicker handle (`handle_radius_0.012`) close the opening and were not scored. The reference placement is an independent hole-on-peg pose, not a relationship prediction.
Modified mugs are shown and collided as a cylinder and four capsules. The nominal visual mesh is hidden for those mugs because it would not match the new collision.
Scaled inertia uses a cylinder-plus-capsule approximation and drops products of inertia. The fixed-inertia condition is the control for that approximation.
One demonstration set and ten held-out mugs are too small to treat the 10/10 rate as a stable estimate.
Clips in `videos/` show `handle_dz_+0.025` and `low_handle_high_cup` for handle-peg and for cup-peg. The cup-peg clips are the ones that start interpenetrating and still finish hanging.

```bash
.venv/bin/python run_part_relevance_v3.py
.venv/bin/python -m unittest tests.test_part_relevance_v3
```

