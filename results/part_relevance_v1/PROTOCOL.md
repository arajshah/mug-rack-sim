# Protocol: part-relationship selection under oracle geometry

This file states the hypothesis, the approximations, and the decision rules. It was written before the transfer sweep. The numbers below are not fit to transfer outcomes.

## Hypothesis

Multiple nonempty subsets of part relationships may reconstruct one successful mug-on-rack demonstration with nearly the same accuracy and still produce different hanging rates when the rack geometry changes.

This is a hypothesis. A negative result is a result.

## What this experiment is

An oracle-geometry diagnostic on the existing MuJoCo mug and rack. Point clouds are sampled from the collision primitives, and the same surface parameters are reused when a primitive changes. There is no learned shape model, no segmentation model, and no new relationship-selection algorithm.

The simulator releases the mug from the predicted pose and scores hanging and settling with the existing detector. It does not plan or execute a robot trajectory.

Hanging is support by the handle on a peg. It is not a claim that every task goal in the paper has been fulfilled, and a result on this rack does not establish the same behavior for arbitrary skills.

## Demonstration

Rack frame is the world frame, z up. Mug body frame has its origin at the visual base, handle toward local +y.

The demonstration transform is the existing baseline placement, which is released under gravity for 15 s before any subset is ranked:

- position `(0.115, -0.102, 0.128)` m
- quaternion `(1, 0, 0, 0)` (wxyz)
- source scene `mug_on_rack.xml`

The placement is admissible only if the initial contact distance is at least −4 mm and the hanging check passes. If that check fails, the sweep stops.

## Parts

Paper categories for this skill are mug cup, mug handle, rack trunk, and rack branch. Here:

- cup and handle are the existing collision cylinder and four handle capsules
- trunk is the existing pole cylinder
- branch is only the +X peg capsule

The other three pegs are not given interaction points. The paper's branch is a single rack branch; using only the demonstrated peg is the corresponding choice on this rack. The visual mesh is not the collider.

## Interaction points

Copied from `shape_warping.skill_transfer.get_interaction_points` at commit `a3c67e124a5f`:

- a pair of surface points is an interaction pair when the Euclidean distance in the demonstrated placement is at most 0.055 m
- if a relation has more than 100 pairs, keep 100 by farthest-point sampling
- if a relation has zero pairs, subsets that include it are not given invented points

Deviation: farthest-point sampling starts at index 0 instead of an unseeded random index, so the subset is reproducible. The later k-nearest-neighbor delta anchoring in that function is for nonrigid warping. It is not used, because this experiment does not warp.

## Reconstruction and selection

For each relation, the pairwise rigid map is the Kabsch transform implemented as in `shape_warping.utils.best_fit_transform` at the same commit. The whole-mug transform minimizes the sum of squared distances between each selected child part cloud and that cloud moved by its pairwise map. With known correspondences this minimum is the same Kabsch problem on the stacked clouds.

The selection score is `shape_warping.utils.pose_distance`: translation error in meters plus rotation error in radians. Lower is better. Translation and rotation are also stored separately. Rotation error is the SO(3) angle, reported in degrees in the tables.

Rules fixed before transfer:

- A subset accurately reconstructs the demonstration when translation error is at most 0.005 m and rotation error is at most 5 degrees.
- A subset is approximately tied with the best subset when its translation error exceeds the best by at most 0.005 m and its rotation error exceeds the best by at most 5 degrees.
- The reported reconstruction-selected subset is the lowest pose-distance subset. Differences below 1e-8 in the official score are the same pose, and those ties break by the sorted relation-name string. The tie set is reported separately. The tie break is not a claim that the chosen subset is uniquely identified.
- Subsets with fewer than 3 interaction points, or with a smallest singular value below 1e-4 m on the centered interaction points, are marked degenerate and are not eligible for selection. They are still transferred and counted as their own baseline rows.
- The same closed-form objective is used for every subset. On the demonstration only, four extra nearest-neighbor alignments (initial yaw 0, 90, 180, and 270 degrees, 15 iterations) record how far a correspondence-free alignment moves. That spread is diagnostic. It does not change the selected transform.

## Transfer

The selected subsets stay frozen. Test outcomes are not used to choose them.

For every subset and every geometry below, parent points move with their recorded surface parameters. A parameter that leaves a shortened peg is a lost correspondence, not a new point. The mug is placed at the predicted pose and released for 15 s.

Transfer success requires both:

- initial penetration no deeper than 4 mm
- the existing hanging check (`classify_hanging`)

A deeper penetration is a failed transfer and stays in the denominator. Settling is recorded and is not required. A geometry is infeasible, and is left out of the success rates, only when a separate reference search cannot find any hanging pose within the penetration limit. The reference search places the handle opening on the peg with `pose_through_local_point`. Those poses are not optimization targets.

## Geometries

Nominal control, then peg-only, trunk-only, and combined edits. Mug collision geometry stays at the demonstration scale. Exact values are written to `geometry_configs.json` by the runner from the constants in `mugrack/part_relevance.py`.

## Baselines

1. Reconstruction-selected subset, using only the demonstration score.
2. Handle–peg alone.
3. Every relation that has interaction points.
4. Each other nonempty subset.
5. No adaptation: the demonstration mug pose on every rack.
6. After the sweep, the subset with the highest hanging rate on feasible geometries. This is an oracle upper bound, not a method.

## Statistics

The correlation of interest is across subsets: reconstruction error against that subset's hanging rate. Repeated geometries are not treated as independent samples for a significance test.
