# Implementation audit

Upstream repository: https://github.com/rthomp17/shape_warping

Commit: `a3c67e124a5f` (`a3c67e124a5f` backwards compatibility with older numpy for pickle file), branch `main`, dated 2025-12-10.

The upstream tree was not modified. Nothing from it was installed into this project.

## What the repository actually contains

The README lists shape-model training, part reconstruction, interaction-point transfer, and skill transfer. It also says recreating the original simulation experiments is "Coming soon." There is no PyBullet mug-on-rack evaluation loop in the tree.

| paper step | upstream symbol | file |
| --- | --- | --- |
| Interaction points within 0.055 m, capped at 100 | `get_interaction_points` | `src/shape_warping/skill_transfer.py` |
| Anchor those points with k nearest neighbors and deltas | `get_knn_and_deltas` | same file |
| Pairwise rigid alignment | `utils.best_fit_transform`, `infer_relpose` | `src/shape_warping/utils.py`, `skill_transfer.py` |
| Whole-object pose from a sum of part objectives | `test_heuristic`, `warp_to_pcd_se3` | `examples/identify_relevant_parts.py` |
| Subset enumeration and reconstruction score | `test_heuristic` returns `utils.pose_distance` | `examples/identify_relevant_parts.py` |
| Part names for mug and rack | `cup`, `handle`, `trunk`, `branch` | `examples/identify_relevant_parts.py` |

`test_heuristic` needs pretrained `CanonShape` models, relational labels, and a CUDA chamfer search (`n_angles=15`, `n_batches=12`, `lr=1e-2`, `n_steps=100`). Those models are trained on ShapeNet-style mugs and synthetic racks, not on this project's collision primitives. Running that search would mix their shape prior into an experiment that is supposed to remove perception error.

## What this diagnostic does instead

`mugrack/part_relevance.py` is an oracle-geometry approximation, not a call into the authors' package.

- Surface points are sampled from this project's collision primitives. The +X peg is the branch. The other three pegs are unused.
- A pair is kept when the demonstrated placement puts the points within 0.055 m. Relations with zero pairs are left empty. Farthest-point sampling starts at the first point rather than at a random index.
- The k-nearest-neighbor delta is replaced by the equivalent stored point `inv(T_demo) @ parent_point`. `infer_relpose` fits that point to the parent point, which is the same Kabsch problem.
- The whole-mug transform is the Kabsch minimizer of the stacked part-alignment objective. Correspondences are known, so there is no chamfer local minimum in the reported transform.
- On the demonstration only, four nearest-neighbor alignments of 15 iterations record the spread of a correspondence-free search. That spread does not replace the Kabsch pose.
- The selection score is translation in meters plus rotation in radians, as in `utils.pose_distance`.

Known-parameter transfer replaces the PCA warp. A peg sample whose distance from the root exceeds the edited peg is dropped.

## Part correspondence

The paper's mug parts are cup and handle. The rack parts are trunk and branch. This experiment uses the cup cylinder, the four handle capsules, the pole, and the +X peg. The visual meshes do not collide and are not sampled.
