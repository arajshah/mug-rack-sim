# Implementation audit: Chamfer and Kabsch objectives

Upstream: https://github.com/rthomp17/shape_warping, commit `a3c67e124a5fd1d21fb377e7d133fdada08a0f73` (2025-12-10), cloned read-only to `.upstream/shape_warping`. This is the same commit audited in Experiment 1. Line numbers refer to that commit. Paper: https://arxiv.org/html/2604.15455v1.

Notation: \(O\) is an observed point cloud, \(M(\theta)\) is a model or constraint cloud under pose/shape parameters \(\theta\), and \(d(o, M) = \min_{m \in M} \lVert o - m \rVert_2\).

## 1. Every Chamfer-type objective upstream

| Function | File:lines | Formula | Sided | Squared | Reduction |
| --- | --- | --- | --- | --- | --- |
| `cost_batch_pt` | `src/shape_warping/shape_reconstruction.py:17-26` | \(C(S,T) = \frac{1}{\lvert S\rvert}\sum_{s\in S} \min_{t\in T}\lVert s-t\rVert_2\), per batch element | one-sided, \(S \to T\) | no (sqrt of summed squares) | mean over \(S\) |
| `mask_and_cost_batch_pt` | `shape_reconstruction.py:30-54` | \(\sum_{\text{label arrays } a}\ \sum_{l \in \text{unique}(a)[:2]} w_l\, C(S_{a=l}, T_{a=l})\), \(w=[1,1]\) | one-sided; `switch_sides` swaps \(S,T\) | no | mean inside each label, sum across labels |
| `cost_pt` | `shape_reconstruction.py:977-981` | same as `cost_batch_pt`, unbatched | one-sided | no | mean | 
| `sst_cost_batch` | `src/shape_warping/utils.py:476-480` | \(\frac{1}{\lvert S\rvert}\sum_s \lVert s - t_{\arg\min_t \lVert s-t\rVert_1}\rVert_2\) | one-sided | no | mean |
| `sst_cost_batch_pt` | `utils.py:483-498` | as `cost_batch_pt`; nearest neighbour found on detached tensors | one-sided | no | mean |

No symmetric Chamfer distance and no squared Chamfer distance is used anywhere in the package or the examples. `cost_pt` has no caller. `sst_cost_*` is used only by `warp_gen` / `sst_pick_canonical` (`utils.py:507-565`), i.e. for learning the canonical shape and PCA warp model. It is not part of pose inference.

## 2. Where each objective is used, by stage

### 2a. Shape reconstruction (per part)

`reconstruct_part_shape` (`shape_reconstruction.py:1030-1110`) warps one part model to one segmented part cloud with `ObjectWarpingSE3Batch`, `lr=1e-2`, `n_steps=100`, `object_size_reg=0.2`, `n_angles=5`, `n_batches=12`. Its cost is `mask_and_cost_batch_pt(test_object, target_labels, source, canon_part_labels)`. Through the call at `shape_reconstruction.py:308-315` this evaluates

\[
L_\text{recon}(\theta) = \sum_a \sum_{l} \frac{1}{\lvert O_{a=l}\rvert} \sum_{o \in O_{a=l}} d\big(o,\ M(\theta)_{a=l}\big) + 0.2 \max_{m} \lVert m \rVert .
\]

The observation is a single part, so there is no cross-part weighting here. Inside a part, each relational-label region is averaged separately, so a region's point count does not change its weight against the other region. Within a region, denser sub-areas carry more weight. The labels come from `get_relational_labels` (`src/shape_warping/skill_transfer.py:56-105`, `include_z=True` for demo reconstruction at `skill_transfer.py:400-405`).

Our oracle pipeline does not run this stage.

### 2b. Per-relationship transform

`infer_relpose` (`skill_transfer.py:613-640`) computes one rigid transform per (parent part, child part) relationship with `utils.best_fit_transform` (`utils.py:286-327`, Kabsch, equal weight per correspondence). Its inputs are at most 100 interaction points from `get_interaction_points` (`skill_transfer.py:332-388`: 0.055 m threshold, farthest-point cap of 100). Each relationship is solved alone, so the point count of another part cannot affect it.

### 2c. Relationship selection

`examples/identify_relevant_parts.py:111-173` (`test_heuristic`) scores a candidate set by `utils.pose_distance(final_transform, demo.child_transform)` (`utils.py:590-608`, translation in m plus rotation in rad). There are no points in this score. Point density can affect selection only through the final transform it scores.

### 2d. Whole-object pose from several relationships

`construct_heuristic` (`examples/identify_relevant_parts.py:26-108`):

1. For each selected pair \(r = (\text{child part}, \text{parent part})\), the child part reconstruction is moved by its `infer_relpose` transform \(T_r\) (`:43-61`).
2. `ConstraintShape.from_part_reconstructions` (`utils.py:176-200`) concatenates the moved parts into one constraint cloud and centers it on the mean of the unique points after truncation to a 1 cm grid.
3. Labels are the concatenated per-part **relational** labels `child_relational_labels[part][0]` (`:80-100`). They are not semantic part ids.

`test_heuristic` then aligns the concatenated observed part clouds `alignment_obs` (`:125-127`) to that constraint with `ObjectSE3Batch` (`shape_reconstruction.py:627-744`; `lr=1e-2`, `n_steps=100`, Adam), from 180 random initial rotations (`warp_to_pcd_se3`, `n_angles=15`, `n_batches=12`, `shape_reconstruction.py:870-890`), keeping the lowest final cost. The cost is `mask_and_cost_batch_pt(source, canon_part_labels, target, [source_labels], switch_sides=True)` (`:104-106`). Tracing the argument order through `shape_reconstruction.py:289-301`:

\[
L_\text{final}(R,t,s) = \sum_{l \in \{0,1\}} \frac{1}{\lvert O_l\rvert} \sum_{o \in O_l} d\big(o,\ \{R\,\mathrm{diag}(s)\,c + t : c \in C_l\}\big),
\qquad O_l = O^\text{cup}_l \cup O^\text{handle}_l ,
\]

where \(C_l\) is the constraint points with label \(l\). It is one-sided (observation to constraint), unsquared, and averaged inside each label pool. The two pools are summed with weight 1.

Relational label (`utils.get_part_labels`, `utils.py:699-743`): a point of part \(p\) gets label 0 if its distance to the other part, minus the minimum such distance, is below 0.6 × the mean of that quantity over part \(p\); otherwise label 1. Labels from different parts share the values 0 and 1, so the cup's handle-side region and the handle's roots fall into one pool, and the far cup and the outer handle loop fall into the other.

Consequences for point counts:

- The objective is **not** normalized per semantic part. Within each label pool, the cup's share of the weight is \(\lvert O^\text{cup}_l\rvert / \lvert O_l\rvert\). Unequal cup/handle point counts change relative weights.
- The two label pools are normalized against each other. Adding points to one pool does not increase that pool's total weight.
- The nearest neighbour is part-agnostic inside a pool. An observed handle point may be matched to a constraint cup point with the same label.
- Exact duplicates in the observation count again in the mean. They do not move the observation's centering (`shape_reconstruction.py:144` uses `np.unique` on truncated points), and they do not change the constraint centering.

Other details that matter for this experiment:

- `ALIGNMENT_ONLY_INFERENCE_KWARGS` (`skill_transfer.py:16-19`) does not set `train_scales`. Its default is `True` (`shape_reconstruction.py:220`), so the final alignment also optimizes a per-axis scale. `final_transform` (`identify_relevant_parts.py:147-149`) discards that scale.
- `object_size_reg` is `None` in the final alignment, so the size penalty at `shape_reconstruction.py:326-332` is off.
- `cost.sum().backward()` (`:333`) sums over independent initializations. It does not couple them.
- `DemoScene` and `TestScene` farthest-point sample each segmented part to at most 2000 points (`skill_transfer.py:22-43`, `255-282`). Each part is capped separately, so the cup/handle count ratio survives unless both parts exceed 2000 points. Farthest-point sampling also evens out spatial density inside a part.
- `construct_part_alignment_objective` (`skill_transfer.py:510-531`) references undefined names and returns nothing. It cannot run and is not used by the example.

## 3. Our local implementation

| Step | File:lines | Objective |
| --- | --- | --- |
| Interaction points | `mugrack/part_relevance.py:315-341` `extract_interactions` | 0.055 m threshold, farthest-point cap of 100, per relation |
| Per-relationship fit | `part_relevance.py:368-388` in `align_subset`; `mugrack/mug_geom.py:312-333` in `align_mug` | `kabsch` on that relation's pairs |
| Whole-object fit | `part_relevance.py:389-392`; `mug_geom.py:331-335` | `kabsch(vstack(full part clouds), vstack(each cloud moved by its T_r))` |
| Kabsch | `part_relevance.py:66-87` `kabsch` | \(\min_{R,t} \sum_i \lVert R x_i + t - y_i\rVert^2\), equal weight per point, same SVD fix as `best_fit_transform` |

The whole-object step concatenates the complete sampled part clouds and weights every point equally:

\[
L_\text{kabsch}(R,t) = \sum_{x \in P_\text{cup}} \lVert Rx + t - T_\text{CP}x\rVert^2 + \sum_{x \in P_\text{handle}} \lVert Rx + t - T_\text{HP}x\rVert^2 .
\]

This is a squared, summed, globally pooled least-squares objective with known correspondences. It is not a Chamfer distance. The current sampler (`part_relevance.py:218-232`, `mug_geom.py:233-252`) uses 288 cup points (24 × 12) and 192 handle points (4 capsules × 6 × 8), a fixed 1.5:1 ratio. Using a cup:handle count ratio \(\rho\), translation-only conflicts have the first-order solution

\[
t \approx \frac{\rho\, t_\text{CP} + t_\text{HP}}{\rho + 1},
\]

so the predicted pose sits at roughly \(\rho/(\rho+1)\) of the way from the HP target to the CP target, with a rotation added when the part centroids are offset across the conflict direction.

Experiments 1–3 never exposed this weighting. In Experiments 1 and 2, the cup and handle targets were the same transform. In Experiment 3, the two targets differ, but the 288:192 ratio was never varied.

## 4. Can unequal point counts change relative part weights?

| Objective | Between-part counts change weights? | Within-part density changes weights? |
| --- | --- | --- |
| Per-part shape reconstruction (`reconstruct_part_shape`) | not applicable (one part) | yes, within each relational-label region |
| Per-relationship transform (`infer_relpose`, local per-relation Kabsch) | no | yes, through the interaction points (capped at 100) |
| Relationship selection score (`pose_distance`) | not directly | not directly |
| Upstream whole-object alignment (`test_heuristic`) | yes, inside each relational-label pool; pools are normalized | yes |
| Local whole-object Kabsch | yes, linearly, with global pooling | yes, through the weighted centroid and covariance |

Both objectives are susceptible by construction. The experiment measures how large the effect is, and whether it matters physically.
