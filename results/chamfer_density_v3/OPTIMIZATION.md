# Chamfer cost optimization

The development sweep was stopped between runs. 221 completed JSON files were left in place. 499 were pending. No completed file was deleted. The manifest is `manifest.json`.

## Bottleneck

Each run still uses 180 initial poses and 100 Adam steps. The original upstream cost is one batched GPU reduction. The new costs looped over the 15 poses in a batch in Python and, for density weights, rebuilt a nearest-neighbour matrix on the CPU at every step. The Titans sat at about 1–4% utilization.

## Change

`mugrack/chamfer_costs.py` now computes nearest-neighbour distances for the whole batch in one GPU kernel. Density weights are computed once from the fixed observation cloud and reused. They do not depend on the rigid pose. Anisotropic scaling changes distances inside the warped constraint, so those neighbours are still recomputed every step, on the GPU.

The averaged quantity is unchanged: equal weight per relational label inside a part, then equal weight per part. The squared pooled mode still sums the per-label means, matching the previous code and the upstream label sum.

## Equivalence

On one completed configuration of each objective, a fresh optimization with the vectorized cost reproduced the saved pose to the printed precision, under 0.01 mm and under 0.001 degree:

| Objective | Old runtime | New runtime | Pose difference |
| --- | --- | --- | --- |
| part | 123 s | 28 s | < 0.01 mm |
| density | 744 s | 19 s | < 0.01 mm |
| combined | 724 s | 18 s | < 0.01 mm |
| squared | 78 s | 13 s | < 0.01 mm |
| squared_part | 104 s | 17 s | < 0.01 mm |
| original (unchanged code path) | 27 s | 24 s | < 0.01 mm |

A separate check compared the vectorized cost with the old Python loop on a random batch. Values differed by at most \(6\times10^{-8}\). Gradients matched exactly. Because the poses match, penetration and the physical outcome of those saved runs do not change, and the 221 completed runs were not repeated.

Peak GPU memory during a full optimization was about 230–270 MB.

## The 720 configurations

6 objectives × 4 conditions × 3 sampling modes × 5 ratios × 2 seeds.

| Factor | Levels | Question |
| --- | --- | --- |
| Objective | original, part, density, combined, squared, squared_part | Which change removes the count bias, and whether squaring removes the endpoint snap |
| Condition | nominal; handle +25 mm; cup radius 82 mm; low handle / high cup | Compatible targets versus three conflicting ones |
| Sampling mode | duplicate, resample, skew | Copies versus fresh points versus density inside the cup |
| Ratio | 1:20, 1:2, 1:1, 2:1, 20:1 | Between-part count, including the reverse |
| Seed | 0, 1 | Whether the endpoint choice is stable |

None of these is a duplicate of another. The full 720 are unchanged.

At about 20 seconds per optimized run, the remaining 499 runs are about 1 hour on three GPUs. The slow density runs were about 12 minutes and are now about 20 seconds.
