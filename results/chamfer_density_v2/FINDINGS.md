# Stage 5 findings: part-normalized alignment

Stage 4 defines two alternatives in `mugrack/alignment_objectives.py`. Both keep Kabsch's known correspondences and squared residuals. They change only the point weights.

- **Equal points** is the existing objective. Duplicating the cup moves the pose toward the cup target. Tests confirm a shift above 5 mm at a 20:1 duplication.
- **Part-normalized** gives the cup total weight 1 and the handle total weight 1, split evenly inside the part. Duplicating every point of one part does not move the pose (below \(10^{-9}\) m in the test).
- **Unique points** gives each distinct coordinate weight 1. It removes exact copies. Freshly sampled points are already unique, so this is the equal-points objective on a resampled cloud.

The screen was fixed before looking at physical success: on the three conflicting conditions, duplicate mode, the standard deviation of the HP-to-CP fraction across ratios 1:20, 1:2, 1:1, 2:1, and 20:1 must be under half the equal-points value. Equal points has standard deviation 0.262. Part-normalized has 0.006 and passes. Unique points also has 0.006 on duplicates, because those ratios are copies of one cloud.

On freshly resampled points the two alternatives separate. For the handle-raised conflict, part-normalized stays between 0.52 and 0.55 (mean 0.535, standard deviation 0.009). Unique points ranges from 0.16 to 0.93 (standard deviation 0.248). Unique-point weighting does not correct a real change in coverage. Part normalization does, for between-part counts. It does not correct density variation inside a part; the skew-mode fraction on the cup-radius conflict stays near 0.52 only because that conflict has little lever arm for a within-cup shift (Stage 3's equal-count Kabsch result).

The part-normalized pose is the balanced equal-points pose. Its physical outcomes are the 1:1 rows of `results/chamfer_density_v1/`, not a new and better pose. On conflicting mugs that balanced pose is an admissible hang in the duplicate sweep and a penetrating, eventually-hanging pose once the upstream unsquared cost snaps to the cup target. Part normalization does not choose the handle. It refuses to let the point count choose.

No held-out physical sweep was run for these objectives beyond that identification. The screen did not use held-out success.

```bash
.venv/bin/python run_density_v2.py
.venv/bin/python -m unittest tests.test_alignment_objectives
```
