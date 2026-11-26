# Stage 4 and 5 protocol

## Objectives

`kabsch_equal_points` is the existing objective. `kabsch_part_normalized` gives each semantic part total weight 1. `kabsch_unique` gives each distinct coordinate weight 1. Formulas and tests are in `mugrack/alignment_objectives.py` and `tests/test_alignment_objectives.py`.

Part normalization is the method suggested by Stage 3: the squared objective averages, so equal part weights remove the between-part count bias without changing the distance. Unique-point weights are the duplicate-only control. They are not combined with the unsquared Chamfer cost. That change would be a second factor.

## Screen

Fixed before physical comparison. On duplicate samples of the three conflicting conditions, ratios 1:20, 1:2, 1:1, 2:1, and 20:1, seeds 0–2, a method passes if the standard deviation of its HP-to-CP fraction is under half the equal-points value. Held-out hanging is not an input.

```bash
.venv/bin/python run_density_v2.py
.venv/bin/python -m unittest tests.test_alignment_objectives
```
