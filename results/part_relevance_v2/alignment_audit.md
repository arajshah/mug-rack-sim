# Nearest-neighbor alignment audit

Experiment 1 reported that a 15-iteration nearest-neighbor alignment drifted by about 3.2 official pose-distance units from the Kabsch pose. This note checks that number. Kabsch stays the method used for every score in `part_relevance_v2`.

## What was compared

The Kabsch pose maps known pairs. On the demonstration those pairs are `inv(T) @ parent_point` and `parent_point`, so the fit is `T` up to numerical error.

The nearest-neighbor search ignores those pairs. Each iteration matches every moved child point to the closest target point and runs Kabsch again, for 15 iterations. Experiment 1 started it from yaw 0, 90, 180, and 270 degrees and reported the worst official pose distance to the Kabsch pose.

## What the reimplementation does

On the stacked cup and handle clouds, with the target equal to the demonstration pose applied to the same points:

| initialization | translation error | rotation error | official score |
| --- | --- | --- | --- |
| true pose | ~0 | 0 deg | ~0 |
| yaw 0 | 0.029 m | 2.2 deg | 0.066 |
| yaw 90 | 0.037 m | 98.5 deg | 1.76 |
| yaw 180 | 0.037 m | 146.0 deg | 2.59 |
| yaw 270 | 0.036 m | 55.1 deg | 1.00 |

The worst score is 2.59, in the same range as Experiment 1's 3.2. Almost all of it is yaw. Started on the true pose, the same 15 iterations stay there. Started at identity yaw, which is the demonstration's yaw, it finishes within a few centimeters.

## Interpretation

This is not a coordinate-frame bug in the Kabsch path. The cup is close to rotationally symmetric, so nearest neighbors of a large yaw error do not point back to the true yaw within 15 iterations.

The official `test_heuristic` is a different search: a CUDA chamfer objective with relational labels, 15 angle seeds and 12 batches. That search was not reimplemented. Its many seeds would include orientations near the truth, so the worst of our four yaws is not a claim that the authors' optimizer misses the demonstration pose.

Kabsch remains the pose in the cross-demonstration scores and the held-out placements.
