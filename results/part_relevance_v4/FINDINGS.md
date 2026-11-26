# Stage 6 findings: relationship selection after the detector correction

The selection audit and the corrected rerun are in `results/support_reassessment_v1/`. This note adds the tie-aware and cross-geometry reading. No new rollouts were required: a held-out pose depends on D0 and the test geometry, not on which demonstration set selected the subset.

## What the score actually does

Experiment 2 and Experiment 3 rank subsets by mean pose error, translation in metres plus rotation in radians, with a tie when both translation and rotation are within 5 mm and 5°. The deployed subset is the lowest score, then the subset name. Tied subsets are not all deployed. Reconstruction of one demonstration scores all seven subsets at numerical zero, so the name `cup-peg` wins. That tie is numerical identity, not a 5 mm coincidence.

## Tie-aware held-out results

Revised admissible success, original feasible pool, same predicted poses.

Experiment 3, ten held-out mugs:

| Subset | Revised admissible |
| --- | --- |
| handle–peg+cup–peg | 9/10 |
| handle–peg+cup–trunk | 9/10 |
| handle–peg | 8/10 |
| cup–peg, cup–trunk, cup–peg+cup–trunk, no adaptation | 7/10 |

The corrected mug-only and combined strategies tie handle–peg, cup–peg, and handle–peg+cup–peg. The tie's revised success is 7/10 to 9/10. A uniform draw among the three has expected success (7+8+9)/30 = 0.80. The name tie-break deploys handle–peg at 8/10. The best member, 9/10, is a retrospective upper bound, not a selection result.

Experiment 2, 26 originally feasible racks: handle–peg, cup–peg, and handle–peg+cup–peg are each 18/26 revised admissible. cup–peg+cup–trunk, which the corrected diverse strategies deploy, is 17/26. Diversity did not improve the worst or the expected member of the tie. It changed which name the tie-break prints.

## Mug-diverse selection, evaluated on unseen racks

The corrected mug-only strategy deploys handle–peg and is tied with cup–peg and handle–peg+cup–peg. Transfer from D0 onto the Experiment 2 racks gives 18/26 revised admissible for each of the three. Selecting with mug variation and testing on new racks does not separate them, and does not beat the rack-only tie.

## What is not supported

Mug variation uniquely identifying handle–peg was an artifact of a base-supported demonstration (Stage 2). Density normalization (Stage 5) keeps the combined objective near the balanced pose. It does not make handle–peg the selected relationship, and it was not rerun inside the cross-demonstration scorer. Whether a part-normalized score would change the ranking is untested.

Geometric diversity reduces an apparent tie only when the demonstrations are valid peg hangs. After that correction, the peg-involving subsets tie again. A lower reconstruction error is not evidence that a relationship is necessary for hanging.
