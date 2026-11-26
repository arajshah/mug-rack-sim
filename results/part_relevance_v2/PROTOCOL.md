# Protocol: cross-demonstration part-relationship scores

Written before any held-out rack is simulated. Experiment 1 is unchanged.

## Question

Can more than one successful demonstration separate part relationships that merely reconstruct a single placement from relationships that still predict other successful placements?

This is a hypothesis. Identical hanging rates, or a remaining tie between handle–peg and cup–peg, are both acceptable outcomes.

## What is new, and what is not

PSW, in Section III-D and `examples/identify_relevant_parts.py` at commit `a3c67e124a5f`, scores a subset by how well it reconstructs the same demonstration it was extracted from. This experiment does not change that score. It adds a second score the paper does not define:

- Take the interaction parameters extracted from demonstration A.
- Realize those parent parameters on demonstration B's rack.
- Predict one mug pose with the same Kabsch objective as Experiment 1.
- Compare that pose with B's recorded placement.

The reverse pair is scored the same way. Physical hanging on B is stored and is not part of the selection score.

## Demonstrations

Placements are built with the existing handle-opening constructor `pose_through_local_point`, or with the recorded baseline pose. They are not the output of any relationship subset.

A demonstration is kept only if a 15 s release hangs and the initial penetration is no deeper than 4 mm.

| id | rack | placement search, in this order |
| --- | --- | --- |
| D0 | nominal peg and trunk | the baseline pose `(0.115, -0.102, 0.128)`, identity quaternion |
| Dsame | same rack as D0 | handle opening at peg fraction 0.58, then 0.70, then 0.50 |
| D1 | peg raised 0.025 m, trunk unchanged | peg fraction 0.55, then 0.70, then 0.45 |
| D2 | peg lowered 0.018 m, trunk unchanged | the same fractions as D1 |
| D3 | trunk radius 0.048 m, peg unchanged | the baseline pose, then peg fraction 0.55, then 0.70 |

Dsame is the identical-geometry control. D1 and D2 change the peg. D3 changes the trunk.

## Selection score

For a set of demonstrations, the score of a subset is the mean, over ordered pairs A ≠ B, of `pose_distance` from Experiment 1: translation in meters plus rotation in radians. Mean translation and mean rotation are stored beside it.

A pair that cannot be aligned because a relation has no interaction points, or fewer than 3 points after lost correspondences, makes the subset ineligible for that demonstration set. Ineligible subsets are not selected.

Ranking uses the mean official distance. Distances below 1e-8 are the same number. A subset is tied with the best eligible subset when its mean translation is within 0.005 m and its mean rotation is within 5 degrees of the best. Those are the Experiment 1 tolerances. The deployed subset is the tied subset with the lexicographically smallest name. The tie set is reported.

The single-demonstration strategy does not use cross-transfer. It is the Experiment 1 reconstruction ranking on D0.

Strategies, all scored before any held-out release:

1. `single_D0`
2. `two_identical`: D0 and Dsame
3. `two_peg`: D0 and D1
4. `three_diverse`: D0, D1, D2
5. `four_diverse`: D0, D1, D2, D3

Additional pairs and triples are stored as sensitivity checks. They do not change the five strategies above.

## Held-out transfer

Every strategy places the mug by applying its deployed subset to D0's interaction points and the held-out rack. The source demonstration does not change across strategies, so only the chosen subset changes.

The held-out racks are the list `heldout_catalog()` in `mugrack/part_relevance_multi.py`. None of them is D0, Dsame, D1, D2, or D3. The same list is used for every strategy.

Transfer success requires hanging under the unchanged detector and penetration no deeper than 4 mm. Settling is recorded and not required. A rack is infeasible, and leaves the success rate, only when the same independent placement search used for demonstrations finds no admissible hang. Infeasible racks stay in the CSV.

No held-out hanging label is an input to selection.

## Nearest-neighbor alignment

Kabsch remains the pose used everywhere above. The 15-iteration nearest-neighbor search from Experiment 1 is audited separately. It is not swapped in if the audit finds a bug, and it is not used to pick subsets.
