# Findings: part-relationship selection on one mug and rack

This is an oracle-geometry diagnostic, not a run of the authors' learned pipeline. Perception, segmentation, and shape-warping error were removed on purpose. Hanging means the existing detector's hanging check after a 15 s gravity release, and only when the predicted pose is not interpenetrating by more than 4 mm. It is not a robot plan, and it is not evidence about other skills.

The rules in `PROTOCOL.md` were fixed before this sweep. Reconstruction scores below 1e-8 were treated as the same pose, and the remaining tie was broken by subset name.

## What could be scored

`get_interaction_points` keeps surface pairs within 0.055 m. On the baseline placement that produced:

| relation | pairs |
| --- | --- |
| handle–peg | 51 |
| cup–peg | 59 |
| cup–trunk | 45 |
| handle–trunk | 0 |

Eight of the fifteen subsets include handle–trunk. They have no interaction points. None were invented. Those subsets produce no pose and hang on 0 of 21 feasible racks.

The other seven subsets all reproduce the demonstration pose to numerical precision (translation about 1e-15 m, rotation about 0 degrees). All seven are inside the predeclared tie of 5 mm and 5 degrees. The name tie-break selects `cup-peg`. That is not a unique identification of the handle–peg relation.

A correspondence-free nearest-neighbor alignment, 15 iterations from four fixed yaws, moves about 3.2 official pose-distance units away from that exact pose. The reported transforms are the Kabsch solutions, not those nearest-neighbor results. The spread says the paper's chamfer search can leave the true pose even when known correspondences recover it exactly.

## Transfer

Twenty-two racks were built. Twenty-one have at least one reference hanging pose found by placing the handle opening on the peg. `peg_angle_+15` has none and is excluded from the rates. Predicted poses on it are still in `transfer_trials.csv`.

Hanging counts on the 21 feasible racks:

| subset | reconstruction | hangs |
| --- | --- | --- |
| cup–peg (name-selected) | exact | 17/21 |
| handle–peg | exact | 17/21 |
| handle–peg+cup–peg | exact | 17/21 |
| handle–peg+cup–peg+cup–trunk | exact | 17/21 |
| cup–peg+cup–trunk | exact | 16/21 |
| handle–peg+cup–trunk | exact | 15/21 |
| cup–trunk | exact | 11/21 |
| no adaptation | not a reconstruction | 12/21 |
| any subset that includes handle–trunk | no points | 0/21 |

`cup-peg` and `handle-peg` succeed on the same 21-rack set. Four subsets share the maximum of 17. The name rule happened to land on one of them. It did not beat handle–peg, and it did not identify it.

`cup-trunk` has the same reconstruction score and hangs on 6 fewer racks. That is the comparison the hypothesis asks for. Reconstruction error has no variation across these seven subsets, so a correlation between reconstruction error and hanging rate is not defined. The rate spread at a tied score is 11/21 to 17/21.

## Where the tied subsets disagree

`cup-trunk` ignores the peg. If the peg moves and the trunk does not, its predicted mug pose stays at the demonstration pose. That pose interpenetrates a peg shifted by 2 cm or 3 cm, a peg tilted down by 8 or 15 degrees, and the raised-and-thick combined rack. On `peg_scale_0.67` and `short_peg_thick_trunk` the mug is released clear of the peg and falls. Handle–peg follows the edited peg and still hangs in the first group. Both fail when the peg is very short or tilted down by 8–15 degrees: `peg_scale_0.67`, `peg_angle_-8`, `peg_angle_-15`, and `short_peg_thick_trunk`.

On `trunk_r_0.060`, the demonstration pose still hangs, and so does handle–peg. Cup–trunk pulls the cup onto the thicker pole and starts 7.8 mm inside it, so the transfer is counted as a failure even though the handle is touching a peg. The wide video makes that intersection easier to see than the 1 cm intersection on the raised peg, which is real in the contact distance and easy to miss in the wide camera.

Sixteen of the seventeen handle–peg hangs also settle. Settling was not required.

## Answers

- Seven subsets reconstruct the demonstration. Eight cannot, because the handle never comes within 5.5 cm of the trunk.
- Among the seven, the reconstruction score does not rank them. A nearest-neighbor search with the paper's iteration count does not stay on that shared pose.
- Equal reconstruction scores do correspond to different hanging rates: 11/21 for cup–trunk versus 17/21 for handle–peg and for the name-selected cup–peg.
- Peg motion with a fixed trunk makes cup–trunk and handle–peg predict different poses. A thicker trunk makes cup–trunk penetrate while handle–peg still hangs.
- The name-selected subset ties the best hanging rate on this sweep. That is luck of the tie-break, not evidence that reconstruction found the functional relation. Cup–trunk is an equally accurate reconstruction and a worse transfer.
- The handle–trunk failures are missing correspondences, not bad optimization. The cup–trunk failures are the wrong relation: the pose ignores the peg, or it drives the cup into the trunk. Four racks remain failures even for handle–peg. One rack has no reference hang at all.

## What this does not show

The authors' PCA warp, relational descriptors, and CUDA chamfer search were not run. An oracle with known correspondences makes demonstration reconstruction exact for every well-conditioned subset. Their code would add shape error, and that error might break the tie. This experiment does not measure that.

The tie-break selected a subset that transferred as well as handle–peg. The hypothesized failure mode is visible in the tied cup–trunk subset, not in the single named winner.

The detector was not retuned. Penetration deeper than 4 mm is a transfer failure even if the contact heuristic would have said hanging. The simulator never plans a grasp or a path.
