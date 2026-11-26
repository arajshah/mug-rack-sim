# Findings: several demonstrations do not identify one relationship

Cross-demonstration error is an extension of PSW, not the paper's rule. The paper reconstructs each demonstration from itself. That self-score is still exact for every subset that has interaction points, so averaging those self-scores cannot rank them. The score here instead asks whether parameters taken from placement A predict placement B.

Selection never saw held-out hanging labels. Kabsch was not replaced by nearest-neighbor alignment.

## Demonstrations

All five placements hang and settle, with initial penetration no deeper than 4 mm. They were built by the baseline pose or by `pose_through_local_point`, not by a relationship subset.

| id | rack | mug position (m) |
| --- | --- | --- |
| D0 | nominal | (0.115, −0.102, 0.128) |
| Dsame | same rack as D0 | (0.087, −0.099, 0.115) |
| D1 | peg raised 0.025 m | (0.0825, −0.099, 0.138) |
| D2 | peg lowered 0.018 m | (0.105, −0.099, 0.106) |
| D3 | trunk radius 0.048 m, same peg | same pose as D0 |

D0 and D2 have no handle–trunk pairs. Dsame and D1 do, because those poses sit closer to the pole. Subsets that need a missing relation on any source demonstration are ineligible. For the sets that include D0, the seven subsets from Experiment 1 remain the eligible ones.

## Does diversity shrink the tie?

Mean translation error, and how many subsets stay within 5 mm and 5 degrees of the best:

| strategy | demonstrations | tied | deployed subset | held-out hangs |
| --- | --- | --- | --- | --- |
| single_D0 | D0 | 7 | cup–peg | 20/26 |
| two_identical | D0, Dsame | 7 | handle–peg+cup–peg+cup–trunk | 20/26 |
| two_peg | D0, D1 | 7 | cup–peg+cup–trunk | 19/26 |
| three_diverse | D0, D1, D2 | 5 | handle–peg+cup–peg | 20/26 |
| four_diverse | D0, D1, D2, D3 | 6 | handle–peg+cup–peg | 20/26 |

Identical geometry does not help. Every eligible subset has the same mean error, 0.0309 m and 0 degrees, because the rack does not change and every subset predicts the source pose. The error is the distance between the two poses.

D0 with the raised peg still leaves all seven inside the 5 mm band. Cup–trunk is 0.0342 m and handle–peg is 0.0359 m; the best subset is 0.0327 m. The band is wider than that gap.

Three demonstrations push cup–trunk to 0.0327 m against a best of 0.0240 m, so it leaves the tie. The tie falls from 7 to 5. Adding the trunk demonstration brings one subset back, and the tie rises to 6. More demonstrations are not monotone.

Handle–peg and cup–peg keep the same mean error in every primary strategy. Three and four demonstrations do not separate them. A sensitivity pair, D0 with the lowered peg, cuts the tie to three, and those three are still handle–peg, cup–peg, and their union, with identical errors. D1 with D2 is the only scored set whose name rule returns handle–peg alone, and cup–peg remains inside its tie.

## Held-out racks

Twenty-eight racks were reserved. Twenty-six have an independent hanging pose. `hold_dz_-0.030` and `hold_angle_+18` do not, and they are out of the rates.

On the 26, handle–peg and cup–peg succeed on the same racks, 20/26, and both settle. The subsets that add those two relations, with or without the trunk, also score 20/26. Cup–trunk scores 15/26 under the penetration rule. No adaptation scores 18/26.

The deployed subset of every primary strategy except `two_peg` hangs on 20/26. `two_peg` deploys cup–peg+cup–trunk and hangs on 19/26. Extra demonstrations do not raise held-out success above the single-demonstration name break, which had already landed on a best subset.

Cup–trunk is worse under the written rule, and the videos show why the count moves. On a peg raised by 3.5 cm it leaves the mug at the demonstration height, 14 mm inside the peg. On a 7 cm trunk it pulls the cup into the pole, 13 mm of overlap. In both clips the 15 s hanging check still ends `hanging_and_settled`. Of cup–trunk's 11 scored failures, 7 are overlaps that the release later resolves into a hang, 3 are real falls, and 1 is an overlap that still falls. The gap between 15/26 and 20/26 is mostly the penetration rule, not a mug on the floor.

## Answers

- Geometric diversity can shrink the tie. Identical geometry cannot. The shrink is small, and a fourth demonstration undoes part of it.
- Cross-demonstration error does not, at 5 mm, separate cup–trunk after one extra peg pose. It does after two peg heights. Handle–peg and cup–peg stay tied.
- Two copies on one rack give every subset the same error.
- The subsets that remain tied are the ones built from handle–peg and cup–peg. Their parent points move together when the peg is translated, so the rigid fit makes the same prediction.
- Held-out hanging does not improve once the single-demo rule has already picked a member of that group. Choosing the numeric winner inside a wide tie can pick a subset that is one rack worse.
- Two diverse peg demonstrations were not enough to leave the 5 mm band. Three were enough to drop cup–trunk. That did not change the deployed hanging rate.
- The result depends on which pair is used. D0 with D1 keeps seven ties. D0 with D2 keeps three. The held-out rate of the survivors stays 20/26.
- Yes. Self-reconstruction is exact for every nondegenerate subset, whatever the other demonstrations are. A cross-demo error can also be large for a useful relation when the two successful poses are not the same station on the peg. D0 and D1 differ in x as well as z, so a pure vertical shift of the peg does not map one recorded pose onto the other.

## Limits

This is still the oracle Kabsch diagnostic, not the authors' shape warp or chamfer search. The nearest-neighbor drift is a bad yaw on a round cup; it is documented in `alignment_audit.md` and was not used for selection.

A relationship that transfers on these racks is not thereby the unique cause of hanging. Handle–peg and cup–peg are not distinguished here. The penetration rule and the 15 s hanging check disagree on several cup–trunk placements, so the size of the practical gap depends on whether initial overlap counts as failure.
