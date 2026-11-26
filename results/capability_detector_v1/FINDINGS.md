# Capability detector findings

On the nominal hang the base-removed branch drops 0.5 cm and stays on `rack_peg_x_pos`. Removing that peg drops 7.1 cm onto the floor. The check passes.

On the handle raised 25 mm, the original demonstration carries 15% of the weight on the peg and 85% on the base. After the base is removed it drops 1.4 cm and stays on the same peg. Removing the peg drops 6.0 cm. Under the agreed definition this demonstration is valid. The 60% load rule rejects it.

Against the earlier visual labels:

| Split | TP | FN | FP | TN | Accuracy |
| --- | --- | --- | --- | --- | --- |
| Development | 17 | 2 | 0 | 23 | 0.95 |
| Held-out | 18 | 3 | 0 | 23 | 0.93 |

There are no false positives. The false negatives are mixed or low poses whose peg-removal drop is under 3 cm, so the peg is not what holds them. `supp_low_02` was visually called a hang and is actually on the floor. The tolerances were not changed after seeing these cases.

The check is the one used for the reassessment. It is still not a human-adjudicated standard. The frame labels are an agent review.
