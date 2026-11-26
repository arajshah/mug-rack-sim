# PSW research report

Oracle geometry and the unmodified upstream alignment code at commit `a3c67e1`. No shape model was trained. The support-aware detector is provisional. Earlier result directories were not overwritten.

## 1. Physical evaluation

A hang, in the provisional definition, has handle–peg contact above 20% of the last 0.6 s, floor contact below 5%, and at least 60% of the mug's weight carried by handle–peg contact. Vertical force includes friction. The window-mean support sums to \(1 + \bar a_z/g\) within \(1.4\times10^{-4}\) on 102 cases.

The threshold was chosen on development cases and then frozen. On the clear reference cases both the original detector and this one score 17/17 and 22/22 on development and 18/18 and 22/22 on held-out. Every threshold from 0.25 to 0.90 is perfect there, so the clear cases do not validate 0.60.

The cases that separate the detectors are base-loaded. A handle raised 25 mm carries 87% of its weight on the rack base and still passes the original detector. Removing the pegs drops it 6.2 cm; removing the base drops it 0.8 cm. It is peg-capable and base-supported. The load-based rule rejects it. A capability-based rule would accept it. That choice needs a human decision. Details, videos, and the ambiguous list are in `results/support_detector_v1/`.

## 2. Effect on earlier experiments

Replay matches every stored original label (240, 176, 224, 256, and 1107 rows).

Revised hanging is lower: v2 127/240 to 124/240, Experiment 1 145/176 to 125/176, Experiment 2 173/224 to 159/224, Experiment 3 252/256 to 223/256, density baseline 1107/1107 to 951/1107. The losses are mostly base-supported poses. Five low poses (height 4.3–4.9 cm, handle–peg share about 0.75) flip the other way because the height test is gone and the support test passes.

Experiment 2's D2 and Experiment 3's raised-handle demonstration fail the support rule (base shares 0.61 and 0.82). Replacing them with the first pre-registered peg pose that passes:

- Experiment 2's diverse strategies deploy cup–peg+cup–trunk instead of a handle–peg subset. Revised held-out success goes from 18/26 to 17/26.
- Experiment 3's mug-only strategy no longer isolates handle–peg. Handle–peg, cup–peg, and handle–peg+cup–peg tie at 21–26 mm. The earlier unique selection used the invalid demonstration.
- The rack-only trio stays tied at 3 mm. A change in the printed winner is a \(10^{-6}\) degree tie-break, not a new score.

The ranking "handle–peg ahead of cup–peg by a small margin" still holds on the Experiment 3 sweep (26/32 versus 23/32 revised admissible). The claim that mug diversity uniquely identifies handle–peg does not.

## 3. Why the upstream objective switches

The squared two-target cost has a unique minimizer at the weighted average. The unsquared cost jumps to whichever target has more weight, and the whole interval is optimal when the weights are equal.

On the saved mug clouds, the unsquared nearest-neighbour cost is minimized at an endpoint (HP at cup:handle 1:5, CP at 5:1). The squared version of the same cost is minimized in the interior (alpha 0.15 to 0.95). Restricting matches to the same semantic part does not move those minima. The switch is the unsquared distance, not cross-part matching and not a failure of the optimizer to find an interior point. Equal counts are not equal pull, because the cup and the handle have different shapes. `results/chamfer_mechanism_v1/`.

## 4. Alternative objectives

Part-normalized Kabsch gives each part total weight 1. Duplicating a part does not move the pose. Across the tested ratios its HP-to-CP fraction stays near 0.53 (standard deviation 0.006 on duplicates, 0.009 on resampled clouds), against 0.262 for equal point weights. Unique-point weights fix duplicates and do nothing for freshly sampled clouds (standard deviation 0.248).

This removes between-part count bias. It does not decide which part matters, and the resulting pose is the balanced equal-points pose already simulated.

## 5. Selection, ties, and racks

On ten held-out mugs the revised admissible rates of the tied peg subsets are 9/10 (handle–peg+cup–peg), 8/10 (handle–peg), and 7/10 (cup–peg). A uniform draw expects 0.80. The name tie-break's 8/10 is not the best member.

Transferred from D0 onto 26 unseen racks, those three subsets are each 18/26. Mug-diverse selection does not improve rack transfer, and it does not separate the three subsets.

## 6. Conclusions

Supported:

- The original detector accepts base-supported poses that still touch the peg.
- Between-part point counts move a squared, equally weighted Kabsch pose in proportion to the counts, and only when the part targets disagree.
- The unsquared nearest-neighbour cost does not average disagreeing targets. It selects an endpoint.
- Giving each semantic part equal total weight removes that count dependence for Kabsch.
- After invalid demonstrations are replaced, mug diversity does not uniquely select handle–peg.

Not supported:

- That 0.60 is the right task threshold. The validation cases that would decide it are ambiguous.
- That part normalization improves hanging. It reproduces the balanced pose.
- That handle–peg is necessary for hanging. The combined subset matches or beats it on the small held-out sets.
- That the full learned PSW pipeline behaves as this oracle alignment does.

## 7. Next step

A person should label the ambiguous base-loaded cases, in particular the raised-handle family, as hang or not. Until that label exists, physical comparisons should keep both detectors. The following experiment, if the load-based rule is accepted, is to rerun cross-demonstration scoring with part-normalized Kabsch on the corrected demonstration set and test whether the tie changes. That was not done here.

## Tests

`tests.test_support_detector` (10), `tests.test_alignment_objectives` (6), plus the earlier suites. Commands are in each stage's `PROTOCOL.md`.
