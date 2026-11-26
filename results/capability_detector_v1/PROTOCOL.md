# Capability detector protocol

A placement is a hang when the handle stays on one peg after the rack base is removed, and removing that peg as well makes the mug drop or reach the floor. The mug does not have to carry most of its weight on the peg while the base is present.

The original rollout is 15 s. Each counterfactual starts from that terminal state and runs another 15 s. The terminal window is the last 0.6 s.

Pass conditions, frozen before the held-out alignment sweeps:

- Original window: handle contact with the peg that had the most handle contacts above 20%, floor contact below 5%. No origin-height test.
- Base removed: the same peg still above 20%, floor below 5%, center-of-mass drop at most 5 cm, horizontal slide at most 4 cm.
- That peg also removed: drop at least 3 cm, or floor contact at least 5%.

A larger motion that still ends on the peg is flagged `recatch` and is not a pass. Staying up without the peg is flagged `supported_without_peg` and is not a pass.

Load share is recorded. The 60% rule is reported beside this one and is not the decision.

Visual labels from Stage 1 are the reference for the confusion matrix. `hang` and `mixed` are the positive class, because a base-supported peg engagement counts. `unclear` is excluded. These labels are an agent review of frames, not human ground truth.

```bash
.venv/bin/python run_capability_detector.py validate
.venv/bin/python run_capability_detector.py reassess
.venv/bin/python run_capability_summary.py
```
