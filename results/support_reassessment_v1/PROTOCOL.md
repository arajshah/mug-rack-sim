# Stage 2 protocol: reassess earlier experiments

The support-aware detector is the provisional rule frozen in `results/support_detector_v1/frozen_detector.json`: handle–peg load share at least 0.60, handle–peg contact above 0.20, floor contact below 0.05, over the last 0.6 s. It is provisional. Every table also keeps the original detector.

## Replay

Every saved scene from detector-validation v2, Experiments 1–3, and the density baseline is stepped again. The original detector is recomputed and compared with the stored label. Experiments 1 and 2 stored "hanging" as hanging and within the −4 mm tolerance; the comparison uses that definition. Experiments 3 and the density baseline stored hanging separately from admissibility.

Support shares use `mugrack/support.py`. Counterfactual peg removal is recorded. Earlier result directories are not written.

## Demonstrations

A demonstration or feasibility reference is:

- **valid** if the original or the support detector hangs, penetration is within 4 mm, the support detector hangs, handle–peg share is more than 0.10 from 0.60, and base share is at most 0.05;
- **invalid** if the support detector does not hang or penetration exceeds 4 mm;
- **ambiguous** otherwise (support-aware hang with noticeable base contact or a share near the threshold).

## Replacement search

Fixed before re-selection and independent of subset scores. The handle opening is placed on the +X peg at t = 0.55, 0.65, 0.75, 0.85, 0.95, yaw 0, then the same t values at yaw ±10°. The first candidate that is support-aware hanging and within 4 mm is kept. No passing candidate is recorded as "no valid placement found." That is not a proof that none exists.

Only demonstrations used for relationship selection are replaced. Held-out feasibility is re-screened with the same search. Held-out predicted poses are the original predictions; they are not recomputed.

## Selection

Experiment 2 is re-scored with `run_part_relevance_v2._cross_rows` after replacing D2. Experiment 3 is re-scored with `run_part_relevance_v3._select` after replacing Dhandle. Rpeg and Dcup are unchanged.

```bash
.venv/bin/python run_support_reassessment.py measure
.venv/bin/python run_support_reassessment.py join
.venv/bin/python run_corrected_selection.py
```
