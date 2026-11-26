# Detector accuracy

Scored only on trials with an independent SUCCESS or FAILURE label.
AMBIGUOUS and unlabeled trials are excluded from the rates below.

Scored trials: 29
Unlabeled (excluded): 171
Ambiguous (excluded): 0
Accuracy: 0.931
Precision (SUCCESS): 1.000
Recall (SUCCESS): 0.800
False positives (predicted PASS, labeled FAILURE): 0
False negatives (predicted FAIL, labeled SUCCESS): 2

Confusion matrix (rows are labels, columns are detector PASS / FAIL):

| label \ detector | PASS | FAIL |
| --- | --- | --- |
| SUCCESS | 8 | 2 |
| FAILURE | 0 | 19 |

Disagreements:

- mug_scale_105/t008 FN: label SUCCESS, detector FAIL, failed [angular_speed]. Close-up shows the peg through the handle and the mug off the floor. It is still swinging at 15 s.
- mug_scale_105/t033 FN: label SUCCESS, detector FAIL, failed [angular_speed]. Close-up shows the peg through the handle and the mug off the floor. It is still swinging at 15 s.
