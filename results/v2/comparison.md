# Detector comparison

Hanging and settling were separated because two labeled hangs on the scaled mug were still swinging at 15 s. Scores on these same labels are retrospective. They are not an unbiased test of the revised rule.

Scores use the existing visual labels only. Unlabeled trials are excluded.

## Nominal labels

Original detector (hanging and settled):

# Detector accuracy

Scored only on trials with an independent SUCCESS or FAILURE label.
AMBIGUOUS and unlabeled trials are excluded from the rates below.

Scored trials: 40
Unlabeled (excluded): 0
Ambiguous (excluded): 0
Accuracy: 1.000
Precision (SUCCESS): 1.000
Recall (SUCCESS): 1.000
False positives (predicted PASS, labeled FAILURE): 0
False negatives (predicted FAIL, labeled SUCCESS): 0

Confusion matrix (rows are labels, columns are detector PASS / FAIL):

| label \ detector | PASS | FAIL |
| --- | --- | --- |
| SUCCESS | 23 | 0 |
| FAILURE | 0 | 17 |


Hanging check only:

# Detector accuracy

Scored only on trials with an independent SUCCESS or FAILURE label.
AMBIGUOUS and unlabeled trials are excluded from the rates below.

Scored trials: 40
Unlabeled (excluded): 0
Ambiguous (excluded): 0
Accuracy: 1.000
Precision (SUCCESS): 1.000
Recall (SUCCESS): 1.000
False positives (predicted PASS, labeled FAILURE): 0
False negatives (predicted FAIL, labeled SUCCESS): 0

Confusion matrix (rows are labels, columns are detector PASS / FAIL):

| label \ detector | PASS | FAIL |
| --- | --- | --- |
| SUCCESS | 23 | 0 |
| FAILURE | 0 | 17 |


## Reviewed geometry labels

Original detector:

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


Hanging check only:

# Detector accuracy

Scored only on trials with an independent SUCCESS or FAILURE label.
AMBIGUOUS and unlabeled trials are excluded from the rates below.

Scored trials: 29
Unlabeled (excluded): 171
Ambiguous (excluded): 0
Accuracy: 1.000
Precision (SUCCESS): 1.000
Recall (SUCCESS): 1.000
False positives (predicted PASS, labeled FAILURE): 0
False negatives (predicted FAIL, labeled SUCCESS): 0

Confusion matrix (rows are labels, columns are detector PASS / FAIL):

| label \ detector | PASS | FAIL |
| --- | --- | --- |
| SUCCESS | 10 | 0 |
| FAILURE | 0 | 19 |

