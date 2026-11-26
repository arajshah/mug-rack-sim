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
