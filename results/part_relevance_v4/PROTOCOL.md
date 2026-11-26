# Stage 6 protocol

Reuse the corrected demonstration sets and the replayed poses from `results/support_reassessment_v1/`. Do not resimulate a pose that was already rolled out.

Report every subset inside the tie, not only the name the tie-break deploys. The expected success of a uniform draw over the tie is the selection result. The best member is an upper bound.

The mug-diverse strategy is the corrected Experiment 3 `mug_only` set. Its transfer onto unseen racks uses the Experiment 2 held-out racks and the D0-source predictions already stored for those racks.

```bash
.venv/bin/python run_corrected_selection.py
```
