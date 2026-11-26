# Stage 3 protocol

Compare the squared two-target objective with the unsquared one in one dimension, then evaluate the nearest-neighbour cost on saved mug samples along the line from the handle–peg translation to the cup–peg translation.

Ablations, one at a time: squared versus unsquared distance, and pooled matching versus matching restricted to the same semantic part. No optimizer, no scale, no change to the upstream repository. Samples are the seed-0 duplicate clouds from `results/chamfer_density_v1/samples/`.

```bash
.venv/bin/python run_chamfer_mechanism.py
```
