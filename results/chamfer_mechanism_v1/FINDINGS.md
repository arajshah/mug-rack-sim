# Stage 3 findings: why the upstream objective switches

## One-dimensional model

For two relationships that want translations \(t_H\) and \(t_C\), with positive weights \(w_H\) and \(w_C\):

\[
L_2(t)=w_H(t-t_H)^2+w_C(t-t_C)^2
\quad\text{has the unique minimizer}\quad
t^\star=\frac{w_H t_H+w_C t_C}{w_H+w_C}.
\]

Equal weights give the midpoint. The pose moves continuously as the weight ratio changes. This is the Kabsch objective when the conflict is a pure translation and the two parts share a centroid.

\[
L_1(t)=w_H|t-t_H|+w_C|t-t_C|
\]

has a different shape. If \(w_H>w_C\), the only minimizer is \(t_H\). If \(w_C>w_H\), it is \(t_C\). If the weights are equal, every point between \(t_H\) and \(t_C\) is a minimizer. There is no compromise once one weight is larger. This is a model, not a proof about Chamfer distance. `model.json` records the five weight pairs.

## The mug objective surface

The diagnostic cost is the mean nearest-neighbour distance from the rigidly moved sample to the constraint cloud (each part placed at its own target). It is evaluated at 21 poses on the straight line from the HP translation to the CP translation. No optimizer is involved, so a minimum at an endpoint is a property of the cost.

On the saved duplicate samples, seed 0:

| Sample | Unsquared argmin | Squared argmin |
| --- | --- | --- |
| Handle +25 mm, cup:handle 1:5 | 0.00 (HP) | 0.15 |
| Handle +25 mm, 1:1 | 1.00 (CP) | 0.75 |
| Handle +25 mm, 5:1 | 1.00 (CP) | 0.95 |
| Low handle / high cup, 1:1 | 1.00 (CP) | 0.70 |
| Cup radius 82 mm, 1:1 | 0.00 (HP) | 0.45 |

Forbidding matches across the cup and the handle changes the argmin by 0.00 in every unsquared case and by 0.00 in every squared case. Cross-part matching is not what creates the switch on these samples.

Squaring the same nearest-neighbour distance moves the minimum into the interior, toward a compromise, on every sample. The switch is the unsquared distance. Equal point counts do not imply equal pull: at 1:1 the unsquared cost prefers one endpoint (CP on the two large conflicts, HP on the smaller cup-radius conflict) because the parts have different spatial extent. That matches the baseline, where 1:1 seeds landed on either target.

The upstream optimizer is therefore following the cost, not missing a better interior point. Scale and relational labels can move the exact switch point, which is why the full objective and this translation-only diagnostic do not pick the same endpoint at 1:1. They agree that the unsquared cost does not average the two targets.

```bash
.venv/bin/python run_chamfer_mechanism.py
.venv/bin/python -m unittest tests.test_alignment_objectives
```
