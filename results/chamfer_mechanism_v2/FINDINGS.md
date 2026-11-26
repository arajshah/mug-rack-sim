# Mechanism, extended

On synthetic rigid clouds, the unsquared nearest-neighbour cost is minimized at an endpoint for a pure translation, a pure yaw, and a combined conflict. Copying the cup five times moves that endpoint from the handle target to the cup target. Squaring the same distance moves the minimum into the interior (alpha 0.05 to 0.95 depending on the case). Forbidding cross-part matches does not change the argmin in any of these 24 settings.

At the handle target, some cup points do have a nearer constraint point on the handle. That fraction is recorded in `synthetic.json`. It does not move the location of the minimum when matches are restricted, so it is not the cause of the endpoint preference.

Known-correspondence Kabsch on the same five-copy cloud sits farther from the handle target than the part-normalized weights, which is the count effect and not the unsquared effect.

This agrees with the mug translation-line results in `results/chamfer_mechanism_v1/`. It does not say that every unsquared Chamfer problem on arbitrary clouds selects one semantic part. The GPU comparison of the optimized upstream pose against this line is in the Chamfer sweep under `results/chamfer_density_v3/runs/`, which was still running when this note was written.
