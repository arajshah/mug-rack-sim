# Findings

The hanging check was not retuned on these trials. Thresholds remain the original ones: mug-origin height above 0.05 m, mean linear speed below 0.05 m/s, mean angular speed below 0.10 rad/s, handle–peg contact on more than 20% of the last 0.6 s, and mug–floor contact on less than 5%.

Labels were made from the rendered frames, not from the detector. One reviewer. No trial was labeled `AMBIGUOUS`.

## Nominal geometry

40 trials, seed 20261117, 15 simulated seconds. The set is 2 baseline scenes, 11 clear threaded placements (9 on the +X peg, 2 on the +Y peg), 13 obvious misses, and 14 borderline placements.

Visual labels: 23 SUCCESS, 17 FAILURE. The detector matched all 40.

| label \ detector | PASS | FAIL |
| --- | --- | --- |
| SUCCESS | 23 | 0 |
| FAILURE | 0 | 17 |

Accuracy 1.00, precision 1.00, recall 1.00. False positives 0, false negatives 0. Report: `results/nominal/accuracy_report.md`.

There is no false classification on this set to dissect. The margins on the successes were large: handle–peg contact was 100% of the final window, floor contact was 0, the fastest mean linear speed was 0.0049 m/s, and the fastest mean angular speed was 0.036 rad/s. Every success also stayed in contact with the pole. The peg slopes down toward the pole, so the settled hang leans on the pole while the handle stays on the peg. The pictures show that pose, which is the same pose as `mug_on_rack.xml`.

Borderline releases did not all do the same thing. Eleven ended as hangs and three ended on the floor (`t029`, `t030`, `t031`, the placements just past the peg tip). The detector followed that split.

Two of the floor outcomes, `t029` and `t031`, lay on their side. Their mug-origin height was 0.076 m, which is above the 0.05 m cutoff, so height alone would have called them hangs. Floor contact was continuous and handle–peg contact was absent, so the full check called them failures. That is why the contact terms are doing work even though this particular set has no detector errors.

This perfect score is for settled hangs versus falls in this scene. It does not include a mug that is still swinging on the peg at 15 s. The geometry run below does.

## Geometry

Same poses and the same check. A trial that begins more than 4 mm interpenetrated is an unreliable release and is left out of the flip count. Review images were rendered for every reliable flip and for one non-flipping hang and one non-flipping fall per variant. Accuracy below is only those 29 frames. The other 171 simulations were not visually reviewed.

| variant | reliable trials | unreliable releases | detector PASS (reliable) | flips vs nominal | reviewed frames | reviewed errors |
| --- | --- | --- | --- | --- | --- | --- |
| longer +X peg | 40 | 0 | 26 (nominal 23) | 3 | 5 | 0 |
| shorter +X peg | 40 | 0 | 9 (nominal 23) | 14 | 16 | 0 |
| raised +X peg | 37 | 3 | 20 (nominal 20) | 0 | 2 | 0 |
| mug scale 1.05 | 39 | 1 | 20 (nominal 22) | 2 | 4 | 2 false negatives |
| thicker pole | 38 | 2 | 21 (nominal 21) | 0 | 2 | 0 |

On the 29 reviewed frames: accuracy 0.931, precision 1.00, recall 0.80, false positives 0, false negatives 2. Confusion matrix and notes: `results/geometry/accuracy_report.md`.

Lengthening the peg turned the three just-off-tip misses into hangs. The pictures show the mug on the longer hook, and the detector says PASS.

Shortening the peg dropped 14 nominal hangs to FAIL. Thirteen of those frames show the mug on the floor. `shorter_x_peg/t005` is off the floor and against the pole, but the close-up shows the peg next to the handle rather than through it, so it was labeled FAILURE. The detector failed it for having no handle–peg contact. That call agrees with the label. One nominal hang (`t002`) still fits the short peg; the picture and the detector both say it is hanging.

Raising the peg 1.5 cm and thickening the pole did not change any reliable prediction. The controls still look like a hang and a fall. These two edits were not reviewed trial by trial, so that is not an accuracy claim. Six releases started inside the new geometry and were not used:

- raised peg: `t034` (−7.2 mm), `t035` (−11.2 mm), `t036` (−12.2 mm)
- mug scale 1.05: `t037` (−5.4 mm)
- thicker pole: `t003` (−5.6 mm), `t006` (−4.5 mm)

The two false negatives are `mug_scale_105/t008` and `mug_scale_105/t033`. Close-ups show the peg through the handle and the body off the floor, so both are SUCCESS. Over the last 0.6 s the mean angular speed was 0.223 and 0.231 rad/s, handle–peg contact was 100%, and floor contact was 0. The only failed term is angular speed. The 5% larger mug was still swinging at 15 s. The 0.10 rad/s cutoff was not changed after seeing this.

## Not implemented

Using `mug_upright.obj` or `rack_meters.obj` as collision geometry was not simulated. MuJoCo would collide the convex hull, which seals the handle and fuses the pegs. Scaling only the handle capsules, without the visual mesh, was also skipped, because the picture and the contact model would then be different objects.

## Code notes that do not change the baseline result

Importing `build_scene.py` used to rewrite both baseline scenes. It now writes only when run as a script.

The free-joint velocity is read from the `mug_free` joint address. On these scenes that joint is the only one, so the numbers match the old `qvel[:6]` read. The 15-second baseline is unchanged: height 0.120 m, linear speed 0.004, angular speed 0.033, handle–peg contact 100%, floor contact 0%, PASS. The miss is still FAIL, on the floor.

A fallen mug reports an origin height near −0.002 m. The collision cylinder starts about 2 mm above the visual base, so the origin sits slightly under the floor plane while the collider rests on it. The 0.05 m cutoff still separates that pose from a hang. The baseline colliders were not edited.

## Limits and next runs

These labels are one pass over rendered frames, not a second person and not a blinded rating study. Nominal outcomes were visually obvious, which is why a perfect score there is weak evidence about borderline motion.

Do not refit the five thresholds on `results/nominal` or `results/geometry` and then quote those same trials as test accuracy. A useful next set is new poses, or the same poses with a small initial angular velocity, held out from any threshold change. That set should contain hooked mugs that are still moving at the scoring window. Either run longer than 15 s, or score "hooked" separately from "settled", and decide which one the task wants before touching the cutoff.

Other runs that stay on this collider model: mug scale 0.95, a small peg-radius change, and a second reviewer on the frames already saved under `results/`.
