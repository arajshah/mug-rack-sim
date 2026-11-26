# Geometry robustness

Visual accuracy on the rendered subset is in `accuracy_report.md`.
That score uses only trials with a review image (every prediction flip, plus one hang and one fall that did not flip).
The other trials were not visually reviewed and are not an accuracy result.

Predictions use the same frozen detector as the nominal scenes.
A trial with initial penetration deeper than 4 mm, or a non-finite pose, is an unreliable initial condition and is excluded from the flip count.
Prediction flips are not accuracy. Accuracy is computed only where an independent visual label exists.

Not simulated:

- `concave_obj_collision`: MuJoCo collides a mesh geom as its convex hull. Using mug_upright.obj or rack_meters.obj as collision geometry would close the handle opening and merge separate pegs into one hull, so the hanging task would no longer be the one the capsule model tests.
- `handle_only_scale`: Scaling the handle capsules without the visual mesh would make a rendered label refer to different geometry than the contact model. That comparison was not run.

## longer_x_peg

Extend the +X peg tip from x=0.15 m to x=0.19 m along the same slope. Radius unchanged.

- Reliable trials: 40 / 40
- Unreliable initial conditions: 0
- Detector PASS on reliable trials: 26 (nominal PASS on those same trials: 23)
- Prediction flips vs nominal: 3
- Flip ids: t029, t030, t031

## shorter_x_peg

Shorten the +X peg tip from x=0.15 m to x=0.10 m along the same slope. Radius unchanged.

- Reliable trials: 40 / 40
- Unreliable initial conditions: 0
- Detector PASS on reliable trials: 9 (nominal PASS on those same trials: 23)
- Prediction flips vs nominal: 14
- Flip ids: t000, t004, t005, t008, t010, t026, t027, t028, t032, t034, t035, t036, t038, t039

## raised_x_peg

Translate the +X peg up by 1.5 cm. Length, slope, and radius unchanged. The root stays inside the pole.

- Reliable trials: 37 / 40
- Unreliable initial conditions: 3
- Detector PASS on reliable trials: 20 (nominal PASS on those same trials: 20)
- Prediction flips vs nominal: 0
- Unreliable ids: t034, t035, t036

## mug_scale_105

Uniform mug scale 1.05 on the visual mesh, collision primitives, and inertia (mass scales with volume, inertia with length^5). Rack geometry unchanged.

- Reliable trials: 39 / 40
- Unreliable initial conditions: 1
- Detector PASS on reliable trials: 20 (nominal PASS on those same trials: 22)
- Prediction flips vs nominal: 2
- Flip ids: t008, t033
- Unreliable ids: t037

## thicker_pole

Increase the rack pole radius from 3.75 cm to 5.0 cm. Pegs and the mug are unchanged.

- Reliable trials: 38 / 40
- Unreliable initial conditions: 2
- Detector PASS on reliable trials: 21 (nominal PASS on those same trials: 21)
- Prediction flips vs nominal: 0
- Unreliable ids: t003, t006
