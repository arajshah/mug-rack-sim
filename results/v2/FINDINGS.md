# Hanging and settling as separate outcomes

## Objective

The first detector treated a mug as a success only when it was both supported by the rack and nearly still. Two visually confirmed hangs on a 5% larger mug were still swinging after 15 seconds, so that rule called them failures. This rerun keeps that rule as a baseline and scores support and motion separately.

The labels used below are the ones already stored in `results/nominal/manual_labels.csv` and `results/geometry/manual_labels.csv`. No new labels were created. The split was motivated by errors on this same set, so a higher score here is a retrospective check. It is not an unbiased test of generalization.

## Simulation

MuJoCo 4.0.1, timestep 0.002 s, implicit-fast integrator, gravity `(0, 0, -9.81)`. Each release lasts 15 s. Statistics use the last 0.6 s, sampled every step.

The visual meshes are `assets/mug_upright.obj` and `assets/rack_meters.obj`. They do not collide. Collision is a proxy:

- Mug cup: cylinder, radius 0.076 m, half-height 0.105 m, centered at local `(0, 0, 0.107)`.
- Handle: four capsules of radius 0.010 m forming an opening. A single mesh collider would use the convex hull and close that opening.
- Rack: base cylinder radius 0.15 m, pole radius 0.0375 m, and four peg capsules of radius 0.0125 m.
- The +X peg runs from `(0, 0, 0.194)` to `(0.15, 0, 0.265)` m.
- Mug mass 0.35 kg. The two baseline scenes, `mug_on_rack.xml` and `mug_miss.xml`, were not edited.

The 40 poses are the saved file `results/nominal/configs.json` (seed 20261117): the two baselines, 11 clear threaded placements, 13 obvious misses, and 14 borderline placements. The same poses were repeated under each geometry change.

## Geometry changes

Only the +X peg, the mug scale, or the pole radius changes. Other pegs stay at their original endpoints. A release that starts more than 4 mm interpenetrated is excluded from the outcome counts and listed separately. Both detectors still record a prediction for it.

| variant | change |
| --- | --- |
| longer +X peg | tip moves to `(0.19, 0, 0.2839)` m along the same slope; radius stays 0.0125 m |
| shorter +X peg | tip moves to `(0.10, 0, 0.2413)` m; radius stays 0.0125 m |
| raised +X peg | both endpoints move up 0.015 m, to z = 0.209 and z = 0.280 |
| mug scale 1.05 | visual mesh, collision primitives, and inertial offset scale by 1.05; mass scales by `1.05^3`; inertia scales by `1.05^5` |
| thicker pole | pole radius 0.0375 m to 0.050 m |

Concave OBJ collision was not run. MuJoCo would collide the convex hull.

## Detector definitions

Thresholds are unchanged. A value exactly on a threshold fails.

**Original baseline.** All five conditions:

- mean mug-origin height > 0.05 m
- mean linear speed < 0.05 m/s
- mean angular speed < 0.10 rad/s
- handle–peg contact on more than 20% of the window
- mug–floor contact on less than 5% of the window

**Hanging.** The three support conditions only. Velocity is not an input. Contact with the pole, the base, or the cup against a peg does not count as hanging. The handle has to meet a peg.

**Settling.** Mean linear speed < 0.05 m/s and mean angular speed < 0.10 rad/s, same window.

| hanging | settled | outcome |
| --- | --- | --- |
| yes | yes | `hanging_and_settled` |
| yes | no | `hanging_not_settled` |
| no | yes | `not_hanging_settled` |
| no | no | `not_hanging_not_settled` |

The original PASS is exactly hanging and settled. That identity is unit-tested, including on the numerical edges of each threshold.

## Results

240 simulations: 40 nominal and 200 across the five variants. Six releases are excluded for initial penetration. On the other 234, the outcome counts are:

| variant | reliable | excluded | hanging and settled | hanging, not settled | not hanging, settled | not hanging, not settled | original PASS | hanging PASS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nominal | 40 | 0 | 23 | 0 | 17 | 0 | 23 | 23 |
| longer +X peg | 40 | 0 | 26 | 0 | 14 | 0 | 26 | 26 |
| shorter +X peg | 40 | 0 | 9 | 0 | 31 | 0 | 9 | 9 |
| raised +X peg | 37 | 3 | 20 | 0 | 17 | 0 | 20 | 20 |
| mug scale 1.05 | 39 | 1 | 20 | 2 | 17 | 0 | 20 | 22 |
| thicker pole | 38 | 2 | 21 | 0 | 17 | 0 | 21 | 21 |

No reliable trial was still in free fall at 15 s, so `not_hanging_not_settled` does not appear in this set. The category is implemented and covered by a unit test.

The only change from the original detector is the two scaled-mug trials below. Everywhere else the mug that was hanging had also settled, so the two predictions agree.

Excluded releases, all of which the detectors call `hanging_and_settled` but which are not used as evidence:

| trial | initial penetration |
| --- | --- |
| raised_x_peg/t034 | 7.2 mm |
| raised_x_peg/t035 | 11.2 mm |
| raised_x_peg/t036 | 12.2 mm |
| mug_scale_105/t037 | 5.4 mm |
| thicker_pole/t003 | 5.6 mm |
| thicker_pole/t006 | 4.5 mm |

### Comparison with the existing visual labels

Nominal labels: 23 SUCCESS, 17 FAILURE, none ambiguous. Both detectors:

| label \ prediction | PASS | FAIL |
| --- | --- | --- |
| SUCCESS | 23 | 0 |
| FAILURE | 0 | 17 |

Accuracy 1.00, precision 1.00, recall 1.00. False positives 0, false negatives 0. Every nominal hang had also settled, so separating the checks does not change this table.

Reviewed geometry labels: 29 frames (every reliable prediction flip from the first study, plus one hang and one fall that did not flip). The other 171 geometry trials have no independent label and are not in these rates.

Original detector on those 29:

| label \ prediction | PASS | FAIL |
| --- | --- | --- |
| SUCCESS | 8 | 2 |
| FAILURE | 0 | 19 |

Accuracy 0.931, precision 1.00, recall 0.80. False positives 0, false negatives 2.

Hanging check on the same 29:

| label \ prediction | PASS | FAIL |
| --- | --- | --- |
| SUCCESS | 10 | 0 |
| FAILURE | 0 | 19 |

Accuracy 1.00, precision 1.00, recall 1.00. False positives 0, false negatives 0.

That perfect hanging score is the two previously missed hangs moving from FAIL to PASS. It reuses the labels that exposed the problem. It does not show how the rule would do on new motion.

### The two larger-mug trials

`mug_scale_105/t008` and `mug_scale_105/t033` are the only `hanging_not_settled` outcomes.

| | t008 | t033 |
| --- | --- | --- |
| visual label | SUCCESS | SUCCESS |
| original detector | FAIL | FAIL |
| hanging | PASS | PASS |
| settling | NOT_SETTLED | NOT_SETTLED |
| mean height | 0.088 m | 0.094 m |
| mean linear speed | 0.032 m/s | 0.031 m/s |
| mean angular speed | 0.223 rad/s | 0.231 rad/s |
| handle–peg contact | 100% | 100% |
| floor contact | 0% | 0% |
| failed settling term | angular speed | angular speed |

The linear speed is under 0.05 m/s. The angular speed is about twice the 0.10 rad/s line. Handle contact never drops in the scoring window. The nominal copies of these two poses, at scale 1.0, are `hanging_and_settled` with angular speeds 0.019 and 0.005 rad/s. The extra mass and size left a visible swing at 15 s. Clips: `videos/07_larger_mug_still_swinging.mp4` and `videos/08_larger_mug_still_swinging.mp4`.

### Contact is not the same thing as a threaded hang

Handle–peg contact did not call any labeled failure a hang. The reviewed lean is `shorter_x_peg/t005`: the mug is off the floor (origin height 0.088 m, floor contact 0) and rests on the pole (pole contact 100%), but handle–peg contact is 0. Both detectors say FAIL, outcome `not_hanging_settled`, support mode `pole_without_handle`. It is the only reliable trial in the 240 with that support mode. Clip: `videos/09_pole_lean_without_handle.mp4`. The label from the earlier close-up is FAILURE, because the peg sits beside the handle rather than through it.

A different geometric test was checked and rejected as an outcome rule. `threaded` asks whether the peg centerline passes through the free handle opening. That is a useful description of the initial placement. At the end of a real hang the peg bears on the upper handle, so the centerline is no longer in the free opening. All 127 trials with a hanging PASS, including the original `t000` hang, have `final_threaded` false. Using that test as the success rule would have rejected every hang in this rerun.

Cup-on-peg contact, without a handle capsule, is recorded and is not part of the hanging decision. It was 0 on the nominal hangs.

## Representative clips

One camera for all of them: look-at `(0.10, 0, 0.24)` m, distance 1.55 m, azimuth 132°, elevation −22°. Each file is labeled with the trial id and the outcome. Playback is 15 frames/s from samples every 0.1 s, so a 15 s release lasts about 10 s.

| file | trial | outcome | what it shows |
| --- | --- | --- | --- |
| `videos/01_original_success.mp4` | t000 | hanging_and_settled | baseline hang on the +X peg |
| `videos/02_original_failure.mp4` | t001 | not_hanging_settled | baseline miss, mug on the floor |
| `videos/03_borderline_success.mp4` | t026 | hanging_and_settled | near the peg tip, still hangs |
| `videos/04_borderline_failure.mp4` | t029 | not_hanging_settled | just past the tip, on the floor |
| `videos/05_longer_peg_becomes_hang.mp4` | longer_x_peg/t029 | hanging_and_settled | the same pose hangs once the peg reaches it |
| `videos/06_shorter_peg_becomes_failure.mp4` | shorter_x_peg/t000 | not_hanging_settled | the baseline pose falls when the peg is shortened |
| `videos/07_larger_mug_still_swinging.mp4` | mug_scale_105/t008 | hanging_not_settled | hooked, still rotating |
| `videos/08_larger_mug_still_swinging.mp4` | mug_scale_105/t033 | hanging_not_settled | hooked, still rotating |
| `videos/09_pole_lean_without_handle.mp4` | shorter_x_peg/t005 | not_hanging_settled | supported by the pole, handle not on the peg |

## Limits and open questions

The visual labels are one review of rendered frames. Nominal outcomes were easy to separate, which is why both detectors score 40/40 there. The geometry score uses 29 reviewed frames, not all 200 runs.

The 0.10 rad/s settling line was not refit. Moving it, or extending the run past 15 s, needs a new set of trials that was not used to choose the rule. In particular, this set contains only two hooked-but-moving mugs, both on the scaled mug, and no mug that is still falling at the scoring window.

Open questions:

- Should the task count a hooked mug that is still swinging as success, or only a settled hang?
- How long does the scaled mug take to fall below 0.10 rad/s, and does it stay on the peg?
- Will handle–peg contact false-positive a mug whose handle only brushes the peg from the outside? That case is not in the labeled set. The pole lean is, and it is rejected because the handle never meets the peg.
- A second reviewer on the saved frames, and a held-out set with a small initial spin, would be the next measurement. Those trials should be scored before any threshold changes.
