# Mug/Rack MuJoCo Starter

MuJoCo scene for a mug hanging on a rack. Visual meshes come from the supplied OBJ files. Collision geometry is a cup cylinder plus four handle capsules, and a base, pole, and four peg capsules. A mesh collider would use the convex hull and close the handle hole. The handle opening is preserved by using separate capsule colliders.

The two baseline scenes are left as originally generated:

- `mug_on_rack.xml` places the handle over the +X peg.
- `mug_miss.xml` places the mug clear of the rack so it falls.

`python build_scene.py` rewrites the visual meshes and those two scene files. Importing the module does not.

## Viewer

From this directory, with the existing virtualenv:

```bash
source .venv/bin/activate
python build_scene.py
python -m mujoco.studio.viewer --model=mug_on_rack.xml --gfx=web
```

Open the forwarded viewer and start playback. `mug_miss.xml` is the control that should fall.

## Single-scene check

The printed hanging check is provisional. Its thresholds live in `mugrack/detector.py` and were not fit on the trial set below. The checked protocol is 15 seconds; the script default is still 4 seconds so older commands stay the same.

```bash
python evaluate.py mug_on_rack.xml --seconds 15
python evaluate.py mug_miss.xml --seconds 15
```

At 15 seconds the on-rack scene passes and the miss fails.

## Batch evaluation

Headless review renders need OSMesa. Set this before Python starts:

```bash
export MUJOCO_GL=osmesa
```

Generate 40 seeded placements, simulate each for 15 seconds, and write review frames plus six videos:

```bash
python run_evaluation.py --out results/nominal
```

Seed `20261117` and the poses are stored in `results/nominal/configs.json`. Re-running does not regenerate those files and does not overwrite `manual_labels.csv`. Pass `--regenerate` only when you intend to replace the set.

`results/nominal/trials.csv` holds initial conditions, final pose, speeds, contact fractions, and the detector prediction (`PASS` or `FAIL`). Predictions are not ground truth.

Review images are four panels at 0, 2, 8, and 15 seconds, in that order, with no prediction stamped on them:

```text
results/nominal/review/t000.png
results/nominal/videos/t000.mp4
```

Replay one saved trace:

```bash
python replay_trial.py --results results/nominal --trial t000 --video
```

`--viewer` plays the trace in the MuJoCo viewer when a display is available.

## Independent labels

Labels are `SUCCESS`, `FAILURE`, or `AMBIGUOUS`. Blank labels stay blank. The labeling command has no option to copy predictions.

```bash
python label_trials.py status --results results/nominal
python label_trials.py set t000 SUCCESS \
  --results results/nominal \
  --reviewer "your name" \
  --notes "hanging on the peg, off the floor" \
  --evidence results/nominal/review/t000.png
python compute_metrics.py --results results/nominal
```

`compute_metrics.py` scores only rows with `SUCCESS` or `FAILURE`. Ambiguous and unlabeled rows are counted and then excluded. If none of the rows are labeled, it exits with status 2 and does not report accuracy.

The labels currently in `results/nominal/manual_labels.csv` are one review of the offscreen frames. Replace any you disagree with and rerun `compute_metrics.py`.

## Geometry variants

Same 40 poses, same detector, five collider edits that stay convex:

- longer +X peg (tip at x=0.19 m)
- shorter +X peg (tip at x=0.10 m)
- +X peg raised by 1.5 cm
- mug scale 1.05, including inertia
- pole radius 5.0 cm instead of 3.75 cm

```bash
python run_geometry.py --out results/geometry
python compute_metrics.py \
  --predictions results/geometry/all_trials.csv \
  --labels results/geometry/manual_labels.csv \
  --report results/geometry/accuracy_report.md
```

Trials that start more than 4 mm interpenetrated are marked unreliable and are not counted as prediction flips. Concave OBJ collision was not run; MuJoCo would collide the convex hull. See `results/geometry/not_implemented.json`.

Variant review images are only the prediction flips plus one hanging control and one falling control per variant. The accuracy file uses those labeled frames only.

## Hanging versus settling

`evaluate.py` still prints the original combined check. The split is in `mugrack/detector.py`:

- Hanging uses height, handle–peg contact, and floor contact. Velocity is not an input.
- Settling uses the same 0.05 m/s and 0.10 rad/s limits on the same final 0.6 s.

The four outcomes are `hanging_and_settled`, `hanging_not_settled`, `not_hanging_settled`, and `not_hanging_not_settled`.

This rerun uses the saved poses, seed, and 15-second duration. It writes `results/v2/` and does not replace the earlier CSVs or labels.

```bash
export MUJOCO_GL=osmesa
python run_v2.py --out results/v2
```

`results/v2/all_trials.csv` has the original prediction, the hanging prediction, the settling prediction, and the outcome. `results/v2/comparison.md` scores both detectors on the existing visual labels only. `results/v2/FINDINGS.md` is the write-up. Representative clips are in `results/v2/videos/`.

## Part-relationship diagnostic

`results/part_relevance_v1/` asks whether demonstration-reconstruction accuracy picks the part relations that still hang after the rack changes. It uses the existing hanging check and does not retune it. The upstream `shape_warping` repository is not modified.

```bash
python -m unittest tests.test_part_relevance
python run_part_relevance.py
```

`results/part_relevance_v2/` scores the same subsets by whether one verified placement predicts another. Held-out racks are simulated only after that selection is written. Thresholds are unchanged.

```bash
python -m unittest tests.test_part_relevance_v2
python run_part_relevance_v2.py
```

## Tests

```bash
python -m unittest tests.test_evaluation
```

## Layout

- `mugrack/detector.py` — original combined check, plus separate hanging and settling
- `mugrack/v2_eval.py` — rerun of the saved trials into `results/v2/`
- `mugrack/trials.py` — seeded placements
- `mugrack/scene.py` — scene XML, including geometry edits
- `mugrack/labels.py`, `mugrack/metrics.py` — labels and scores
- `mugrack/render.py` — review frames and mp4s
- `mugrack/geometry.py` — the five variants
- `results/FINDINGS.md` — what the labeled runs showed
