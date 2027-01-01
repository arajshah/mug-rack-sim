#!/usr/bin/env python3
"""Replay one saved trial from its scene file and qpos trace.

Headless machines can write an mp4 with --video. --viewer launches the MuJoCo
viewer when a display is available.
The script looks up the requested trial ID in the results CSV to locate its saved files.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'osmesa')

import numpy as np

from mugrack.batch import read_rows
from mugrack.scene import resolve_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results/nominal'))
    parser.add_argument('--trial', required=True)
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--viewer', action='store_true')
    args = parser.parse_args()
    rows = read_rows(args.results / 'trials.csv')
    match = [row for row in rows if row['trial_id'] == args.trial]
    if not match:
        print(f'no trial {args.trial} in {args.results / "trials.csv"}', file=sys.stderr)
        return 2
    row = match[0]
    scene = resolve_scene(row['scene'])
    trajectory = resolve_scene(row['trajectory'])
    print(f"scene: {scene}")
    print(f"trajectory: {trajectory}")
    if row.get('review_image'):
        print(f"review image: {resolve_scene(row['review_image'])}")
    if args.video:
        from mugrack.render import render_video
        out = args.results / 'videos' / f'{args.trial}.mp4'
        render_video(scene, trajectory, out)
        print(f'wrote {out}')
    if args.viewer:
        import mujoco
        try:
            import mujoco.viewer
        except Exception as exc:
            print(f'viewer import failed: {exc}', file=sys.stderr)
            return 2
        model = mujoco.MjModel.from_xml_path(str(scene))
        data = mujoco.MjData(model)
        with np.load(trajectory) as blob:
            frames = np.asarray(blob['qpos'])
        index = {'i': 0}

        def step(_viewer):
            data.qpos[:] = 0
            data.qvel[:] = 0
            data.qpos[: frames.shape[1]] = frames[index['i'] % len(frames)]
            # Recompute derived state from the recorded pose without integrating dynamics.
            mujoco.mj_forward(model, data)
            index['i'] += 1

        print('Playing the recorded qpos trace. Close the window to stop.')
        mujoco.viewer.launch(model, data, step)
    if not args.video and not args.viewer:
        print('Pass --video to write an mp4, or --viewer on a machine with a display.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
