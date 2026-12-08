#!/usr/bin/env python3
"""Generate seeded placements, simulate them, and write review media.

Predictions are written to trials.csv. manual_labels.csv is created blank and
is not filled from those predictions.
The script allows rendering and video generation to be skipped independently.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'osmesa')

from mugrack.batch import run_nominal
from mugrack.trials import SEED, SIM_SECONDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/nominal'))
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--seconds', type=float, default=SIM_SECONDS)
    parser.add_argument('--regenerate', action='store_true', help='replace configs.json and scene files')
    parser.add_argument('--skip-render', action='store_true')
    parser.add_argument('--skip-video', action='store_true')
    args = parser.parse_args()
    rows = run_nominal(
        args.out,
        seed=args.seed,
        seconds=args.seconds,
        regenerate=args.regenerate,
        render=not args.skip_render,
        with_video=not args.skip_video,
    )
    print(f'wrote {len(rows)} trials to {args.out / "trials.csv"}')
    print(f'label template: {args.out / "manual_labels.csv"}')


if __name__ == '__main__':
    main()
