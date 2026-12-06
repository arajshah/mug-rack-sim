#!/usr/bin/env python3
"""Resimulate the saved 40 poses and five geometry variants.

Writes results/v2/. Does not modify results/nominal, results/geometry, or the
manual label files.
The resimulation writes its results under results/v2.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'osmesa')

from mugrack.trials import SIM_SECONDS
from mugrack.v2_eval import run_v2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs', type=Path, default=Path('results/nominal/configs.json'))
    parser.add_argument('--out', type=Path, default=Path('results/v2'))
    parser.add_argument('--seconds', type=float, default=SIM_SECONDS)
    parser.add_argument('--skip-video', action='store_true')
    args = parser.parse_args()
    run_v2(args.configs, args.out, seconds=args.seconds, render=not args.skip_video)
    print(f'wrote {args.out / "comparison.md"}')


if __name__ == '__main__':
    main()