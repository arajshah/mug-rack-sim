#!/usr/bin/env python3
"""Re-simulate the saved nominal placements under a few geometry changes.
The script accepts configuration and trial file paths and a simulation duration.
Geometry variant results use results/geometry as the default output directory.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'osmesa')

from mugrack.geometry import run_variants
from mugrack.trials import SIM_SECONDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs', type=Path, default=Path('results/nominal/configs.json'))
    parser.add_argument('--nominal', type=Path, default=Path('results/nominal/trials.csv'))
    parser.add_argument('--out', type=Path, default=Path('results/geometry'))
    parser.add_argument('--seconds', type=float, default=SIM_SECONDS)
    args = parser.parse_args()
    run_variants(args.configs, args.nominal, args.out, seconds=args.seconds)
    print(f'wrote {args.out / "summary.md"}')


if __name__ == '__main__':
    main()
