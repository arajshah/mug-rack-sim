#!/usr/bin/env python3
"""Test gravity-only mug/rack placement using MuJoCo physics.

Run with: python evaluate.py mug_on_rack.xml --seconds 15

The printed criterion is the provisional detector. Batch trials, independent
labels, and geometry variants are run with run_evaluation.py, compute_metrics.py,
and run_geometry.py.
The default evaluation runs mug_on_rack.xml for four seconds.
Pass --seconds to change how long the simulation runs.
The scene file is given as a positional argument.
The command-line entry point passes the scene path and simulation duration to mugrack.detector.run.
"""
import argparse
from pathlib import Path

from mugrack.detector import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scene', type=Path, nargs='?', default=Path('mug_on_rack.xml'))
    parser.add_argument('--seconds', type=float, default=4.0)
    args = parser.parse_args()
    run(args.scene, args.seconds)
