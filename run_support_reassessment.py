#!/usr/bin/env python3
"""Stage 2: replay saved scenes with the provisional support-aware detector.

    .venv/bin/python run_support_reassessment.py measure   # every saved scene, resumable
    .venv/bin/python run_support_reassessment.py join      # paired tables per experiment

Original result directories are read only. The original detector outcome is
recomputed on replay and compared with the stored value to confirm fidelity.
The measurement stage skips scenes with existing measurement files.
"""
from __future__ import annotations

import os
os.environ.setdefault('MUJOCO_GL', 'osmesa')

import csv
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / 'results'
OUT = RES / 'support_reassessment_v1'
MEAS = OUT / 'measurements'
TAU = json.loads((RES / 'support_detector_v1' / 'frozen_detector.json').read_text())['tau']

EXPERIMENTS = {
    'exp1': RES / 'part_relevance_v1' / 'scenes',
    'exp2': RES / 'part_relevance_v2' / 'scenes',
    'exp3': RES / 'part_relevance_v3' / 'scenes',
    'density': RES / 'chamfer_density_v1' / 'scenes',
}


def scene_jobs() -> list[tuple[str, str]]:
    jobs = []
    for exp, folder in EXPERIMENTS.items():
        for path in sorted(folder.glob('*.xml')):
            jobs.append((exp, str(path)))
    with (RES / 'v2' / 'all_trials.csv').open() as handle:
        for row in csv.DictReader(handle):
            path = Path(row['scene'])
            path = path if path.is_absolute() else ROOT / path
            jobs.append(('v2', str(path)))
    unique = {}
    for exp, path in jobs:
        unique.setdefault((exp, path), None)
    return list(unique)


def _key(exp: str, path: str) -> Path:
    rel = Path(path).resolve().relative_to(ROOT)
    return MEAS / exp / (str(rel).replace('/', '__') + '.json')


def _measure(job):
    from mugrack.detector import simulate
    from mugrack.support import measure
    exp, path = job
    target = _key(exp, path)
    if target.exists():
        return 0
    original = simulate(path, 15.0)
    support = measure(path, 15.0)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({
        'scene': str(Path(path).resolve().relative_to(ROOT)),
        'initial_min_dist_m': original['initial_min_dist'],
        'orig_hanging': bool(original['hanging_success']),
        'orig_settled': bool(original['settled']),
        'orig_outcome': original['outcome'],
        'mean_height': original['mean_height'],
        'peg_frac': original['peg_frac'],
        'floor_frac': original['floor_frac'],
        **{k: v for k, v in support.items() if k != 'final_pos'},
    }))
    return 1


def measure_all():
    jobs = [job for job in scene_jobs() if not _key(*job).exists()]
    print(f'{len(jobs)} scenes to measure', flush=True)
    with Pool(10) as pool:
        for index, _ in enumerate(pool.imap_unordered(_measure, jobs, chunksize=4), 1):
            if index % 200 == 0 or index == len(jobs):
                print(f'measured {index}/{len(jobs)}', flush=True)


def load(exp: str, path) -> dict:
    return json.loads(_key(exp, str(path)).read_text())


def revised(m: dict) -> bool:
    from run_support_detector import support_detector
    return support_detector(m, TAU)


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    if command == 'measure':
        measure_all()
    elif command == 'join':
        from reassessment_join import join_all
        join_all()
    else:
        raise SystemExit('usage: run_support_reassessment.py measure|join')
