#!/usr/bin/env python3
"""Stage 5: part-normalized and duplicate-robust Kabsch against the saved baseline.

Screening was geometric and fixed in advance: a method passes if, on the
conflicting duplicate samples, the standard deviation of its HP-to-CP fraction
across the five ratios is below half the baseline's. Physical success is
reported after that rule and is not used to choose it.

    .venv/bin/python run_density_v2.py

Reads the saved samples under results/chamfer_density_v1 and writes geometric_screen.json and alignment_results.csv under results/chamfer_density_v2.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from mugrack.alignment_objectives import kabsch_part_normalized, kabsch_unique
from mugrack.density import conditions, evaluation_sets, mug_by_name, pose_metrics
from run_chamfer_density import parse_id

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'results' / 'chamfer_density_v1'
OUT = ROOT / 'results' / 'chamfer_density_v2'
RATIOS = {'1:20', '1:2', '1:1', '2:1', '20:1'}
METHODS = {'part_normalized': kabsch_part_normalized, 'unique_points': kabsch_unique}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config = json.loads((SRC / 'sampling_configs.json').read_text())
    counts = {row['sample_id']: row for row in config['samples']}
    targets = {row['name']: row for row in config['conditions']}
    evals = {}
    rows = []
    for sample in config['samples']:
        meta = parse_id(sample['sample_id'])
        meta_ratio = f"{meta['cup_k']}:{meta['handle_k']}"
        if meta_ratio not in RATIOS or meta['seed'] not in (0, 1, 2):
            continue
        condition = meta['condition']
        mode = meta['mode']
        spec = targets[condition]
        blob = np.load(SRC / 'samples' / f"{sample['sample_id']}.npz")
        mug_name = next(item['mug'] for item in conditions() if item['name'] == condition)
        geom = mug_by_name(mug_name)
        evals.setdefault(condition, evaluation_sets(geom))
        base_id = sample['sample_id'].replace(f"c{meta_ratio.split(':')[0]}h{meta_ratio.split(':')[1]}", 'c1h1')
        for name, fn in METHODS.items():
            transform = fn(blob['cup'], blob['handle'], blob['t_cp'], blob['t_hp'])
            metrics = pose_metrics(transform, blob['t_hp'], blob['t_cp'], None, evals[condition])
            rows.append({
                'method': name, 'sample_id': sample['sample_id'], 'condition': condition,
                'kind': spec['kind'], 'mode': mode, 'ratio': meta_ratio, 'seed': sample['sample_id'].rsplit('s', 1)[1],
                'toward_cp_fraction': metrics['toward_cp_fraction'],
                'to_hp_translation_m': metrics['to_hp_translation_m'],
                'to_cp_translation_m': metrics['to_cp_translation_m'],
                'pred_x': transform[0, 3], 'pred_y': transform[1, 3], 'pred_z': transform[2, 3],
                'balanced_sample': base_id,
            })
    # Baseline from the saved Kabsch rows, same slice.
    base = [r for r in csv.DictReader((SRC / 'alignment_results.csv').open())
            if r['objective'] == 'kabsch_local' and r['ratio'] in RATIOS and r['seed'] in '012']
    def spread(items, method):
        vals = []
        for cond in ('conflict_handle_dz_+0.025', 'conflict_cup_radius_0.082', 'conflict_low_handle_high_cup'):
            for mode in ('duplicate',):
                group = [float(r['toward_cp_fraction']) for r in items
                         if r.get('method', method) == method and r['condition'] == cond and r['mode'] == mode
                         and r['toward_cp_fraction'] not in ('', None)]
                if group:
                    vals.append(float(np.std(group)))
        return float(np.mean(vals)) if vals else None
    kabsch_std = spread(base, 'kabsch_local')
    report = {'kabsch_duplicate_std': kabsch_std, 'screen_rule': 'mean std of toward_cp across ratios, duplicate conflicts; pass if < half of kabsch'}
    for method in METHODS:
        value = spread(rows, method)
        report[method] = {'std': value, 'passes_screen': value is not None and value < 0.5 * kabsch_std}
    (OUT / 'geometric_screen.json').write_text(json.dumps(report, indent=1) + '\n')
    with (OUT / 'alignment_results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
