#!/usr/bin/env python3
"""Stage 3: why the upstream objective switches and Kabsch averages.

The 1D model is exact for two point masses. The mug landscapes evaluate the
one-sided nearest-neighbour cost on the saved samples, with the rigid pose
restricted to the line between the HP and CP translations. That is the
objective surface, not an optimizer trajectory.
The script writes the one-dimensional model and Chamfer cost landscapes to model.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mugrack.alignment_objectives import one_sided_chamfer
from mugrack.part_relevance import apply_transform

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'chamfer_mechanism_v1'
SAMPLES = ROOT / 'results' / 'chamfer_density_v1' / 'samples'


def l2_optimum(t_h, t_c, w_h, w_c):
    return (w_h * t_h + w_c * t_c) / (w_h + w_c)


def l1_optima(t_h, t_c, w_h, w_c):
    """The set of minimizers of w_h|t-t_h| + w_c|t-t_c| on the line."""
    if w_h > w_c + 1e-12:
        return (t_h, t_h)
    if w_c > w_h + 1e-12:
        return (t_c, t_c)
    low, high = sorted((t_h, t_c))
    return (low, high)


def landscape(sample_path: Path, alphas=None) -> dict:
    blob = np.load(sample_path)
    cup, handle = blob['cup'], blob['handle']
    t_hp, t_cp = blob['t_hp'], blob['t_cp']
    # Both targets are nearly pure translations on the chosen conflicts.
    trans_h, trans_c = t_hp[:3, 3], t_cp[:3, 3]
    rot = t_hp[:3, :3]
    constraint = np.vstack([apply_transform(cup, t_cp), apply_transform(handle, t_hp)])
    parts_obs = np.array([0] * len(cup) + [1] * len(handle))
    parts_con = parts_obs.copy()
    alphas = np.linspace(0, 1, 21) if alphas is None else alphas
    rows = []
    for alpha in alphas:
        trans = (1 - alpha) * trans_h + alpha * trans_c
        moved_cup = cup @ rot.T + trans
        moved_handle = handle @ rot.T + trans
        moved = np.vstack([moved_cup, moved_handle])
        rows.append({
            'alpha': float(alpha),
            'unsquared_pooled': one_sided_chamfer(moved, constraint, squared=False),
            'squared_pooled': one_sided_chamfer(moved, constraint, squared=True),
            'unsquared_part_restricted': one_sided_chamfer(
                moved, constraint, squared=False, part_ids_source=parts_obs, part_ids_target=parts_con),
            'squared_part_restricted': one_sided_chamfer(
                moved, constraint, squared=True, part_ids_source=parts_obs, part_ids_target=parts_con),
        })
    summary = {'sample': sample_path.stem}
    for key in ('unsquared_pooled', 'squared_pooled', 'unsquared_part_restricted', 'squared_part_restricted'):
        values = np.array([row[key] for row in rows])
        summary[key + '_argmin_alpha'] = float(alphas[int(np.argmin(values))])
        summary[key + '_at_0'] = float(values[0])
        summary[key + '_at_1'] = float(values[-1])
        summary[key + '_min'] = float(values.min())
    summary['curve'] = rows
    return summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = []
    for w_h, w_c in ((1, 1), (4, 1), (1, 4), (20, 1), (1, 20)):
        model.append({
            'w_handle': w_h, 'w_cup': w_c,
            'l2': l2_optimum(0.0, 1.0, w_h, w_c),
            'l1_interval': l1_optima(0.0, 1.0, w_h, w_c),
        })
    names = [
        'conflict_handle_dz_+0.025__duplicate__c1h5__s0',
        'conflict_handle_dz_+0.025__duplicate__c1h1__s0',
        'conflict_handle_dz_+0.025__duplicate__c5h1__s0',
        'conflict_low_handle_high_cup__duplicate__c1h1__s0',
        'conflict_cup_radius_0.082__duplicate__c1h1__s0',
    ]
    landscapes = [landscape(SAMPLES / f'{name}.npz') for name in names]
    (OUT / 'model.json').write_text(json.dumps({'one_d': model, 'landscapes': landscapes}, indent=1) + '\n')
    for row in landscapes:
        print(row['sample'])
        for key in ('unsquared_pooled', 'squared_pooled', 'unsquared_part_restricted', 'squared_part_restricted'):
            print(f"  {key:28} argmin {row[key + '_argmin_alpha']:.2f}  "
                  f"L(HP) {row[key + '_at_0']:.5f} L(CP) {row[key + '_at_1']:.5f}")


if __name__ == '__main__':
    main()
