#!/usr/bin/env python3
"""Stage 2 correction: replace invalid demonstrations, re-screen held-out geometry, re-select.

The original experiments are not modified. Predictions on held-out geometry
come from D0 interaction points and do not depend on the demonstration set, so
held-out outcomes are read from the replayed trials of each experiment.

Replacement search (fixed before any re-selection, independent of subset
performance): the mug's handle-opening centre is placed on the +x peg at
t = 0.55, 0.65, 0.75, 0.85, 0.95 with yaw 0, then the same t with yaw -10 and
+10 degrees. The first candidate that is support-aware hanging (frozen tau)
within the 4 mm tolerance is accepted. If none passes, the geometry is
recorded as 'no valid placement found', which is not a proof of infeasibility.
"""
from __future__ import annotations

import os
os.environ.setdefault('MUJOCO_GL', 'osmesa')

import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from mugrack.density import mug_by_name
from mugrack.detector import simulate
from mugrack.mug_geom import hole_center, nominal_mug
from mugrack.part_relevance import peg_endpoints, transform_from_pose
from mugrack.spatial import pose_through_local_point
from mugrack.support import measure
from run_support_detector import support_detector

ROOT = Path(__file__).resolve().parent
RES = ROOT / 'results'
OUT = RES / 'support_reassessment_v1' / 'corrected'
SCENES = OUT / 'scenes'
TAU = json.loads((RES / 'support_detector_v1' / 'frozen_detector.json').read_text())['tau']
T_GRID = (0.55, 0.65, 0.75, 0.85, 0.95)
YAWS = (0.0, -10.0, 10.0)


def candidates(geom, spec):
    hole = hole_center(geom)
    pegs = {'rack_peg_x_pos': peg_endpoints(spec)}
    for yaw in YAWS:
        for t in T_GRID:
            yield (t, yaw), pose_through_local_point('rack_peg_x_pos', t, hole[1], hole[2], yaw, 0.0, 0.0, pegs=pegs)


def _scene(path, geom, spec, position, quat):
    from run_part_relevance_v2 import _scene as rack_scene
    from run_part_relevance_v3 import _release  # noqa: F401  (same scene writer family)
    from mugrack.scene import write_scene
    if geom.is_nominal:
        return rack_scene(path, spec, position, quat)
    start, end = peg_endpoints(spec)
    return write_scene(path, position, quat, peg_endpoints={'rack_peg_x_pos': (start, end)},
                       pole_radius=float(spec.get('pole_radius', 0.0375)), show_collision=True, mug=geom.scene_dict())


def search(job):
    """Return the first passing candidate for (label, mug name, rack spec)."""
    label, mug_name, spec = job
    geom = mug_by_name(mug_name)
    SCENES.mkdir(parents=True, exist_ok=True)
    tried = []
    for index, ((t, yaw), (position, quat)) in enumerate(candidates(geom, spec)):
        path = SCENES / f'search_{label}_{index:02d}.xml'
        _scene(path, geom, spec, position, quat)
        result = simulate(path, 15.0)
        support = measure(path, 15.0, counterfactual=False)
        m = {'share_handle_peg': support['share_handle_peg'], 'peg_frac': result['peg_frac'],
             'floor_frac': result['floor_frac'], 'mean_height': result['mean_height']}
        pen = result['initial_min_dist']
        within = pen is None or pen >= -0.004
        ok = support_detector(m, TAU) and within and bool(np.all(np.isfinite(result['final_pos'])))
        tried.append({'t': t, 'yaw': yaw, 'original_hanging': bool(result['hanging_success']), 'support_hanging': support_detector(m, TAU),
                      'within_tolerance': within, 'share_handle_peg': support['share_handle_peg'], 'share_base': support['share_base']})
        if ok:
            return label, {'found': True, 't': t, 'yaw': yaw, 'position': [float(v) for v in position],
                           'quat': [float(v) for v in quat], 'scene': str(path.relative_to(ROOT)), 'tried': tried}
    return label, {'found': False, 'tried': tried}


def _parse_pose(path: Path):
    import re
    text = Path(path).read_text()
    found = re.search(r'<body name="mug" pos="([^"]+)"(?: quat="([^"]+)")?', text)
    position = np.array([float(v) for v in found.group(1).split()])
    quat = np.array([float(v) for v in found.group(2).split()]) if found.group(2) else np.array([1.0, 0.0, 0.0, 0.0])
    return position, quat


def screening_jobs():
    from mugrack.mug_geom import HELDOUT_MUGS, geometry_catalog as mug_catalog
    from mugrack.part_relevance_multi import heldout_catalog
    jobs = []
    for spec in json.loads((RES / 'part_relevance_v1' / 'geometry_configs.json').read_text()):
        spec = spec.get('spec', spec)
        jobs.append((f"exp1__{spec['name']}", 'nominal', spec))
    for spec in heldout_catalog():
        jobs.append((f"exp2__{spec['name']}", 'nominal', spec))
    for geom in mug_catalog():
        if 'fixed_inertia' in geom.name:
            continue
        jobs.append((f'exp3__{geom.name}', geom.name, _nominal_rack()))
    jobs.append(('exp2_demo__D2', 'nominal', {**_nominal_rack(), 'name': 'D2', 'peg_dz': -0.018}))
    jobs.append(('exp3_demo__Dhandle', 'handle_dz_+0.025', _nominal_rack()))
    return jobs


def _nominal_rack():
    from mugrack.part_relevance import nominal_spec
    return nominal_spec()


def screen():
    target = OUT / 'screening.json'
    done = json.loads(target.read_text()) if target.exists() else {}
    todo = [job for job in screening_jobs() if job[0] not in done]
    with Pool(10) as pool:
        for label, result in pool.imap_unordered(search, todo):
            done[label] = result
    target.write_text(json.dumps(done, indent=1) + '\n')
    found = sum(1 for v in done.values() if v['found'])
    print(f'screened {len(done)}; valid placement found for {found}', flush=True)
    return done


def _rows(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def _paired(exp):
    return {row['item']: row for row in _rows(RES / 'support_reassessment_v1' / f'paired_{exp}.csv')}


def _truth(value):
    return str(value) == 'True'


def correct_exp2(screening):
    import run_part_relevance_v2 as v2
    from mugrack.part_relevance import extract_interactions, sample_child_parts, sample_parent_parts
    child = sample_child_parts()
    demos = {}
    for record in json.loads((RES / 'part_relevance_v2' / 'demonstration_configs.json').read_text()):
        spec = {**record['spec'], 'name': record['name']}
        position, quat = np.asarray(record['position']), np.asarray(record['quat'])
        source = 'original'
        if record['name'] == 'D2':
            replacement = screening['exp2_demo__D2']
            position, quat = np.asarray(replacement['position']), np.asarray(replacement['quat'])
            source = f"replacement t={replacement['t']} yaw={replacement['yaw']}"
        transform = transform_from_pose(position, quat)
        demos[record['name']] = {
            'name': record['name'], 'spec': spec, 'child': child, 'transform': transform, 'source': source,
            'interactions': extract_interactions(child, sample_parent_parts(spec), transform),
        }
    groups = {
        'single_D0': ['D0'], 'two_identical': ['D0', 'Dsame'], 'two_peg': ['D0', 'D1'],
        'three_diverse': ['D0', 'D1', 'D2'], 'four_diverse': ['D0', 'D1', 'D2', 'D3'],
        'two_peg_D0_D2': ['D0', 'D2'], 'two_peg_D1_D2': ['D1', 'D2'], 'two_trunk_D0_D3': ['D0', 'D3'],
        'three_without_D0': ['D1', 'D2', 'D3'],
    }
    selection = []
    deployed = {}
    for name, members in groups.items():
        ranked = v2._self_rows(demos['D0']) if name == 'single_D0' else v2._cross_rows(demos, members)[0]
        for row in ranked:
            selection.append({
                'strategy': name, 'demonstrations': ','.join(members), 'subset': row['subset'], 'status': row['status'],
                'translation_m': row.get('mean_translation_m', row.get('translation_m')),
                'rotation_deg': row.get('mean_rotation_deg', row.get('rotation_deg')),
                'rank': row['rank'], 'selected': row['selected'], 'tied_with_best': row['tied_with_best'],
            })
        deployed[name] = next(r['subset'] for r in selection if r['strategy'] == name and r['selected'])
    original = json.loads((RES / 'part_relevance_v2' / 'deployed_subsets.json').read_text())
    paired = _paired('exp2')
    stored = _rows(RES / 'part_relevance_v2' / 'transfer_trials.csv')
    geometries = sorted({r['geometry'] for r in stored})
    results = []
    for strategy in groups:
        for label, subset in (('original_selection', original[strategy]), ('corrected_selection', deployed[strategy])):
            for geometry in geometries:
                item = paired.get(f'{geometry}|{subset}')
                feasible_orig = _truth(next(r['geometry_feasible'] for r in stored if r['geometry'] == geometry))
                feasible_rev = screening[f'exp2__{geometry}']['found']
                results.append({
                    'experiment': 'exp2', 'strategy': strategy, 'selection': label, 'subset': subset, 'geometry': geometry,
                    'feasible_original': feasible_orig, 'feasible_revised': feasible_rev,
                    'original_success': bool(item and _truth(item['original_admissible']) and feasible_orig),
                    'revised_success': bool(item and _truth(item['revised_admissible']) and feasible_rev),
                    'revised_success_on_original_pool': bool(item and _truth(item['revised_admissible']) and feasible_orig),
                })
    return {'demos': {k: v['source'] for k, v in demos.items()}, 'original': original, 'corrected': deployed,
            'selection': selection, 'heldout': results}


def correct_exp3(screening):
    import run_part_relevance_v3 as v3
    from mugrack.mug_geom import HELDOUT_MUGS, sample_mug_parts
    from mugrack.part_relevance import DEMO_POS, DEMO_QUAT, extract_interactions, sample_parent_parts
    rack = _nominal_rack()
    raised = {**rack, 'name': 'Rpeg', 'peg_dz': 0.025}
    scenes = RES / 'part_relevance_v3' / 'scenes'

    def demo(geom_name, rack_spec, position, quat, source):
        geom = mug_by_name(geom_name)
        transform = transform_from_pose(position, quat)
        return {'geom': geom, 'rack': rack_spec, 'transform': transform, 'source': source,
                'interactions': extract_interactions(sample_mug_parts(geom), sample_parent_parts(rack_spec), transform)}

    replacement = screening['exp3_demo__Dhandle']
    demos = {
        'D0': demo('nominal', rack, DEMO_POS, DEMO_QUAT, 'original'),
        'Dhandle': demo('handle_dz_+0.025', rack, np.asarray(replacement['position']), np.asarray(replacement['quat']),
                        f"replacement t={replacement['t']} yaw={replacement['yaw']}"),
        'Dcup': demo('cup_radius_0.082', rack, *_parse_pose(scenes / 'ref_cup_radius_0.082_0.xml'), 'original'),
        'Rpeg': demo('nominal', raised, *_parse_pose(next(p for p in sorted(scenes.glob('ref_Rpeg_*.xml')))), 'original'),
    }
    selection_rows, _detail, chosen = v3._select(demos)
    original = json.loads((RES / 'part_relevance_v3' / 'selected_subsets.json').read_text())
    paired = _paired('exp3')
    results = []
    for strategy in original:
        for label, subset in (('original_selection', original[strategy]), ('corrected_selection', chosen[strategy])):
            for mug in HELDOUT_MUGS:
                item = paired[f'{mug}|{subset}']
                feasible_rev = screening[f'exp3__{mug}']['found']
                results.append({
                    'experiment': 'exp3', 'strategy': strategy, 'selection': label, 'subset': subset, 'geometry': mug,
                    'feasible_original': True, 'feasible_revised': feasible_rev,
                    'original_success': _truth(item['original_admissible']),
                    'revised_success': _truth(item['revised_admissible']) and feasible_rev,
                    'revised_success_on_original_pool': _truth(item['revised_admissible']),
                })
    for row in selection_rows:
        row.pop('transform', None)
    return {'demos': {k: v['source'] for k, v in demos.items()}, 'original': original, 'corrected': chosen,
            'selection': selection_rows, 'heldout': results}


def _write(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    screening = screen()
    summary = {}
    for exp, fn in (('exp2', correct_exp2), ('exp3', correct_exp3)):
        result = fn(screening)
        _write(OUT / f'{exp}_selection.csv', result['selection'])
        _write(OUT / f'{exp}_heldout.csv', result['heldout'])
        table = {}
        for row in result['heldout']:
            key = (row['strategy'], row['selection'], row['subset'])
            entry = table.setdefault(key, {'orig': 0, 'rev': 0, 'rev_origpool': 0, 'n_orig': 0, 'n_rev': 0, 'n': 0})
            entry['n'] += 1
            entry['n_orig'] += row['feasible_original']
            entry['n_rev'] += row['feasible_revised']
            entry['orig'] += row['original_success']
            entry['rev'] += row['revised_success']
            entry['rev_origpool'] += row['revised_success_on_original_pool']
        summary[exp] = {
            'demonstrations': result['demos'],
            'original_deployed': result['original'],
            'corrected_deployed': result['corrected'],
            'heldout': {f'{s}|{sel}|{sub}': v for (s, sel, sub), v in table.items()},
        }
        print(exp, 'deployed original', result['original'], '\n   corrected', result['corrected'], flush=True)
        for (s, sel, sub), v in table.items():
            print(f"   {s:18} {sel:20} {sub:30} orig {v['orig']}/{v['n_orig']}  revised-on-orig-pool {v['rev_origpool']}/{v['n_orig']}  revised {v['rev']}/{v['n_rev']}")
    (OUT / 'corrected_summary.json').write_text(json.dumps(summary, indent=1) + '\n')


if __name__ == '__main__':
    main()
