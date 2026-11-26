"""Join replayed measurements with each earlier experiment's stored rows (Stage 2)."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from run_support_reassessment import OUT, RES, ROOT, TAU, load, revised

AMBIGUOUS_BAND = 0.1


def _rows(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def _truth(value) -> bool:
    return str(value).strip().lower() in ('true', 'pass', '1')


def _tag(subset: str) -> str:
    return subset.replace('+', '_')


def _record(exp, item, role, stored_hang, stored_adm, m, extra=None, stored_is_admissible=False) -> dict:
    """Experiments 1 and 2 stored 'hanging' as hanging and within the 4 mm tolerance."""
    pen = m['initial_min_dist_m']
    within = pen is None or pen >= -0.004
    rev = revised(m)
    replay_stored_quantity = (m['orig_hanging'] and within) if stored_is_admissible else m['orig_hanging']
    row = {
        'experiment': exp, 'item': item, 'role': role,
        'stored_original_hanging': stored_hang,
        'stored_hanging_definition': 'hanging and within tolerance' if stored_is_admissible else 'hanging',
        'replay_original_hanging': m['orig_hanging'],
        'replay_matches_stored': None if stored_hang is None else (stored_hang == replay_stored_quantity),
        'revised_hanging': rev,
        'within_penetration_tolerance': within,
        'settled': m['orig_settled'],
        'stored_admissible': stored_adm,
        'original_admissible': m['orig_hanging'] and within,
        'revised_admissible': rev and within,
        'changed': m['orig_hanging'] != rev,
        'initial_min_dist_m': pen,
        'mean_height': m['mean_height'],
        'share_handle_peg': m['share_handle_peg'],
        'share_base': m['share_base'],
        'share_pole': m['share_pole'],
        'share_floor': m['share_floor'],
        'share_cup_peg': m['share_cup_peg'],
        'cf_no_pegs_drop_m': m['cf_no_pegs_drop_m'],
        'cf_no_base_drop_m': m['cf_no_base_drop_m'],
        'scene': m['scene'],
    }
    row.update(extra or {})
    return row


def demo_validity(m: dict) -> str:
    pen = m['initial_min_dist_m']
    within = pen is None or pen >= -0.004
    if not (m['orig_hanging'] or revised(m)) or not within:
        return 'invalid'
    if not revised(m):
        return 'invalid'
    if abs(m['share_handle_peg'] - TAU) <= AMBIGUOUS_BAND or m['share_base'] > 0.05:
        return 'ambiguous'
    return 'valid'


def _first_passing(exp, folder: Path, prefix: str):
    """The search picked the first candidate that hung (original detector) inside tolerance."""
    candidates = sorted(folder.glob(f'{prefix}_*.xml'), key=lambda p: int(p.stem.rsplit('_', 1)[1]))
    for path in candidates:
        m = load(exp, path)
        pen = m['initial_min_dist_m']
        if m['orig_hanging'] and (pen is None or pen >= -0.004):
            return path, m
    return None, None


def join_v2():
    out = []
    labels = {}
    for name in ('nominal', 'geometry'):
        path = RES / name / 'manual_labels.csv'
        for row in _rows(path):
            labels[row['trial_id']] = row['label']
            labels[f"{name}/{row['trial_id']}"] = row['label']
    for row in _rows(RES / 'v2' / 'all_trials.csv'):
        scene = Path(row['scene'])
        scene = scene if scene.is_absolute() else ROOT / scene
        m = load('v2', scene)
        label = labels.get(row['trial_id']) or labels.get(row['trial_id'].split('/')[-1] if row['variant'] == 'nominal' else '')
        out.append(_record('v2', row['trial_id'], row['category'], _truth(row['hanging_prediction']), None, m, {
            'variant': row['variant'], 'manual_label': label or '',
        }))
    return out, []


def join_exp1():
    folder = RES / 'part_relevance_v1' / 'scenes'
    out, demos = [], []
    for row in _rows(RES / 'part_relevance_v1' / 'transfer_trials.csv'):
        if row['status'] != 'ok':
            continue
        m = load('exp1', folder / f"{row['geometry']}__{_tag(row['subset'])}.xml")
        out.append(_record('exp1', f"{row['geometry']}|{row['subset']}", row['role'] or 'subset',
                           _truth(row['hanging']), _truth(row['transfer_success']), m,
                           {'geometry': row['geometry'], 'family': row['family'], 'subset': row['subset']},
                           stored_is_admissible=True))
    m = load('exp1', folder / 'demonstration.xml')
    demos.append({'experiment': 'exp1', 'demo': 'D0', 'used_for': 'selection (reconstruction)', 'validity': demo_validity(m), **_brief(m)})
    for geometry in sorted({row['geometry'] for row in out}):
        path, m = _first_passing('exp1', folder, f'reference_{geometry}')
        if m is not None:
            demos.append({'experiment': 'exp1', 'demo': f'reference_{geometry}', 'used_for': 'feasibility reference',
                          'validity': demo_validity(m), **_brief(m)})
    return out, demos


def join_exp2():
    folder = RES / 'part_relevance_v2' / 'scenes'
    out, demos = [], []
    for row in _rows(RES / 'part_relevance_v2' / 'transfer_trials.csv'):
        if row['status'] != 'ok':
            continue
        path = folder / f"hold_{row['geometry']}__{_tag(row['subset'])}.xml"
        if not path.exists():
            continue
        m = load('exp2', path)
        out.append(_record('exp2', f"{row['geometry']}|{row['subset']}", 'heldout', _truth(row['hanging']),
                           _truth(row['transfer_success']), m,
                           {'geometry': row['geometry'], 'family': row['family'], 'subset': row['subset'],
                            'geometry_feasible': row['geometry_feasible'], 'strategies': row['strategies']},
                           stored_is_admissible=True))
    for name in ('D0', 'Dsame', 'D1', 'D2', 'D3'):
        path, m = _first_passing('exp2', folder, f'demo_search_{name}')
        demos.append({'experiment': 'exp2', 'demo': name, 'used_for': 'selection', 'validity': demo_validity(m) if m else 'missing',
                      **(_brief(m) if m else {})})
    for path in sorted(folder.glob('demo_search_hold_*_0.xml')):
        geometry = path.stem[len('demo_search_'):-2]
        found, m = _first_passing('exp2', folder, f'demo_search_{geometry}')
        demos.append({'experiment': 'exp2', 'demo': geometry, 'used_for': 'held-out feasibility reference',
                      'validity': demo_validity(m) if m else 'no_reference_found', **(_brief(m) if m else {})})
    return out, demos


def join_exp3():
    folder = RES / 'part_relevance_v3' / 'scenes'
    out, demos = [], []
    for row in _rows(RES / 'part_relevance_v3' / 'transfer_trials.csv'):
        mug = 'nominal' if row['mug'] == 'nominal_fixed_inertia' else row['mug']
        m = load('exp3', folder / f"trial_{mug}__{_tag(row['subset'])}.xml")
        out.append(_record('exp3', f"{row['mug']}|{row['subset']}", 'stage1', _truth(row['hanging']),
                           _truth(row['admissible_success']), m,
                           {'geometry': row['mug'], 'family': row['family'], 'subset': row['subset'],
                            'inertia_mode': row['inertia_mode']}))
    m = load('exp3', folder / 'trial_nominal__no_adaptation.xml')
    demos.append({'experiment': 'exp3', 'demo': 'D0', 'used_for': 'selection (all strategies)', 'validity': demo_validity(m), **_brief(m)})
    for demo, prefix, use in (
        ('Dhandle', 'ref_handle_dz_+0.025', 'selection (mug_only, mug_and_rack)'),
        ('Dcup', 'ref_cup_radius_0.082', 'selection (mug_only, mug_and_rack)'),
        ('Rpeg', 'ref_Rpeg', 'selection (rack_only, mug_and_rack)'),
    ):
        path, m = _first_passing('exp3', folder, prefix)
        demos.append({'experiment': 'exp3', 'demo': demo, 'used_for': use,
                      'validity': demo_validity(m) if m else 'missing', **(_brief(m) if m else {})})
    for path in sorted(folder.glob('ref_*_0.xml')):
        mug = path.stem[len('ref_'):-2]
        if mug == 'Rpeg':
            continue
        found, m = _first_passing('exp3', folder, f'ref_{mug}')
        demos.append({'experiment': 'exp3', 'demo': f'reference_{mug}', 'used_for': 'admissibility reference',
                      'validity': demo_validity(m) if m else 'no_reference_found', **(_brief(m) if m else {})})
    return out, demos


def join_density():
    folder = RES / 'chamfer_density_v1' / 'scenes'
    out = []
    for row in _rows(RES / 'chamfer_density_v1' / 'physical_results.csv'):
        m = load('density', folder / f"{row['pose_key']}.xml")
        out.append(_record('density', f"{row['objective']}|{row['sample_id']}", row['kind'], _truth(row['hanging']),
                           _truth(row['admissible_success']), m,
                           {'objective': row['objective'], 'condition': row['condition'], 'mode': row['mode'],
                            'ratio': row['ratio'], 'seed': row['seed']}))
    return out, []


def _brief(m: dict) -> dict:
    return {
        'scene': m['scene'], 'original_hanging': m['orig_hanging'], 'revised_hanging': revised(m),
        'initial_min_dist_m': m['initial_min_dist_m'], 'share_handle_peg': round(m['share_handle_peg'], 3),
        'share_base': round(m['share_base'], 3), 'share_pole': round(m['share_pole'], 3),
        'cf_no_pegs_drop_m': round(m['cf_no_pegs_drop_m'], 4), 'cf_no_base_drop_m': round(m['cf_no_base_drop_m'], 4),
    }


def _write(path: Path, rows: list[dict]):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _rate(rows, key):
    return f"{sum(1 for r in rows if r[key])}/{len(rows)}"


def join_all():
    summary = {}
    all_demos = []
    for exp, fn in (('v2', join_v2), ('exp1', join_exp1), ('exp2', join_exp2), ('exp3', join_exp3), ('density', join_density)):
        rows, demos = fn()
        all_demos += demos
        _write(OUT / f'paired_{exp}.csv', rows)
        fidelity = [r for r in rows if r['replay_matches_stored'] is not None]
        groups = defaultdict(list)
        for row in rows:
            group = row.get('subset') or row.get('objective') or row.get('variant') or row['role']
            groups[group].append(row)
        summary[exp] = {
            'n': len(rows),
            'replay_matches_stored': _rate(fidelity, 'replay_matches_stored'),
            'original_hanging': _rate(rows, 'replay_original_hanging'),
            'revised_hanging': _rate(rows, 'revised_hanging'),
            'original_admissible': _rate(rows, 'original_admissible'),
            'revised_admissible': _rate(rows, 'revised_admissible'),
            'changed_hang_to_not': sum(1 for r in rows if r['replay_original_hanging'] and not r['revised_hanging']),
            'changed_not_to_hang': sum(1 for r in rows if not r['replay_original_hanging'] and r['revised_hanging']),
            'by_group': {
                group: {
                    'n': len(items),
                    'original_admissible': _rate(items, 'original_admissible'),
                    'revised_admissible': _rate(items, 'revised_admissible'),
                    'original_hanging': _rate(items, 'replay_original_hanging'),
                    'revised_hanging': _rate(items, 'revised_hanging'),
                }
                for group, items in sorted(groups.items())
            },
        }
        print(exp, {k: v for k, v in summary[exp].items() if k != 'by_group'}, flush=True)
    _write(OUT / 'demonstrations.csv', all_demos)
    (OUT / 'reassessment_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    for demo in all_demos:
        if demo['validity'] != 'valid':
            print('DEMO', demo['experiment'], demo['demo'], demo['used_for'], demo['validity'],
                  {k: demo.get(k) for k in ('original_hanging', 'revised_hanging', 'share_handle_peg', 'share_base', 'initial_min_dist_m')})
