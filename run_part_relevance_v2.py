#!/usr/bin/env python3
"""Cross-demonstration relationship scores, then a held-out rack sweep.

Selection is finished and written before any held-out release. Detector
thresholds are unchanged. Experiment 1 outputs are not modified.
"""
from __future__ import annotations

import csv
import json
import struct
import zlib
from itertools import permutations
from pathlib import Path

import numpy as np

from mugrack.detector import simulate
from mugrack.part_relevance import (
    DEMO_POS,
    DEMO_QUAT,
    MAX_PENETRATION_M,
    align_subset,
    extract_interactions,
    mat_to_quat,
    nominal_spec,
    peg_endpoints,
    rank_reconstructions,
    sample_child_parts,
    sample_parent_parts,
    subset_name,
    subsets,
    transform_from_pose,
)
from mugrack.part_relevance_multi import aggregate_pairs, heldout_catalog, pair_alignment, rank_scores
from mugrack.scene import write_scene
from mugrack.spatial import pose_through_local_point

OUT = Path('results/part_relevance_v2')
SECONDS = 15.0


def _scene(path, spec, position, quat):
    start, end = peg_endpoints(spec)
    path = write_scene(
        path, position, quat,
        peg_endpoints={'rack_peg_x_pos': (start, end)},
        pole_radius=float(spec['pole_radius']),
        show_collision=True,
    )
    if spec.get('bulge_radius'):
        radius = float(spec['bulge_radius'])
        extra = (
            f'      <geom name="rack_trunk_bulge" type="cylinder" pos="0 0 0.22" '
            f'size="{radius:.6g} 0.035" rgba="0.45 0.45 0.45 0.45" friction="1.5 0.005 0.0001"/>\n'
        )
        text = path.read_text()
        needle = '      <geom name="rack_pole"'
        path.write_text(text.replace(needle, extra + needle, 1))
    return path


def _release(path, spec, position, quat):
    _scene(path, spec, position, quat)
    result = simulate(path, SECONDS)
    penetration = result['initial_min_dist']
    finite = bool(np.all(np.isfinite(result['final_pos'])))
    excessive = (penetration is not None and penetration < MAX_PENETRATION_M) or not finite
    return result, excessive


def _search_pose(spec, candidates):
    scene_dir = OUT / 'scenes'
    scene_dir.mkdir(parents=True, exist_ok=True)
    for index, (position, quat) in enumerate(candidates):
        result, excessive = _release(scene_dir / f"demo_search_{spec['name']}_{index}.xml", spec, position, quat)
        if result['hanging_success'] and not excessive:
            return np.asarray(position, float), np.asarray(quat, float), result
    return None


def _baseline_candidates():
    return [(DEMO_POS, DEMO_QUAT)]


def _peg_candidates(spec, fractions):
    start, end = peg_endpoints(spec)
    pegs = {'rack_peg_x_pos': (start, end)}
    for tee in fractions:
        position, quat = pose_through_local_point('rack_peg_x_pos', tee, 0.099, 0.120, 0.0, 0.0, 0.0, pegs=pegs)
        yield position, quat


def build_demonstrations(child):
    plan = [
        ('D0', nominal_spec(), _baseline_candidates()),
        ('Dsame', nominal_spec(), _peg_candidates(nominal_spec(), (0.58, 0.70, 0.50))),
        ('D1', {**nominal_spec(), 'name': 'D1', 'peg_dz': 0.025}, None),
        ('D2', {**nominal_spec(), 'name': 'D2', 'peg_dz': -0.018}, None),
        ('D3', {**nominal_spec(), 'name': 'D3', 'pole_radius': 0.048}, None),
    ]
    plan[2] = (plan[2][0], plan[2][1], _peg_candidates(plan[2][1], (0.55, 0.70, 0.45)))
    plan[3] = (plan[3][0], plan[3][1], _peg_candidates(plan[3][1], (0.55, 0.70, 0.45)))
    d3 = plan[4][1]
    plan[4] = (plan[4][0], d3, list(_baseline_candidates()) + list(_peg_candidates(d3, (0.55, 0.70))))
    demos = {}
    records = []
    for name, spec, candidates in plan:
        spec = {**spec, 'name': name}
        found = _search_pose(spec, candidates)
        if found is None:
            raise SystemExit(f'{name} has no admissible hanging placement. Stopped before selection.')
        position, quat, result = found
        transform = transform_from_pose(position, quat)
        parent = sample_parent_parts(spec)
        interactions = extract_interactions(child, parent, transform)
        demos[name] = {
            'name': name, 'spec': spec, 'child': child, 'interactions': interactions, 'transform': transform,
            'position': position, 'quat': quat,
        }
        counts = {subset_name([relation]): len(pairs) for relation, pairs in interactions.items()}
        records.append({
            'name': name,
            'spec': spec,
            'position': position.tolist(),
            'quat': quat.tolist(),
            'hanging': True,
            'settled': bool(result['settled']),
            'outcome': result['outcome'],
            'initial_min_dist_m': result['initial_min_dist'],
            'mean_height_m': result['mean_height'],
            'interaction_counts': counts,
        })
        print(f"demo {name} pose {position.tolist()} counts {counts}", flush=True)
    (OUT / 'demonstration_configs.json').write_text(json.dumps(records, indent=2) + '\n')
    return demos


def _self_rows(demo):
    rows = []
    for subset in subsets():
        aligned = align_subset(demo['child'], demo['interactions'], subset, demo['spec'], demo['transform'])
        rows.append(aligned)
    return rank_reconstructions(rows)


def _cross_rows(demos, names):
    chosen = [demos[name] for name in names]
    scored = []
    details = []
    for subset in subsets():
        pairs = []
        for source, target in permutations(chosen, 2):
            row = pair_alignment(source, target, subset)
            row['strategy_names'] = ','.join(names)
            pairs.append(row)
            details.append(row)
        summary = aggregate_pairs(pairs)
        summary['subset'] = subset_name(subset)
        scored.append(summary)
    return rank_scores(scored), details


def select(demos):
    strategies = [
        ('single_D0', True, 'reconstruction'),
        ('two_identical', True, 'cross'),
        ('two_peg', True, 'cross'),
        ('three_diverse', True, 'cross'),
        ('four_diverse', True, 'cross'),
        ('two_peg_D0_D2', False, 'cross'),
        ('two_peg_D1_D2', False, 'cross'),
        ('two_trunk_D0_D3', False, 'cross'),
        ('three_without_D0', False, 'cross'),
    ]
    groups = {
        'single_D0': ['D0'],
        'two_identical': ['D0', 'Dsame'],
        'two_peg': ['D0', 'D1'],
        'three_diverse': ['D0', 'D1', 'D2'],
        'four_diverse': ['D0', 'D1', 'D2', 'D3'],
        'two_peg_D0_D2': ['D0', 'D2'],
        'two_peg_D1_D2': ['D1', 'D2'],
        'two_trunk_D0_D3': ['D0', 'D3'],
        'three_without_D0': ['D1', 'D2', 'D3'],
    }
    selection_rows = []
    detail_rows = []
    deployed = {}
    for name, primary, kind in strategies:
        members = groups[name]
        if kind == 'reconstruction':
            ranked = _self_rows(demos['D0'])
            for row in ranked:
                selection_rows.append({
                    'strategy': name, 'primary': primary, 'demonstrations': ','.join(members),
                    'subset': row['subset'], 'status': row['status'], 'n_pairs': '',
                    'mean_translation_m': row.get('translation_m'),
                    'mean_rotation_deg': row.get('rotation_deg'),
                    'mean_official_pose_distance': row.get('official_pose_distance'),
                    'rank': row['rank'], 'selected': row['selected'], 'tied_with_best': row['tied_with_best'],
                })
        else:
            ranked, details = _cross_rows(demos, members)
            for row in ranked:
                row = dict(row)
                row.update(strategy=name, primary=primary, demonstrations=','.join(members))
                selection_rows.append(row)
            for row in details:
                row = dict(row)
                row['strategy'] = name
                detail_rows.append(row)
        chosen = next(row['subset'] for row in selection_rows if row['strategy'] == name and row['selected'])
        deployed[name] = chosen
        tied = [row['subset'] for row in selection_rows if row['strategy'] == name and row['tied_with_best']]
        print(f"strategy {name} selects {chosen} tie={len(tied)}", flush=True)
    _write(OUT / 'subset_selection.csv', selection_rows, [
        'strategy', 'primary', 'demonstrations', 'subset', 'status', 'n_pairs',
        'mean_translation_m', 'mean_rotation_deg', 'mean_official_pose_distance',
        'rank', 'selected', 'tied_with_best',
    ])
    _write(OUT / 'cross_demonstration_scores.csv', detail_rows, [
        'strategy', 'source', 'target', 'subset', 'status',
        'translation_m', 'rotation_deg', 'official_pose_distance',
    ])
    (OUT / 'deployed_subsets.json').write_text(json.dumps(deployed, indent=2) + '\n')
    return deployed, selection_rows


def _write(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _cell(row.get(field)) for field in fields})


def _cell(value):
    if value is None:
        return ''
    if isinstance(value, (float, np.floating)):
        return 'nan' if not np.isfinite(value) else f'{float(value):.8g}'
    return str(value)


def evaluate_heldout(demos):
    if not (OUT / 'deployed_subsets.json').exists():
        raise SystemExit('Selection file is missing. Held-out evaluation was not started.')
    deployed = json.loads((OUT / 'deployed_subsets.json').read_text())
    child = demos['D0']['child']
    interactions = demos['D0']['interactions']
    catalog = heldout_catalog()
    (OUT / 'heldout_geometry_configs.json').write_text(json.dumps(catalog, indent=2) + '\n')
    scene_dir = OUT / 'scenes'
    rows = []
    for spec in catalog:
        feasible = _search_pose(spec, list(_peg_candidates(spec, (0.50, 0.65, 0.80))) + list(_baseline_candidates())) is not None
        print(f"heldout {spec['name']} feasible={feasible}", flush=True)
        names = ['no_adaptation'] + [subset_name(subset) for subset in subsets()]
        for name in names:
            if name == 'no_adaptation':
                transform = demos['D0']['transform']
                status = 'ok'
            else:
                subset = next(item for item in subsets() if subset_name(item) == name)
                aligned = align_subset(child, interactions, subset, spec, demos['D0']['transform'])
                transform = aligned['transform']
                status = aligned['status']
            roles = [key for key, chosen in deployed.items() if chosen == name]
            row = {
                'geometry': spec['name'], 'family': spec['family'], 'geometry_feasible': feasible,
                'subset': name, 'strategies': '|'.join(roles), 'status': status,
            }
            if transform is None:
                row.update(transfer_success=False, failure_reason=status, hanging=False, settled=False,
                           excessive_penetration=False)
                rows.append(row)
                continue
            position = transform[:3, 3]
            quat = mat_to_quat(transform[:3, :3])
            result, excessive = _release(scene_dir / f"hold_{spec['name']}__{name.replace('+', '_')}.xml", spec, position, quat)
            hanging = bool(result['hanging_success']) and not excessive
            row.update(
                pred_x=float(position[0]), pred_y=float(position[1]), pred_z=float(position[2]),
                initial_min_dist_m=result['initial_min_dist'],
                excessive_penetration=excessive,
                hanging=hanging,
                settled=bool(result['settled']) and not excessive,
                outcome=result['outcome'],
                transfer_success=bool(hanging and feasible),
                failure_reason='excessive_penetration' if excessive else ('' if hanging else 'not_hanging'),
                mean_height_m=result['mean_height'],
                peg_contact_frac=result['peg_frac'],
                floor_contact_frac=result['floor_frac'],
                mean_linear_speed=result['linear_speed'],
                mean_angular_speed=result['angular_speed'],
            )
            rows.append(row)
    _write(OUT / 'transfer_trials.csv', rows, [
        'geometry', 'family', 'geometry_feasible', 'subset', 'strategies', 'status',
        'pred_x', 'pred_y', 'pred_z', 'initial_min_dist_m', 'excessive_penetration',
        'hanging', 'settled', 'outcome', 'transfer_success', 'failure_reason',
        'mean_height_m', 'peg_contact_frac', 'floor_contact_frac',
        'mean_linear_speed', 'mean_angular_speed',
    ])
    return rows


def _png(path, rgb):
    image = np.ascontiguousarray(rgb, dtype=np.uint8)
    height, width, _ = image.shape
    raw = b''.join(b'\x00' + image[row].tobytes() for row in range(height))

    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xFFFFFFFF)

    blob = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
    blob += chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b'')
    path.write_bytes(blob)


def write_plots(selection_rows, trials):
    primary = [row for row in selection_rows if str(row['primary']) == 'True']
    strategies = []
    for row in primary:
        if row['strategy'] not in strategies:
            strategies.append(row['strategy'])
    width = 80
    image = np.full((len(strategies) * 40, 640, 3), 245, dtype=np.uint8)
    for index, strategy in enumerate(strategies):
        tied = sum(str(row['tied_with_best']) == 'True' for row in primary if row['strategy'] == strategy)
        length = int(tied / 15 * 600)
        image[index * 40 + 8:index * 40 + 32, 20:20 + length] = (30, 90, 150)
    _png(OUT / 'tied_subsets_by_strategy.png', image)

    feasible = [row for row in trials if row['geometry_feasible'] == 'True']
    rates = {}
    for row in feasible:
        rates.setdefault(row['subset'], []).append(row['transfer_success'] == 'True')
    rate = {name: (sum(values) / len(values) if values else None) for name, values in rates.items()}
    scatter = np.full((480, 640, 3), 245, dtype=np.uint8)
    for row in primary:
        if row['status'] != 'ok' or row['mean_official_pose_distance'] in ('', None):
            continue
        if row['subset'] not in rate:
            continue
        x = int(40 + min(float(row['mean_official_pose_distance']) / 0.2, 1) * 560)
        y = int(440 - rate[row['subset']] * 400)
        scatter[max(0, y - 3):y + 4, max(0, x - 3):x + 4] = (20, 90, 160)
    _png(OUT / 'cross_error_vs_heldout_success.png', scatter)

    bars = np.full((320, 640, 3), 245, dtype=np.uint8)
    for index, strategy in enumerate(strategies):
        chosen = next(row['subset'] for row in primary if row['strategy'] == strategy and str(row['selected']) == 'True')
        value = rate.get(chosen, 0.0)
        left = 40 + index * 110
        top = int(280 - value * 240)
        bars[top:280, left:left + 60] = (40, 120, 80)
    _png(OUT / 'heldout_success_by_strategy.png', bars)

    # Heatmap of four_diverse official distances: subsets by ordered pair.
    details = [row for row in csv.DictReader((OUT / 'cross_demonstration_scores.csv').open()) if row['strategy'] == 'four_diverse']
    pair_names = []
    subset_names = []
    for row in details:
        label = f"{row['source']}->{row['target']}"
        if label not in pair_names:
            pair_names.append(label)
        if row['subset'] not in subset_names:
            subset_names.append(row['subset'])
    cell = 14
    heat = np.full((max(1, len(subset_names)) * cell, max(1, len(pair_names)) * cell, 3), 230, dtype=np.uint8)
    lookup = {(row['subset'], f"{row['source']}->{row['target']}"): row for row in details}
    for i, subset in enumerate(subset_names):
        for j, pair in enumerate(pair_names):
            item = lookup.get((subset, pair))
            if item is None or item['official_pose_distance'] == '':
                color = (190, 190, 190)
            else:
                level = min(float(item['official_pose_distance']) / 0.15, 1.0)
                color = (int(40 + 180 * level), int(80 * (1 - level)), int(60 * (1 - level)))
            heat[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell] = color
    _png(OUT / 'cross_demonstration_heatmap.png', heat)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    child = sample_child_parts()
    demos = build_demonstrations(child)
    deployed, selection_rows = select(demos)
    # D0 -> D1 must be scored before held-out releases. select() already did.
    probe = [row for row in csv.DictReader((OUT / 'cross_demonstration_scores.csv').open())
             if row['strategy'] == 'two_peg' and row['source'] == 'D0' and row['target'] == 'D1'
             and row['subset'] in ('handle-peg', 'cup-trunk')]
    if len(probe) != 2 or any(row['status'] != 'ok' for row in probe):
        raise SystemExit('D0 to D1 scoring failed for handle-peg or cup-trunk. Held-out sweep was not started.')
    print('D0->D1 check passed', [(row['subset'], row['translation_m'], row['rotation_deg']) for row in probe], flush=True)
    trials = evaluate_heldout(demos)
    write_plots(selection_rows, trials)
    print('deployed', deployed, flush=True)


if __name__ == '__main__':
    main()
