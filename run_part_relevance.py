#!/usr/bin/env python3
"""Part-relationship reconstruction and cross-geometry transfer.

Reads results/part_relevance_v1/PROTOCOL.md rules via mugrack.part_relevance.
Does not edit baseline scenes, detector thresholds, or earlier result files.

Demonstration poses come from mugrack.part_relevance as DEMO_POS and DEMO_QUAT.
"""
from __future__ import annotations

import csv
import json
import struct
import zlib
from pathlib import Path

import numpy as np

from mugrack.detector import simulate
from mugrack.part_relevance import (
    DEMO_POS,
    DEMO_QUAT,
    MAX_PENETRATION_M,
    RELATIONS,
    align_subset,
    apply_transform,
    extract_interactions,
    geometry_catalog,
    icp_spread,
    nominal_spec,
    peg_endpoints,
    rank_reconstructions,
    sample_child_parts,
    sample_parent_parts,
    subset_name,
    subsets,
    transform_from_pose,
    mat_to_quat,
)
from mugrack.scene import write_scene
from mugrack.spatial import pose_through_local_point

OUT = Path('results/part_relevance_v1')
SECONDS = 15.0


def _peg_dict(spec):
    start, end = peg_endpoints(spec)
    return {'rack_peg_x_pos': (start, end)}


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
        if needle not in text:
            raise RuntimeError('could not insert trunk bulge')
        path.write_text(text.replace(needle, extra + needle, 1))
    return path


def _cell(value):
    if value is None:
        return ''
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return 'nan'
        return f'{float(value):.8g}'
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return str(value)


def _write_csv(path: Path, rows: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _cell(row.get(field, '')) for field in fields})


def _hanging_pose(spec):
    """Separate reference search. These poses are not PSW targets."""
    if spec['family'] in ('nominal', 'trunk_radius', 'trunk_bulge'):
        yield DEMO_POS, DEMO_QUAT
    start, end = peg_endpoints(spec)
    pegs = {'rack_peg_x_pos': (start, end)}
    for tee in (0.50, 0.65, 0.80):
        position, quat = pose_through_local_point(
            'rack_peg_x_pos', tee, 0.099, 0.120, 0.0, 0.0, 0.0, pegs=pegs,
        )
        yield position, quat


def _release(path, spec, position, quat):
    _scene(path, spec, position, quat)
    result = simulate(path, SECONDS)
    penetration = result['initial_min_dist']
    finite = bool(np.all(np.isfinite(result['final_pos'])))
    excessive = (penetration is not None and penetration < MAX_PENETRATION_M) or not finite
    return result, excessive


def reconstruct(child, interactions, demo_transform):
    spec = nominal_spec()
    rows = []
    for subset in subsets():
        aligned = align_subset(child, interactions, subset, spec, demo_transform)
        if aligned['transform'] is not None:
            aligned['icp_spread'] = icp_spread(aligned['source_stack'], aligned['target_stack'], aligned['transform'])
        else:
            aligned['icp_spread'] = None
        rows.append(aligned)
        print(f"reconstruct {aligned['subset']} {aligned['status']}", flush=True)
    return rank_reconstructions(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scene_dir = OUT / 'scenes'
    scene_dir.mkdir(exist_ok=True)
    demo_transform = transform_from_pose(DEMO_POS, DEMO_QUAT)
    child = sample_child_parts()
    parent = sample_parent_parts(nominal_spec())
    interactions = extract_interactions(child, parent, demo_transform)
    counts = {subset_name([relation]): len(pairs) for relation, pairs in interactions.items()}
    print('interaction pairs', counts, flush=True)

    demo_scene = scene_dir / 'demonstration.xml'
    demo_result, demo_excessive = _release(demo_scene, nominal_spec(), DEMO_POS, DEMO_QUAT)
    if demo_excessive or not demo_result['hanging_success']:
        raise SystemExit('Demonstration placement is not an admissible hang. Sweep stopped.')
    print('demonstration hangs', flush=True)

    rows = reconstruct(child, interactions, demo_transform)
    handle = next(row for row in rows if row['subset'] == 'handle-peg')
    if handle['status'] != 'ok' or handle['translation_m'] > 0.02:
        raise SystemExit(f"Handle-peg did not reconstruct the demonstration: {handle['status']}")

    recon_fields = [
        'subset', 'status', 'n_pairs', 'min_singular_m', 'lost_correspondences', 'missing',
        'translation_m', 'rotation_deg', 'official_pose_distance', 'icp_spread',
        'rank', 'selected', 'tied_with_best',
    ]
    _write_csv(OUT / 'subset_reconstruction.csv', rows, recon_fields)
    (OUT / 'interaction_counts.json').write_text(json.dumps(counts, indent=2) + '\n')

    catalog = geometry_catalog()
    (OUT / 'geometry_configs.json').write_text(json.dumps(catalog, indent=2) + '\n')
    present = [relation for relation in RELATIONS if counts[subset_name([relation])] > 0]
    frozen = {
        'reconstruction_selected': next(row['subset'] for row in rows if row['selected']),
        'handle_peg': 'handle-peg',
        'all_available': subset_name(present),
        'tie_set': [row['subset'] for row in rows if row['tied_with_best']],
    }
    (OUT / 'frozen_selection.json').write_text(json.dumps(frozen, indent=2) + '\n')
    print('selected', frozen['reconstruction_selected'], 'tie', len(frozen['tie_set']), flush=True)

    # One intervention end to end before the remaining geometries.
    first = next(spec for spec in catalog if spec['name'] != 'nominal')
    transfer_rows = []
    for spec in [nominal_spec(), first] + [item for item in catalog if item['name'] not in ('nominal', first['name'])]:
        transfer_rows.extend(_evaluate_geometry(spec, child, interactions, demo_transform, scene_dir))
        if spec['name'] == first['name']:
            print(f"checkpoint {first['name']} complete", flush=True)

    fields = [
        'geometry', 'family', 'geometry_feasible', 'subset', 'role', 'status',
        'pred_x', 'pred_y', 'pred_z', 'pred_qw', 'pred_qx', 'pred_qy', 'pred_qz',
        'initial_min_dist_m', 'excessive_penetration',
        'hanging', 'settled', 'outcome', 'transfer_success', 'failure_reason',
        'mean_height_m', 'peg_contact_frac', 'floor_contact_frac',
        'mean_linear_speed', 'mean_angular_speed',
    ]
    _write_csv(OUT / 'transfer_trials.csv', transfer_rows, fields)
    _summarize(transfer_rows, rows)
    print(f'wrote {OUT / "transfer_trials.csv"}', flush=True)


def _roles(name: str, frozen_subset: str, all_name: str) -> str:
    roles = []
    if name == frozen_subset:
        roles.append('reconstruction_selected')
    if name == 'handle-peg':
        roles.append('handle_peg')
    if name == all_name:
        roles.append('all_available')
    if name == 'no_adaptation':
        roles.append('no_adaptation')
    return '|'.join(roles)


def _evaluate_geometry(spec, child, interactions, demo_transform, scene_dir):
    feasible = False
    for index, (position, quat) in enumerate(_hanging_pose(spec)):
        path = scene_dir / f"reference_{spec['name']}_{index}.xml"
        result, excessive = _release(path, spec, position, quat)
        if result['hanging_success'] and not excessive:
            feasible = True
            break
    print(f"geometry {spec['name']} feasible={feasible}", flush=True)
    frozen = json.loads((OUT / 'frozen_selection.json').read_text())
    rows = []
    candidates = [('no_adaptation', None)]
    for subset in subsets():
        candidates.append((subset_name(subset), subset))
    for name, subset in candidates:
        if subset is None:
            transform = demo_transform
            status = 'ok'
        else:
            aligned = align_subset(child, interactions, subset, spec, demo_transform)
            transform = aligned['transform']
            status = aligned['status']
        row = {
            'geometry': spec['name'], 'family': spec['family'], 'geometry_feasible': feasible,
            'subset': name, 'role': _roles(name, frozen['reconstruction_selected'], frozen['all_available']),
            'status': status,
        }
        if transform is None:
            row.update(transfer_success=False, failure_reason=status, hanging=False, settled=False,
                       excessive_penetration=False, outcome='')
            rows.append(row)
            continue
        position = transform[:3, 3]
        quat = mat_to_quat(transform[:3, :3])
        path = scene_dir / f"{spec['name']}__{name.replace('+', '_')}.xml"
        if status != 'ok':
            # Degenerate fits are still released, and the status stays visible.
            pass
        result, excessive = _release(path, spec, position, quat)
        hanging = bool(result['hanging_success']) and not excessive
        reason = ''
        if excessive:
            reason = 'excessive_penetration'
        elif not result['hanging_success']:
            reason = 'not_hanging'
        row.update(
            pred_x=position[0], pred_y=position[1], pred_z=position[2],
            pred_qw=quat[0], pred_qx=quat[1], pred_qy=quat[2], pred_qz=quat[3],
            initial_min_dist_m=result['initial_min_dist'],
            excessive_penetration=excessive,
            hanging=hanging,
            settled=bool(result['settled']) and not excessive,
            outcome=result['outcome'],
            transfer_success=hanging and feasible,
            failure_reason=reason,
            mean_height_m=result['mean_height'],
            peg_contact_frac=result['peg_frac'],
            floor_contact_frac=result['floor_frac'],
            mean_linear_speed=result['linear_speed'],
            mean_angular_speed=result['angular_speed'],
        )
        # transfer_success is only counted on feasible geometries by the summary.
        # The column stays false on infeasible geometries so they cannot inflate a rate.
        rows.append(row)
    return rows


def _summarize(trials, reconstructions):
    feasible = [row for row in trials if str(row['geometry_feasible']) == 'True']
    by_subset = {}
    for row in feasible:
        by_subset.setdefault(row['subset'], []).append(row)
    rates = []
    for name, group in sorted(by_subset.items()):
        successes = sum(bool(row['transfer_success']) for row in group)
        rates.append((name, successes, len(group), successes / len(group) if group else None))
    best_count = max((item[1] for item in rates), default=None)
    oracle = [item[0] for item in rates if item[1] == best_count]
    summary = {
        'n_transfer_rows': len(trials),
        'n_feasible_geometries': len({row['geometry'] for row in feasible}),
        'infeasible_geometries': sorted({row['geometry'] for row in trials if str(row['geometry_feasible']) != 'True'}),
        'subset_success_counts': [
            {'subset': name, 'successes': successes, 'n': total, 'rate': rate}
            for name, successes, total, rate in rates
        ],
        'oracle_upper_bound_subsets': oracle,
        'oracle_note': 'Several subsets can share the maximum hanging count. The list is an upper bound, not a unique selector.',
        'reconstructions': [
            {key: row.get(key) for key in (
                'subset', 'status', 'translation_m', 'rotation_deg', 'official_pose_distance',
                'selected', 'tied_with_best', 'icp_spread',
            )}
            for row in reconstructions
        ],
    }
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    _plot(summary)


def _png(path: Path, rgb: np.ndarray):
    image = np.ascontiguousarray(rgb, dtype=np.uint8)
    height, width, _channels = image.shape
    raw = b''.join(b'\x00' + image[row].tobytes() for row in range(height))

    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xFFFFFFFF)

    blob = b'\x89PNG\r\n\x1a\n'
    blob += chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
    blob += chunk(b'IDAT', zlib.compress(raw, 9))
    blob += chunk(b'IEND', b'')
    path.write_bytes(blob)


def _plot(summary):
    rates = summary['subset_success_counts']
    recon = {row['subset']: row for row in summary['reconstructions']}
    # Scatter of reconstruction translation error against hanging rate.
    width, height = 640, 480
    image = np.full((height, width, 3), 245, dtype=np.uint8)
    for item in rates:
        row = recon.get(item['subset'])
        if row is None or row.get('translation_m') is None:
            continue
        x = int(40 + min(float(row['translation_m']) / 0.05, 1.0) * 560)
        y = int(440 - item['rate'] * 400)
        image[max(0, y - 3):y + 4, max(0, x - 3):x + 4] = (20, 90, 160)
    _png(OUT / 'reconstruction_vs_success.png', image)

    # Heatmap is filled once trial order is known. A second pass reads the CSV.
    trials = list(csv.DictReader((OUT / 'transfer_trials.csv').open()))
    geometries = []
    for row in trials:
        if row['geometry'] not in geometries and row['geometry_feasible'] == 'True':
            geometries.append(row['geometry'])
    names = []
    for row in trials:
        if row['subset'] not in names:
            names.append(row['subset'])
    cell = 12
    heat = np.full((len(names) * cell, max(1, len(geometries)) * cell, 3), 230, dtype=np.uint8)
    lookup = {(row['subset'], row['geometry']): row for row in trials}
    for i, name in enumerate(names):
        for j, geometry in enumerate(geometries):
            trial = lookup.get((name, geometry))
            if trial is None:
                color = (180, 180, 180)
            elif trial['transfer_success'] == 'True':
                color = (40, 140, 70)
            elif trial['failure_reason'] == 'excessive_penetration':
                color = (200, 120, 40)
            else:
                color = (170, 50, 50)
            heat[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell] = color
    _png(OUT / 'subset_geometry_heatmap.png', heat)


if __name__ == '__main__':
    main()
