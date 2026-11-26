#!/usr/bin/env python3
"""Fixed 36-run held-out pilot for original, part, and squared_part Chamfer.

Geometries were chosen from the pre-registered held-out list and the catalog
using only the rigid HP-versus-CP gap. Physical outcomes were not used.
Stages:
  protocol  write the frozen design
  prepare   fresh resample clouds, seed 2
  align     three GPUs, resumable (run with .venv-psw)
  physics   capability detector on the predicted poses (run with .venv)
  report    csv, plots, markdown
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'chamfer_density_heldout_pilot_v1'
SAMPLES = OUT / 'samples'
RUNS = OUT / 'runs'
SCENES = OUT / 'scenes'
PHYSICS = OUT / 'physics'
DEV_RUNS = ROOT / 'results' / 'chamfer_density_v3' / 'runs'
DEV_CONDITIONS = {
    'compatible_nominal',
    'conflict_handle_dz_+0.025',
    'conflict_cup_radius_0.082',
    'conflict_low_handle_high_cup',
}
METHODS = ('original', 'part', 'squared_part')
RATIOS = ((1, 5), (1, 1), (5, 1))
SEED = 2
MODE = 'resample'
OPT_NOTE = 'Adam lr 0.01, 100 steps, 15 angles x 12 batches, seed 1234, train_scales True, scale discarded'


def _rack(**kwargs):
    from mugrack.part_relevance import nominal_spec
    spec = nominal_spec()
    spec.update(kwargs)
    return spec


def geometries():
    """Frozen before any pilot rollout. See protocol() for the measured gaps."""
    return [
        {
            'name': 'compatible_peg_dz_+0.018',
            'kind': 'compatible',
            'mug': 'nominal',
            'rack': _rack(name='peg_dz_+0.018', family='peg_height', peg_dz=0.018),
            'why': 'First section-8 candidate with HP and CP within 2 mm and 1 degree: peg height +18 mm, nominal mug.',
        },
        {
            'name': 'conflict_handle_dz_+0.015',
            'kind': 'raised_handle',
            'mug': 'handle_dz_+0.015',
            'rack': _rack(),
            'why': 'Catalog handle offset +15 mm. The development conflict used +25 mm, so this cloud is not in the 720.',
        },
        {
            'name': 'conflict_handle_dz_-0.015',
            'kind': 'lowered_handle',
            'mug': 'handle_dz_-0.015',
            'rack': _rack(),
            'why': 'Catalog handle offset -15 mm, the opposite direction at the same magnitude.',
        },
        {
            'name': 'combined_cup_dy_-0.006_peg_dz_-0.015',
            'kind': 'combined',
            'mug': 'cup_dy_-0.006',
            'rack': _rack(name='peg_dz_-0.015', family='peg_height', peg_dz=-0.015),
            'why': 'Section-8 combined pair: cup shifted -6 mm in y and peg lowered 15 mm. Both differ from nominal.',
        },
    ]


def sample_id(name, ratio):
    return f'{name}__{MODE}__c{ratio[0]}h{ratio[1]}__s{SEED}'


def config_id(method, name, ratio):
    return f'{method}__{sample_id(name, ratio)}'


def audit_leakage(names):
    leaked = []
    if DEV_RUNS.exists():
        for path in DEV_RUNS.glob('*.json'):
            for name in names:
                if name in path.name:
                    leaked.append(str(path))
    dev_clouds = []
    sample_dir = ROOT / 'results' / 'chamfer_density_v1' / 'samples'
    if sample_dir.exists():
        for path in sample_dir.glob('*.npz'):
            parts = path.stem.split('__')
            if len(parts) >= 4 and parts[0] in DEV_CONDITIONS:
                dev_clouds.append(path.stem)
    return {
        'development_conditions': sorted(DEV_CONDITIONS),
        'development_cloud_count_matching_dev_conditions': len(dev_clouds),
        'pilot_names_found_in_development_runs': leaked,
    }


def protocol():
    import numpy as np
    from mugrack.density import mug_by_name, relationship_targets
    from mugrack.mug_geom import pose_delta
    from mugrack.detector import MAX_FLOOR_CONTACT_FRACTION, MIN_HEIGHT_M, MIN_PEG_CONTACT_FRACTION, SETTLE_WINDOW_S
    from mugrack.capability import MAX_SETTLE_DROP_M, MAX_SETTLE_SLIDE_M, MIN_PEG_NECESSARY_DROP_M
    from mugrack.part_relevance import MAX_PENETRATION_M

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in geometries():
        targets = relationship_targets(spec)
        delta = pose_delta(targets['HP'], targets['CP'])
        gap = targets['HP'][:3, 3] - targets['CP'][:3, 3]
        geom = mug_by_name(spec['mug'])
        rows.append({
            'name': spec['name'],
            'kind': spec['kind'],
            'why': spec['why'],
            'mug': geom.as_record(),
            'rack': spec['rack'],
            'hp_vs_cp_translation_m': delta['translation_m'],
            'hp_vs_cp_rotation_deg': delta['rotation_deg'],
            'hp_minus_cp_translation_m': [float(v) for v in gap],
        })
    leakage = audit_leakage([row['name'] for row in rows])
    if leakage['pilot_names_found_in_development_runs']:
        raise SystemExit(f"leakage: {leakage['pilot_names_found_in_development_runs']}")
    blob = {
        'n_alignments': len(METHODS) * len(rows) * len(RATIOS),
        'methods': list(METHODS),
        'ratios_cup_to_handle': [f'{a}:{b}' for a, b in RATIOS],
        'mode': MODE,
        'seed': SEED,
        'base_points': 48,
        'optimizer': OPT_NOTE,
        'reference_pose_for_error': 'T_HP. Compatible geometries have T_HP equal to T_CP.',
        'admissible': 'capability True and initial_min_dist_m >= -0.004',
        'thresholds': {
            'min_peg_contact_fraction': MIN_PEG_CONTACT_FRACTION,
            'max_floor_contact_fraction': MAX_FLOOR_CONTACT_FRACTION,
            'min_height_m_original_detector_only': MIN_HEIGHT_M,
            'settle_window_s': SETTLE_WINDOW_S,
            'rollout_s': 15.0,
            'max_settle_drop_m': MAX_SETTLE_DROP_M,
            'max_settle_slide_m': MAX_SETTLE_SLIDE_M,
            'min_peg_necessary_drop_m': MIN_PEG_NECESSARY_DROP_M,
            'max_penetration_m': MAX_PENETRATION_M,
        },
        'leakage_audit': leakage,
        'geometries': rows,
    }
    (OUT / 'protocol.json').write_text(json.dumps(blob, indent=1) + '\n')
    print(f"protocol {blob['n_alignments']} alignments", flush=True)
    for row in rows:
        print(
            f"  {row['name']} {row['hp_vs_cp_translation_m']*1000:.2f} mm "
            f"{row['hp_vs_cp_rotation_deg']:.3f} deg",
            flush=True,
        )
    return blob


def prepare():
    import numpy as np
    from mugrack.density import relationship_targets, sample_parts

    if not (OUT / 'protocol.json').exists():
        protocol()
    SAMPLES.mkdir(parents=True, exist_ok=True)
    written = 0
    for spec in geometries():
        targets = relationship_targets(spec)
        geom = targets['geom']
        for ratio in RATIOS:
            sid = sample_id(spec['name'], ratio)
            path = SAMPLES / f'{sid}.npz'
            parts = sample_parts(geom, MODE, ratio, SEED)
            np.savez(
                path,
                cup=parts['cup'], handle=parts['handle'],
                t_hp=targets['HP'], t_cp=targets['CP'],
            )
            meta = {
                'sample_id': sid,
                'geometry': spec['name'],
                'kind': spec['kind'],
                'mug': spec['mug'],
                'rack': spec['rack'],
                'ratio': f'{ratio[0]}:{ratio[1]}',
                'n_cup': int(len(parts['cup'])),
                'n_handle': int(len(parts['handle'])),
                'unique_cup': int(parts['unique']['cup']),
                'unique_handle': int(parts['unique']['handle']),
            }
            (SAMPLES / f'{sid}.json').write_text(json.dumps(meta, indent=1) + '\n')
            written += 1
            print(f"sample {sid} cup {meta['n_cup']} handle {meta['n_handle']}", flush=True)
    if written != 12:
        raise SystemExit(f'expected 12 clouds, wrote {written}')


def _align_worker(gpu_index, task_list, physical_ids):
    os.environ['CUDA_VISIBLE_DEVICES'] = physical_ids[gpu_index]
    os.environ['OMP_NUM_THREADS'] = '1'
    import time
    import numpy as np
    import torch
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError(f'GPU {physical_ids[gpu_index]} is not visible')
    from psw_density_alignment import upstream_final_alignment
    for method, sid in task_list:
        target = RUNS / f'{method}__{sid}.json'
        if target.exists():
            continue
        blob = np.load(SAMPLES / f'{sid}.npz')
        started = time.time()
        result = upstream_final_alignment(
            blob['cup'], blob['handle'], blob['t_hp'], blob['t_cp'],
            device='cuda', cost_mode=method,
        )
        transform = np.asarray(result['transform'], dtype=float)
        result.update(
            cost_mode=method,
            sample_id=sid,
            seconds=time.time() - started,
            gpu=int(physical_ids[gpu_index]),
            finite=bool(np.all(np.isfinite(transform))),
            rotation_det=float(np.linalg.det(transform[:3, :3])),
        )
        target.write_text(json.dumps(result))
        print(f"gpu {physical_ids[gpu_index]} {method} {sid} {result['seconds']:.1f}s", flush=True)


def _sample_ids():
    """Read prepared clouds. Does not import the simulator package."""
    ids = sorted(path.stem for path in SAMPLES.glob('*.npz'))
    if len(ids) != 12:
        raise SystemExit(f'expected 12 samples, found {len(ids)}')
    return ids


def align():
    import multiprocessing as mp
    RUNS.mkdir(parents=True, exist_ok=True)
    pending = []
    ids = _sample_ids()
    for sid in ids:
        for method in METHODS:
            if not (RUNS / f'{method}__{sid}.json').exists():
                pending.append((method, sid))
    print(f'align pending {len(pending)}', flush=True)
    if not pending:
        return
    physical = os.environ.get('HELD_OUT_GPUS', '1,2,3').split(',')
    if len(physical) != 3:
        raise SystemExit(f'expected 3 GPUs, got {physical}')
    chunks = [pending[i::3] for i in range(3)]
    ctx = mp.get_context('spawn')
    procs = [ctx.Process(target=_align_worker, args=(i, chunks[i], physical)) for i in range(3)]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    failed = [proc.exitcode for proc in procs if proc.exitcode]
    if failed:
        raise SystemExit(f'align workers failed: {failed}')
    missing = [
        f'{method}__{sid}'
        for sid in ids for method in METHODS
        if not (RUNS / f'{method}__{sid}.json').exists()
    ]
    if missing:
        raise SystemExit(f'missing alignments: {missing}')
    print('align 36/36', flush=True)


def _scene_kwargs(geom, rack):
    from mugrack.part_relevance import peg_endpoints
    kwargs = {}
    nominal_pole = 0.0375
    if rack.get('peg_dz') or rack.get('peg_length_scale', 1) != 1 or rack.get('peg_angle_deg') or rack.get('pole_radius', nominal_pole) != nominal_pole:
        start, end = peg_endpoints(rack)
        kwargs['peg_endpoints'] = {'rack_peg_x_pos': (start, end)}
        kwargs['pole_radius'] = float(rack.get('pole_radius', nominal_pole))
    if not geom.is_nominal:
        kwargs['mug'] = geom.scene_dict()
    return kwargs


def _write_pose_scene(path, spec, transform):
    import numpy as np
    from mugrack.density import mug_by_name
    from mugrack.part_relevance import mat_to_quat
    from mugrack.scene import write_scene
    transform = np.asarray(transform, dtype=float)
    geom = mug_by_name(spec['mug'])
    write_scene(
        path, transform[:3, 3], mat_to_quat(transform[:3, :3]),
        show_collision=True, **_scene_kwargs(geom, spec['rack']),
    )


def _physics_one(key, xml_path):
    from mugrack.capability import evaluate
    from mugrack.part_relevance import MAX_PENETRATION_M
    row = evaluate(xml_path)
    pen = row.get('initial_min_dist_m')
    # None means no initial contact. That is inside the 4 mm tolerance.
    within = pen is None or (pen == pen and pen >= MAX_PENETRATION_M)
    capability = bool(row.get('capability'))
    admissible = bool(capability and within)
    kept = {
        'key': key,
        'initial_min_dist_m': None if pen is None else float(pen),
        'original_hanging': bool(row.get('original_hanging')),
        'original_settled': bool(row.get('original_settled')),
        'capability': capability,
        'admissible_capability': admissible,
        'flag': row.get('flag') or '',
        'intended_peg': row.get('intended_peg'),
        'share_handle_peg': None if row.get('share_handle_peg') is None else float(row['share_handle_peg']),
        'a_drop_m': None if row.get('a_drop_m') is None else float(row['a_drop_m']),
        'a_slide_m': None if row.get('a_slide_m') is None else float(row['a_slide_m']),
        'b_drop_m': None if row.get('b_drop_m') is None else float(row['b_drop_m']),
        'b_floor_frac': None if row.get('b_floor_frac') is None else float(row['b_floor_frac']),
        'load_based_diagnostic': bool(row.get('load_based')),
    }
    return kept


def _physics_worker(jobs):
    os.environ.setdefault('MUJOCO_GL', 'osmesa')
    os.environ['OMP_NUM_THREADS'] = '1'
    for key, xml_path, dest in jobs:
        if Path(dest).exists():
            continue
        row = _physics_one(key, xml_path)
        Path(dest).write_text(json.dumps(row) + '\n')
        print(
            f"physics {key} hang {row['original_hanging']} cap {row['capability']} adm {row['admissible_capability']}",
            flush=True,
        )


def physics():
    import multiprocessing as mp
    import numpy as np
    SCENES.mkdir(parents=True, exist_ok=True)
    PHYSICS.mkdir(parents=True, exist_ok=True)
    jobs = []
    specs = {spec['name']: spec for spec in geometries()}
    for spec in geometries():
        for ratio in RATIOS:
            sid = sample_id(spec['name'], ratio)
            cloud = np.load(SAMPLES / f'{sid}.npz')
            for label, matrix in (('HP', cloud['t_hp']), ('CP', cloud['t_cp'])):
                # One reference scene per geometry and target. The three ratios share it.
                key = f'ref__{spec["name"]}__{label}'
                xml = SCENES / f'{key}.xml'
                dest = PHYSICS / f'{key}.json'
                if ratio != RATIOS[0]:
                    continue
                if not xml.exists():
                    _write_pose_scene(xml, spec, matrix)
                if not dest.exists():
                    jobs.append((key, str(xml), str(dest)))
            for method in METHODS:
                cid = config_id(method, spec['name'], ratio)
                prediction = json.loads((RUNS / f'{cid}.json').read_text())
                xml = SCENES / f'{cid}.xml'
                dest = PHYSICS / f'{cid}.json'
                if not xml.exists():
                    _write_pose_scene(xml, specs[spec['name']], prediction['transform'])
                if not dest.exists():
                    jobs.append((cid, str(xml), str(dest)))
    print(f'physics pending {len(jobs)}', flush=True)
    if not jobs:
        return
    workers = min(8, len(jobs))
    chunks = [jobs[i::workers] for i in range(workers)]
    ctx = mp.get_context('spawn')
    procs = [ctx.Process(target=_physics_worker, args=(chunk,)) for chunk in chunks if chunk]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    failed = [proc.exitcode for proc in procs if proc.exitcode]
    if failed:
        raise SystemExit(f'physics workers failed: {failed}')


def _metrics_row(method, spec, ratio):
    import numpy as np
    from mugrack.density import evaluation_sets, mug_by_name, pose_metrics
    from mugrack.part_relevance import pose_error

    sid = sample_id(spec['name'], ratio)
    meta = json.loads((SAMPLES / f'{sid}.json').read_text())
    cloud = np.load(SAMPLES / f'{sid}.npz')
    prediction = json.loads((RUNS / f'{config_id(method, spec["name"], ratio)}.json').read_text())
    physical = json.loads((PHYSICS / f'{config_id(method, spec["name"], ratio)}.json').read_text())
    transform = np.asarray(prediction['transform'], dtype=float)
    metrics = pose_metrics(
        transform, cloud['t_hp'], cloud['t_cp'], None, evaluation_sets(mug_by_name(spec['mug'])),
    )
    to_hp = pose_error(transform, cloud['t_hp'])
    to_cp = pose_error(transform, cloud['t_cp'])
    scale = [float(v) for v in prediction['scale']]
    det = float(np.linalg.det(transform[:3, :3]))
    finite = bool(np.all(np.isfinite(transform)) and np.isfinite(prediction['final_cost']))
    rotations = (to_hp['rotation_deg'], to_cp['rotation_deg'])
    flip = any(abs(angle - 180.0) <= 15.0 for angle in rotations)
    catastrophic = min(rotations) > 90.0 or flip or not finite or abs(det - 1.0) > 1e-6
    protocol_row = json.loads((OUT / 'protocol.json').read_text())
    gap = next(item for item in protocol_row['geometries'] if item['name'] == spec['name'])
    return {
        'config_id': config_id(method, spec['name'], ratio),
        'method': method,
        'geometry': spec['name'],
        'kind': spec['kind'],
        'mug': spec['mug'],
        'rack_name': spec['rack']['name'],
        'peg_dz': spec['rack'].get('peg_dz', 0.0),
        'mode': MODE,
        'ratio': f'{ratio[0]}:{ratio[1]}',
        'seed': SEED,
        'n_cup': meta['n_cup'],
        'n_handle': meta['n_handle'],
        'pred_x': float(transform[0, 3]),
        'pred_y': float(transform[1, 3]),
        'pred_z': float(transform[2, 3]),
        'to_hp_translation_m': to_hp['translation_m'],
        'to_hp_rotation_deg': to_hp['rotation_deg'],
        'to_cp_translation_m': to_cp['translation_m'],
        'to_cp_rotation_deg': to_cp['rotation_deg'],
        'toward_cp_fraction': metrics['toward_cp_fraction'],
        'hp_residual_m': metrics['hp_residual_m'],
        'cp_residual_m': metrics['cp_residual_m'],
        'initial_penetration_m': physical['initial_min_dist_m'],
        'original_hanging': physical['original_hanging'],
        'capability': physical['capability'],
        'admissible_capability': physical['admissible_capability'],
        'capability_flag': physical['flag'],
        'intended_peg': physical['intended_peg'],
        'final_cost': prediction['final_cost'],
        'scale_x': scale[0],
        'scale_y': scale[1],
        'scale_z': scale[2],
        'scale_max_abs_dev': max(abs(v - 1.0) for v in scale),
        'rotation_det': det,
        'finite': finite,
        'optimization_failure': catastrophic,
        'flip_180': flip,
        'seconds': prediction['seconds'],
        'hp_vs_cp_translation_m': gap['hp_vs_cp_translation_m'],
        'hp_vs_cp_rotation_deg': gap['hp_vs_cp_rotation_deg'],
        'share_handle_peg': physical['share_handle_peg'],
        'a_drop_m': physical['a_drop_m'],
        'b_drop_m': physical['b_drop_m'],
    }


def _write_csv(path, rows):
    if not rows:
        raise SystemExit(f'no rows for {path}')
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _quantile(values, q):
    import numpy as np
    if not values:
        return None
    return float(np.quantile(np.asarray(values, dtype=float), q))


def report():
    import numpy as np
    rows = [_metrics_row(method, spec, ratio) for spec in geometries() for ratio in RATIOS for method in METHODS]
    if len(rows) != 36:
        raise SystemExit(f'expected 36 result rows, got {len(rows)}')
    _write_csv(OUT / 'results.csv', rows)

    summary = []
    for method in METHODS:
        subset = [row for row in rows if row['method'] == method]
        summary.append(_aggregate('method', method, '', '', subset))
        for spec in geometries():
            block = [row for row in subset if row['geometry'] == spec['name']]
            summary.append(_aggregate('method_geometry', method, spec['name'], '', block))
        for ratio in RATIOS:
            text = f'{ratio[0]}:{ratio[1]}'
            block = [row for row in subset if row['ratio'] == text]
            summary.append(_aggregate('method_ratio', method, '', text, block))
    for spec in geometries():
        for ratio in RATIOS:
            text = f'{ratio[0]}:{ratio[1]}'
            block = [row for row in rows if row['geometry'] == spec['name'] and row['ratio'] == text]
            by_method = {row['method']: row for row in block}
            flags = [by_method[method]['admissible_capability'] for method in METHODS]
            summary.append({
                'row_type': 'paired',
                'method': 'all',
                'geometry': spec['name'],
                'ratio': text,
                'n': 3,
                'n_geometries': 1,
                'admissible_capability': '',
                'original_hanging': '',
                'capability': '',
                'optimization_failure': sum(by_method[m]['optimization_failure'] is True or by_method[m]['optimization_failure'] == 'True' for m in METHODS),
                'flip_180': sum(by_method[m]['flip_180'] is True or by_method[m]['flip_180'] == 'True' for m in METHODS),
                'median_to_hp_translation_m': '',
                'worst_to_hp_translation_m': '',
                'median_to_hp_rotation_deg': '',
                'worst_to_hp_rotation_deg': '',
                'median_penetration_m': '',
                'worst_penetration_m': '',
                'median_toward_cp': '',
                'original_admissible': by_method['original']['admissible_capability'],
                'part_admissible': by_method['part']['admissible_capability'],
                'squared_part_admissible': by_method['squared_part']['admissible_capability'],
                'original_to_hp_mm': by_method['original']['to_hp_translation_m'] * 1000,
                'part_to_hp_mm': by_method['part']['to_hp_translation_m'] * 1000,
                'squared_part_to_hp_mm': by_method['squared_part']['to_hp_translation_m'] * 1000,
                'original_toward_cp': by_method['original']['toward_cp_fraction'],
                'part_toward_cp': by_method['part']['toward_cp_fraction'],
                'squared_part_toward_cp': by_method['squared_part']['toward_cp_fraction'],
                'success_differs': len(set(bool(v) if isinstance(v, bool) else v == 'True' for v in flags)) > 1,
            })
    _write_csv(OUT / 'summary.csv', summary)
    _plots(rows)
    _markdown(rows)
    print(f'report {len(rows)} rows', flush=True)


def _as_bool(value):
    return value is True or value == 'True'


def _aggregate(row_type, method, geometry, ratio, subset):
    trans = [row['to_hp_translation_m'] for row in subset]
    rot = [row['to_hp_rotation_deg'] for row in subset]
    pen = [row['initial_penetration_m'] for row in subset if row['initial_penetration_m'] is not None]
    toward = [row['toward_cp_fraction'] for row in subset if row['toward_cp_fraction'] is not None]
    return {
        'row_type': row_type,
        'method': method,
        'geometry': geometry,
        'ratio': ratio,
        'n': len(subset),
        'n_geometries': len({row['geometry'] for row in subset}),
        'admissible_capability': sum(_as_bool(row['admissible_capability']) for row in subset),
        'original_hanging': sum(_as_bool(row['original_hanging']) for row in subset),
        'capability': sum(_as_bool(row['capability']) for row in subset),
        'optimization_failure': sum(_as_bool(row['optimization_failure']) for row in subset),
        'flip_180': sum(_as_bool(row['flip_180']) for row in subset),
        'median_to_hp_translation_m': _quantile(trans, 0.5),
        'worst_to_hp_translation_m': max(trans) if trans else None,
        'median_to_hp_rotation_deg': _quantile(rot, 0.5),
        'worst_to_hp_rotation_deg': max(rot) if rot else None,
        'median_penetration_m': _quantile(pen, 0.5),
        'worst_penetration_m': min(pen) if pen else None,
        'median_toward_cp': _quantile(toward, 0.5),
        'original_admissible': '',
        'part_admissible': '',
        'squared_part_admissible': '',
        'original_to_hp_mm': '',
        'part_to_hp_mm': '',
        'squared_part_to_hp_mm': '',
        'original_toward_cp': '',
        'part_toward_cp': '',
        'squared_part_toward_cp': '',
        'success_differs': '',
    }


def _plots(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plot_dir = OUT / 'plots'
    plot_dir.mkdir(exist_ok=True)
    ratio_labels = [f'{a}:{b}' for a, b in RATIOS]
    colors = {'original': '#4c78a8', 'part': '#f58518', 'squared_part': '#54a24b'}
    specs = geometries()

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for axis, spec in zip(axes.ravel(), specs):
        for method in METHODS:
            ys = []
            for ratio in RATIOS:
                text = f'{ratio[0]}:{ratio[1]}'
                row = next(item for item in rows if item['method'] == method and item['geometry'] == spec['name'] and item['ratio'] == text)
                ys.append(row['to_hp_translation_m'] * 1000)
            axis.plot(ratio_labels, ys, marker='o', color=colors[method], label=method)
        axis.set_title(spec['kind'].replace('_', ' '))
        axis.set_ylabel('error to HP (mm)')
        axis.grid(True, alpha=0.3)
    axes[0, 0].legend(frameon=False)
    fig.suptitle('Held-out pose error to the HP target, seed 2, fresh points')
    fig.tight_layout()
    fig.savefig(plot_dir / 'pose_error_to_hp.png', dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    conflicts = [spec for spec in specs if spec['kind'] != 'compatible']
    for axis, spec in zip(axes, conflicts):
        for method in METHODS:
            ys = []
            for ratio in RATIOS:
                text = f'{ratio[0]}:{ratio[1]}'
                row = next(item for item in rows if item['method'] == method and item['geometry'] == spec['name'] and item['ratio'] == text)
                ys.append(row['toward_cp_fraction'])
            axis.plot(ratio_labels, ys, marker='o', color=colors[method], label=method)
        axis.set_title(spec['kind'].replace('_', ' '))
        axis.set_ylabel('fraction toward CP')
        axis.set_ylim(-0.05, 1.05)
        axis.grid(True, alpha=0.3)
    axes[0].legend(frameon=False)
    fig.suptitle('HP-to-CP fraction on the three conflicting geometries')
    fig.tight_layout()
    fig.savefig(plot_dir / 'toward_cp_by_ratio.png', dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(specs))
    width = 0.25
    for index, method in enumerate(METHODS):
        counts = []
        for spec in specs:
            block = [row for row in rows if row['method'] == method and row['geometry'] == spec['name']]
            counts.append(sum(_as_bool(row['admissible_capability']) for row in block))
        ax.bar(x + (index - 1) * width, counts, width, label=method, color=colors[method])
    ax.set_xticks(x)
    ax.set_xticklabels([spec['kind'].replace('_', ' ') for spec in specs])
    ax.set_ylabel('admissible successes out of 3 ratios')
    ax.set_ylim(0, 3.4)
    ax.legend(frameon=False)
    ax.set_title('Capability-admissible transfer by geometry')
    fig.tight_layout()
    fig.savefig(plot_dir / 'admissible_by_geometry.png', dpi=140)
    plt.close(fig)


def _markdown(rows):
    protocol_row = json.loads((OUT / 'protocol.json').read_text())
    lines = [
        '# Chamfer held-out pilot',
        '',
        'Thirty-six alignments: three objectives, four geometries, three fresh point-count ratios, sampling seed 2. These are four geometries, not 36 independent cases. The development sweep was not rerun.',
        '',
        '## Method',
        '',
        'Objectives are the implementations in `mugrack/chamfer_costs.py` and `psw_density_alignment.py`. `original` is the upstream unsquared, label-pooled cost. `part` is unsquared Chamfer with equal weight on the cup and the handle. `squared_part` squares the distance and uses that same part average. Adam, learning rate 0.01, 100 steps, 180 initial rotations, and optimizer seed 1234 are unchanged. Per-axis scale is trained and then discarded from the pose.',
        '',
        'Sampling is `resample` from `mugrack/density.py`: the sparser part has 48 fresh points and the denser part has 48 times the ratio. Ratios are cup:handle 1:5, 1:1, and 5:1. Seed 2 was not used in the 720.',
        '',
        'Physical success uses `mugrack/capability.py` unchanged. A 15 s rollout is followed by two 15 s branches from that terminal state: remove `rack_base`, then remove `rack_base` and the intended peg. The window is the last 0.6 s. Passes require peg contact above 0.20, floor contact below 0.05, base-removed drop at most 0.05 m and slide at most 0.04 m, and peg-removed drop at least 0.03 m or floor contact at least 0.05. Admissible success also requires initial penetration no deeper than 4 mm. The 60% load rule is not the decision.',
        '',
        'Error is the rigid distance from the predicted pose to T_HP. The fraction toward CP is the same projection used in the development analysis. It is undefined when HP and CP coincide.',
        '',
        '## Geometries',
        '',
        'Chosen from the section-8 list and the catalog by the HP–CP gap only. Development conditions, seeds 0 and 1, and the development clouds were excluded. No physical outcome was consulted.',
        '',
        '| Geometry | Kind | HP vs CP |',
        '| --- | --- | --- |',
    ]
    for item in protocol_row['geometries']:
        lines.append(
            f"| `{item['name']}` | {item['kind']} | {item['hp_vs_cp_translation_m']*1000:.2f} mm, {item['hp_vs_cp_rotation_deg']:.3f}° |"
        )
    lines.extend(['', 'Leakage audit: pilot names found in `results/chamfer_density_v3/runs/`: '
                  + str(protocol_row['leakage_audit']['pilot_names_found_in_development_runs']) + '.', ''])
    lines.append('## References')
    lines.append('')
    for spec in geometries():
        for label in ('HP', 'CP'):
            path = PHYSICS / f'ref__{spec["name"]}__{label}.json'
            if not path.exists():
                continue
            row = json.loads(path.read_text())
            lines.append(
                f"- `{spec['name']}` {label}: original hang {row['original_hanging']}, "
                f"capability {row['capability']}, admissible {row['admissible_capability']}, "
                f"penetration {row['initial_min_dist_m']}, flag `{row['flag']}`."
            )
    lines.extend(['', '## Results', ''])
    lines.append('| Method | Admissible | Capability hang | Original hang | Opt. failures | 180° flips | Median error to HP | Worst error to HP | Worst rotation |')
    lines.append('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for method in METHODS:
        subset = [row for row in rows if row['method'] == method]
        trans = [row['to_hp_translation_m'] * 1000 for row in subset]
        rot = [row['to_hp_rotation_deg'] for row in subset]
        mid = len(trans) // 2
        ordered_t = sorted(trans)
        median_t = 0.5 * (ordered_t[mid - 1] + ordered_t[mid]) if len(ordered_t) % 2 == 0 else ordered_t[mid]
        lines.append(
            f"| `{method}` | {sum(_as_bool(r['admissible_capability']) for r in subset)}/12 | "
            f"{sum(_as_bool(r['capability']) for r in subset)}/12 | "
            f"{sum(_as_bool(r['original_hanging']) for r in subset)}/12 | "
            f"{sum(_as_bool(r['optimization_failure']) for r in subset)} | "
            f"{sum(_as_bool(r['flip_180']) for r in subset)} | "
            f"{median_t:.2f} mm | {max(trans):.2f} mm | {max(rot):.2f}° |"
        )
    lines.extend(['', 'Counts are 12 alignments on 4 geometries. They are not a 12-geometry sample.', ''])
    lines.append('### By geometry, admissible out of 3 ratios')
    lines.append('')
    lines.append('| Geometry | original | part | squared_part |')
    lines.append('| --- | --- | --- | --- |')
    for spec in geometries():
        cells = []
        for method in METHODS:
            block = [row for row in rows if row['method'] == method and row['geometry'] == spec['name']]
            cells.append(str(sum(_as_bool(row['admissible_capability']) for row in block)))
        lines.append(f"| `{spec['name']}` | {' | '.join(cells)} |")
    lines.extend(['', '### Cases where the objective changes admissible success', ''])
    any_diff = False
    for spec in geometries():
        for ratio in RATIOS:
            text = f'{ratio[0]}:{ratio[1]}'
            block = [row for row in rows if row['geometry'] == spec['name'] and row['ratio'] == text]
            flags = {row['method']: _as_bool(row['admissible_capability']) for row in block}
            if len(set(flags.values())) == 1:
                continue
            any_diff = True
            detail = ', '.join(
                f"{row['method']} adm {flags[row['method']]} err {row['to_hp_translation_m']*1000:.1f} mm "
                f"rot {row['to_hp_rotation_deg']:.1f}° pen {row['initial_penetration_m']}"
                for row in block
            )
            lines.append(f"- `{spec['name']}` {text}: {detail}")
    if not any_diff:
        lines.append('No geometry-ratio cell changes admissible success across the three objectives.')
    lines.extend(['', '### Optimization failures', ''])
    failures = [row for row in rows if _as_bool(row['optimization_failure'])]
    if not failures:
        lines.append('No non-finite pose, determinant failure, rotation above 90° from both targets, or 180° flip.')
    else:
        for row in failures:
            lines.append(
                f"- `{row['config_id']}`: rotation to HP {row['to_hp_rotation_deg']:.2f}°, "
                f"to CP {row['to_cp_rotation_deg']:.2f}°, scale max |s-1| {row['scale_max_abs_dev']:.3f}, "
                f"cost {row['final_cost']}."
            )
    lines.extend([
        '',
        '## Interpretation',
        '',
        'The numbers above are the observations. Whether a larger sweep would repeat them is not known from four geometries.',
        '',
        '## Limitations',
        '',
        'One sampling seed. No duplicate-point mode, so this pilot does not retest the copy-bias result. Scale is trained and discarded; a large scale on a failure is an association, not a demonstrated cause, because no fixed-scale control was added. The reference labels for the capability detector remain an agent review. Chamfer here is still oracle geometry, not the learned warp model.',
        '',
    ])
    (OUT / 'PSW_CHAMFER_HELDOUT_PILOT_V1.md').write_text('\n'.join(lines) + '\n')


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else 'protocol'
    if stage == 'protocol':
        protocol()
    elif stage == 'prepare':
        prepare()
    elif stage == 'align':
        align()
    elif stage == 'physics':
        physics()
    elif stage == 'report':
        report()
    else:
        raise SystemExit(f'unknown stage {stage}')


if __name__ == '__main__':
    main()
