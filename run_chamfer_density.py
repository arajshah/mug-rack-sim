#!/usr/bin/env python3
"""Sampling-density baseline for the whole-object alignment step.

    .venv/bin/python run_chamfer_density.py prepare
    .venv-psw/bin/python psw_density_alignment.py
    .venv/bin/python run_chamfer_density.py evaluate
    .venv-psw/bin/python plot_chamfer_density.py

Detector thresholds are unchanged. Earlier result directories are not read
or written except through the shared library code.

Sample files live under results/chamfer_density_v1/samples, with IDs encoding condition, mode, cup-to-handle ratio, and seed.
"""
from __future__ import annotations

import os
os.environ.setdefault('MUJOCO_GL', 'osmesa')

import csv
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from mugrack.density import (
    BASE_POINTS,
    MODES,
    RATIOS,
    SEEDS,
    SKEW_POINTS,
    conditions,
    evaluation_sets,
    kabsch_whole,
    mug_by_name,
    pose_metrics,
    relationship_targets,
    sample_parts,
)
from mugrack.detector import MIN_HEIGHT_M, MAX_FLOOR_CONTACT_FRACTION, MIN_PEG_CONTACT_FRACTION
from mugrack.mug_geom import pose_delta
from mugrack.part_relevance import MAX_PENETRATION_M, mat_to_quat

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'chamfer_density_v1'
SAMPLES = OUT / 'samples'
SCENES = OUT / 'scenes'


def sample_id(condition: str, mode: str, ratio, seed: int) -> str:
    return f'{condition}__{mode}__c{ratio[0]}h{ratio[1]}__s{seed}'


def parse_id(text: str) -> dict:
    condition, mode, ratio, seed = text.split('__')
    cup, handle = ratio[1:].split('h')
    return {'condition': condition, 'mode': mode, 'cup_k': int(cup), 'handle_k': int(handle), 'seed': int(seed[1:])}


def prepare():
    SAMPLES.mkdir(parents=True, exist_ok=True)
    config = {
        'ratios_cup_to_handle': [list(r) for r in RATIOS],
        'modes': list(MODES),
        'seeds': list(SEEDS),
        'base_points_sparse_part': BASE_POINTS,
        'skew_points_per_part': SKEW_POINTS,
        'conditions': [],
        'samples': [],
    }
    kabsch_rows = []
    for condition in conditions():
        targets = relationship_targets(condition)
        geom = targets['geom']
        delta = pose_delta(targets['HP'], targets['CP'])
        config['conditions'].append({
            'name': condition['name'],
            'kind': condition['kind'],
            'mug': geom.as_record(),
            'rack': condition['rack'],
            'T_HP': targets['HP'].tolist(),
            'T_CP': targets['CP'].tolist(),
            'hp_vs_cp_translation_m': delta['translation_m'],
            'hp_vs_cp_rotation_deg': delta['rotation_deg'],
        })
        for mode in MODES:
            for ratio in RATIOS:
                for seed in SEEDS:
                    parts = sample_parts(geom, mode, ratio, seed)
                    sid = sample_id(condition['name'], mode, ratio, seed)
                    np.savez(
                        SAMPLES / f'{sid}.npz',
                        cup=parts['cup'], handle=parts['handle'],
                        t_hp=targets['HP'], t_cp=targets['CP'],
                    )
                    fit = kabsch_whole(parts['cup'], parts['handle'], targets['CP'], targets['HP'])
                    kabsch_rows.append({
                        'sample_id': sid,
                        'transform': fit['transform'].tolist(),
                        'final_cost': fit['objective_sum_sq'],
                        'objective_mean_sq': fit['objective_mean_sq'],
                    })
                    config['samples'].append({
                        'sample_id': sid,
                        'n_cup': int(len(parts['cup'])),
                        'n_handle': int(len(parts['handle'])),
                        'unique_cup': int(parts['unique']['cup']),
                        'unique_handle': int(parts['unique']['handle']),
                    })
        print(f"prepared {condition['name']} HP-vs-CP {delta['translation_m'] * 1000:.1f} mm {delta['rotation_deg']:.2f} deg", flush=True)
    (OUT / 'sampling_configs.json').write_text(json.dumps(config, indent=1) + '\n')
    (OUT / 'kabsch_predictions.json').write_text(json.dumps(kabsch_rows))
    print(f"{len(config['samples'])} samples", flush=True)


def _simulate(job):
    from run_part_relevance_v3 import _release
    key, condition_name, transform = job
    condition = next(c for c in conditions() if c['name'] == condition_name)
    geom = mug_by_name(condition['mug'])
    transform = np.asarray(transform)
    position = transform[:3, 3]
    quat = mat_to_quat(transform[:3, :3])
    path = SCENES / f'{key}.xml'
    result, excessive = _release(path, geom, condition['rack'], position, quat)
    return key, {
        'initial_min_dist_m': result['initial_min_dist'],
        'excessive': bool(excessive),
        'hanging': bool(result['hanging_success']),
        'settled': bool(result['settled']),
        'outcome': result['outcome'],
        'mean_height': float(result['mean_height']),
        'peg_frac': float(result['peg_frac']),
        'floor_frac': float(result['floor_frac']),
        'cup_peg_frac': float(result['cup_peg_frac']),
        'cup_pole_frac': float(result['cup_pole_frac']),
        'final_z': float(result['final_pos'][2]),
    }


def _base_contact(key):
    """Diagnostic only, over the detector window: rack_base contact and vertical load shares.

    The detector rejects floor contact but not contact with the rack's base plate.
    Shares are the mean upward contact force from each rack part divided by the mug weight.
    """
    import mujoco
    from mugrack.detector import SETTLE_WINDOW_S
    model = mujoco.MjModel.from_xml_path(str(SCENES / f'{key}.xml'))
    data = mujoco.MjData(model)
    mug = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'mug')
    weight = float(model.body_subtreemass[mug]) * 9.81
    steps = int(15.0 / model.opt.timestep)
    force = np.zeros(6)
    hits = total = 0
    load = {'rack_base': 0.0, 'peg': 0.0, 'rack_pole': 0.0, 'floor': 0.0}
    for _ in range(steps):
        mujoco.mj_step(model, data)
        if data.time <= 15.0 - SETTLE_WINDOW_S:
            continue
        total += 1
        touched_base = False
        for index in range(data.ncon):
            contact = data.contact[index]
            body1, body2 = model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2]
            if mug not in (body1, body2):
                continue
            other = contact.geom2 if body1 == mug else contact.geom1
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other) or ''
            mujoco.mj_contactForce(model, data, index, force)
            world = contact.frame.reshape(3, 3).T @ force[:3]
            if body1 == mug:
                world = -world
            part = 'peg' if 'peg' in name else name
            if part in load:
                load[part] += float(world[2])
            touched_base = touched_base or name == 'rack_base'
        hits += int(touched_base)
    total = max(1, total)
    return key, {
        'rack_base_frac': hits / total,
        **{f'load_share_{part}': value / total / weight for part, value in load.items()},
    }


def _pose_key(condition: str, transform) -> str:
    values = np.round(np.asarray(transform)[:3, :].ravel(), 7) + 0.0
    digest = hashlib.sha1((condition + repr(values.tolist())).encode()).hexdigest()[:12]
    return f'{condition}__{digest}'


def _write(path: Path, rows: list[dict], fields: list[str]):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def evaluate():
    SCENES.mkdir(parents=True, exist_ok=True)
    config = json.loads((OUT / 'sampling_configs.json').read_text())
    counts = {row['sample_id']: row for row in config['samples']}
    targets = {
        row['name']: {'HP': np.asarray(row['T_HP']), 'CP': np.asarray(row['T_CP']), 'kind': row['kind']}
        for row in config['conditions']
    }
    evals = {c['name']: evaluation_sets(mug_by_name(c['mug'])) for c in conditions()}
    objectives = {'kabsch_local': OUT / 'kabsch_predictions.json', 'psw_chamfer': OUT / 'psw_predictions.json'}
    if (OUT / 'psw_predictions_fixed_scale.json').exists():
        objectives['psw_chamfer_fixed_scale'] = OUT / 'psw_predictions_fixed_scale.json'
    predictions = {}
    for objective, path in objectives.items():
        if not path.exists():
            print(f'missing {path.name}; {objective} skipped', flush=True)
            continue
        predictions[objective] = {row['sample_id']: row for row in json.loads(path.read_text())}

    alignment_rows = []
    jobs = {}
    for objective, rows in predictions.items():
        for sid, row in rows.items():
            meta = parse_id(sid)
            target = targets[meta['condition']]
            transform = np.asarray(row['transform'])
            base_id = sample_id(meta['condition'], meta['mode'], (1, 1), meta['seed'])
            baseline = np.asarray(rows[base_id]['transform']) if base_id in rows else None
            metrics = pose_metrics(transform, target['HP'], target['CP'], baseline, evals[meta['condition']])
            quat = mat_to_quat(transform[:3, :3])
            key = _pose_key(meta['condition'], transform)
            jobs[key] = (key, meta['condition'], transform.tolist())
            alignment_rows.append({
                'objective': objective,
                'sample_id': sid,
                'condition': meta['condition'],
                'kind': target['kind'],
                'mode': meta['mode'],
                'ratio': f"{meta['cup_k']}:{meta['handle_k']}",
                'log_cup_to_handle': float(np.log10(meta['cup_k'] / meta['handle_k'])),
                'seed': meta['seed'],
                'n_cup': counts[sid]['n_cup'],
                'n_handle': counts[sid]['n_handle'],
                'unique_cup': counts[sid]['unique_cup'],
                'unique_handle': counts[sid]['unique_handle'],
                'pred_x': transform[0, 3], 'pred_y': transform[1, 3], 'pred_z': transform[2, 3],
                'pred_qw': quat[0], 'pred_qx': quat[1], 'pred_qy': quat[2], 'pred_qz': quat[3],
                'objective_value': row['final_cost'],
                'psw_scale': '' if 'scale' not in row else ' '.join(f'{v:.4f}' for v in row['scale']),
                'pose_key': key,
                **metrics,
            })
    print(f'{len(alignment_rows)} alignment rows, {len(jobs)} distinct poses to simulate', flush=True)
    cache_path = OUT / 'simulation_cache.json'
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [job for key, job in jobs.items() if key not in cache]
    with Pool(10) as pool:
        for index, (key, result) in enumerate(pool.imap_unordered(_simulate, todo), 1):
            cache[key] = result
            if index % 50 == 0 or index == len(todo):
                cache_path.write_text(json.dumps(cache))
                print(f'simulated {index}/{len(todo)}', flush=True)
    cache_path.write_text(json.dumps(cache))
    base_path = OUT / 'base_contact_cache.json'
    base_cache = json.loads(base_path.read_text()) if base_path.exists() else {}
    missing = [key for key in jobs if key not in base_cache]
    with Pool(10) as pool:
        for key, diag in pool.imap_unordered(_base_contact, missing):
            base_cache[key] = diag
    base_path.write_text(json.dumps(base_cache))

    physical_rows = []
    for row in alignment_rows:
        sim = cache[row['pose_key']]
        within = not sim['excessive']
        origin_flag = (
            not sim['hanging']
            and sim['mean_height'] <= MIN_HEIGHT_M
            and sim['peg_frac'] > MIN_PEG_CONTACT_FRACTION
            and sim['floor_frac'] < MAX_FLOOR_CONTACT_FRACTION
        )
        physical_rows.append({
            **{k: row[k] for k in ('objective', 'sample_id', 'condition', 'kind', 'mode', 'ratio', 'log_cup_to_handle', 'seed', 'pose_key')},
            'initial_min_dist_m': '' if sim['initial_min_dist_m'] is None else sim['initial_min_dist_m'],
            'within_penetration_tolerance': within,
            'hanging': sim['hanging'],
            'settled': sim['settled'],
            'outcome': sim['outcome'],
            'admissible_success': within and sim['hanging'],
            'eventual_hanging': sim['hanging'],
            'mean_height': sim['mean_height'],
            'peg_frac': sim['peg_frac'],
            'floor_frac': sim['floor_frac'],
            'cup_peg_frac': sim['cup_peg_frac'],
            'cup_pole_frac': sim['cup_pole_frac'],
            **base_cache[row['pose_key']],
            'diag_peg_supported_hanging': sim['hanging'] and base_cache[row['pose_key']]['load_share_rack_base'] < 0.5,
            'flag_origin_height_only': origin_flag,
            'flag_hanging_with_rack_base_contact': sim['hanging'] and base_cache[row['pose_key']]['rack_base_frac'] > MAX_FLOOR_CONTACT_FRACTION,
            'flag_hanging_not_settled': sim['hanging'] and not sim['settled'],
            'flag_hang_after_penetration': sim['hanging'] and not within,
        })
    align_fields = list(alignment_rows[0].keys())
    for extra in ('vs_balanced_translation_m', 'vs_balanced_rotation_deg'):
        if extra not in align_fields:
            align_fields.append(extra)
    _write(OUT / 'alignment_results.csv', alignment_rows, align_fields)
    _write(OUT / 'physical_results.csv', physical_rows, list(physical_rows[0].keys()))
    print('wrote alignment_results.csv and physical_results.csv', flush=True)


def _video_job(job):
    from mugrack.detector import simulate
    from mugrack.render import fixed_rack_camera, render_video
    label, key = job
    xml = SCENES / f'{key}.xml'
    traced = simulate(xml, 15.0, collect_trace=True, trace_dt=0.1)
    npz = SCENES / f'trace_{key}.npz'
    np.savez(npz, qpos=traced['trace_qpos'])
    out = OUT / 'videos' / f'{label}.mp4'
    render_video(xml, npz, out, camera=fixed_rack_camera(), label=label.replace('_', ' '), stride=2)
    return str(out.name)


def videos():
    with (OUT / 'physical_results.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    picks = []

    def first(**match):
        for row in rows:
            if all(row[k] == v for k, v in match.items()):
                return row
        return None

    for objective in ('kabsch_local', 'psw_chamfer'):
        for ratio in ('1:20', '1:1', '20:1'):
            row = first(objective=objective, condition='conflict_low_handle_high_cup', mode='duplicate', ratio=ratio, seed='0')
            if row:
                picks.append((f"{objective}__low_handle_high_cup__{ratio.replace(':', 'to')}__{row['outcome']}", row['pose_key']))
    for flag, limit in (
        ('flag_origin_height_only', 3),
        ('flag_hanging_not_settled', 3),
        ('flag_hang_after_penetration', 2),
        ('flag_hanging_with_rack_base_contact', 2),
    ):
        seen = set()
        for row in rows:
            if row[flag] == 'True' and row['pose_key'] not in seen and len(seen) < limit:
                seen.add(row['pose_key'])
                picks.append((f"flag_{flag[5:]}__{row['objective']}__{row['condition']}__{row['mode']}__{row['ratio'].replace(':', 'to')}", row['pose_key']))
    unique = {}
    for label, key in picks:
        unique.setdefault(label, key)
    with Pool(6) as pool:
        made = pool.map(_video_job, list(unique.items()))
    (OUT / 'videos' / 'index.json').write_text(json.dumps(dict(zip(made, unique.values())), indent=1) + '\n')
    print('\n'.join(made))


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    if command == 'prepare':
        prepare()
    elif command == 'evaluate':
        evaluate()
    elif command == 'videos':
        videos()
    else:
        raise SystemExit('usage: run_chamfer_density.py prepare|evaluate|videos')
