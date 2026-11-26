#!/usr/bin/env python3
"""Stage 1: support-aware hanging detector, validation dataset and evaluation.

    .venv/bin/python run_support_detector.py build      # cases + scenes + dev/held-out split
    .venv/bin/python run_support_detector.py measure    # original detector + support + counterfactuals
    .venv/bin/python run_support_detector.py sheets     # unlabeled review frames
    (agent review -> results/support_detector_v1/review_labels.csv)
    .venv/bin/python run_support_detector.py evaluate   # dev threshold choice, freeze, held-out
    .venv/bin/python run_support_detector.py videos

Each case's measurement is saved under measurements/ so interrupted runs resume.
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

from mugrack.density import mug_by_name
from mugrack.mug_geom import hole_center
from mugrack.part_relevance import nominal_spec, peg_endpoints
from mugrack.scene import write_scene
from mugrack.spatial import euler_quat, pose_through_local_point

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'support_detector_v1'
SCENES = OUT / 'scenes'
MEAS = OUT / 'measurements'
BASE_TOP = 0.0125


def rack(name, **kwargs):
    return {**nominal_spec(), 'name': name, **kwargs}


RACKS = {
    'nominal': nominal_spec(),
    'peg_up25': rack('peg_up25', peg_dz=0.025),
    'peg_dn30': rack('peg_dn30', peg_dz=-0.03),
    'peg_dn60': rack('peg_dn60', peg_dz=-0.06),
    'peg_dn90': rack('peg_dn90', peg_dz=-0.09),
    'peg_long': rack('peg_long', peg_length_scale=1.3),
    'peg_short': rack('peg_short', peg_length_scale=0.8),
    'peg_tilt_up8': rack('peg_tilt_up8', peg_angle_deg=-8.0),
    'pole_thick': rack('pole_thick', pole_radius=0.05),
    'peg_steep_dn30': rack('peg_steep_dn30', peg_angle_deg=30.0),
    'peg_steep_dn45': rack('peg_steep_dn45', peg_angle_deg=45.0),
    'peg_long15_dn50': rack('peg_long15_dn50', peg_length_scale=1.5, peg_dz=-0.05),
    'peg_long15_dn70': rack('peg_long15_dn70', peg_length_scale=1.5, peg_dz=-0.07),
    'peg_long15_dn90': rack('peg_long15_dn90', peg_length_scale=1.5, peg_dz=-0.09),
}


def supplementary_cases() -> list[dict]:
    """Added after the threshold was frozen, to cover low hangs away from the base. Held-out only."""
    out = []
    for rack_name in ('peg_long15_dn50', 'peg_long15_dn70', 'peg_long15_dn90'):
        for t in (0.8, 0.95):
            pose = _hole_pose(mug_by_name('nominal'), RACKS[rack_name], t)
            out.append({
                'case_id': f'supp_low_{len(out):02d}', 'intent': 'low_height_supplement', 'mug': 'nominal',
                'rack': rack_name, 'position': [float(v) for v in pose[0]], 'quat': [float(v) for v in pose[1]],
                'note': 'added after freeze', 'split': 'heldout_supplement',
            })
    return out


def write_case_scene(path: Path, geom, rack_spec: dict, position, quat) -> Path:
    kwargs = {'show_collision': True}
    start, end = peg_endpoints(rack_spec)
    kwargs['peg_endpoints'] = {'rack_peg_x_pos': (start, end)}
    kwargs['pole_radius'] = float(rack_spec.get('pole_radius', 0.0375))
    if not geom.is_nominal:
        kwargs['mug'] = geom.scene_dict()
    return write_scene(path, position, quat, **kwargs)


def _hole_pose(geom, rack_spec, t, dy=0.0, dz=0.0, yaw=0.0, pitch=0.0, roll=0.0):
    hole = hole_center(geom)
    pegs = {'rack_peg_x_pos': peg_endpoints(rack_spec)}
    return pose_through_local_point('rack_peg_x_pos', t, hole[1] + dy, hole[2] + dz, yaw, pitch, roll, pegs=pegs)


def _upright_on_base(geom, angle_deg, radius, tilt_deg=0.0):
    angle = np.deg2rad(angle_deg)
    bottom = geom.cup_center[2] - geom.cup_half
    position = np.array([radius * np.cos(angle), radius * np.sin(angle), BASE_TOP - bottom + 0.0005])
    # Handle (local +y) pointing radially outward; optional tilt toward the pole.
    quat = euler_quat(angle_deg - 90.0, 0.0, -tilt_deg)
    return position, quat


def cases() -> list[dict]:
    """Constructed before any measurement. ``intent`` is the design intent, not a label."""
    out = []

    def add(intent, mug, rack_name, pose, note=''):
        index = sum(1 for c in out if c['intent'] == intent)
        out.append({
            'case_id': f'{intent}_{index:02d}', 'intent': intent, 'mug': mug, 'rack': rack_name,
            'position': [float(v) for v in pose[0]], 'quat': [float(v) for v in pose[1]], 'note': note,
        })

    hang_pairs = [
        ('nominal', 'nominal'), ('nominal', 'peg_up25'), ('nominal', 'peg_long'), ('nominal', 'peg_short'),
        ('nominal', 'peg_tilt_up8'), ('nominal', 'pole_thick'), ('cup_radius_0.070', 'nominal'),
        ('cup_half_0.125', 'nominal'), ('opening_1.20', 'nominal'), ('handle_dz_-0.025', 'nominal'),
        ('handle_dz_+0.015', 'nominal'), ('low_handle_high_cup', 'nominal'), ('handle_radius_0.008', 'nominal'),
    ]
    for mug, rack_name in hang_pairs:
        for t in (0.6, 0.75):
            add('clear_hang', mug, rack_name, _hole_pose(mug_by_name(mug), RACKS[rack_name], t))
    for mug, rack_name in (('nominal', 'nominal'), ('nominal', 'peg_long'), ('cup_radius_0.070', 'nominal'), ('opening_1.20', 'nominal')):
        for roll in (-60.0, -40.0, 40.0):
            add('swing', mug, rack_name, _hole_pose(mug_by_name(mug), RACKS[rack_name], 0.7, roll=roll), f'roll {roll}')
    for mug in ('nominal', 'cup_half_0.085'):
        for rack_name in ('peg_dn30', 'peg_dn60', 'peg_dn90'):
            add('low_height', mug, rack_name, _hole_pose(mug_by_name(mug), RACKS[rack_name], 0.7))
    for mug in ('nominal', 'cup_radius_0.070'):
        for angle in (45.0, 135.0, 225.0):
            for radius in (0.12, 0.10):
                add('base_rest', mug, 'nominal', _upright_on_base(mug_by_name(mug), angle, radius))
    for mug in ('handle_dz_+0.025', 'handle_dz_+0.040', 'raised_handle_extended'):
        for t in (0.6, 0.75):
            add('mixed', mug, 'nominal', _hole_pose(mug_by_name(mug), RACKS['nominal'], t))
    add('mixed', 'nominal', 'peg_dn90', _hole_pose(mug_by_name('nominal'), RACKS['peg_dn90'], 0.55))
    add('mixed', 'cup_half_0.125', 'peg_dn60', _hole_pose(mug_by_name('cup_half_0.125'), RACKS['peg_dn60'], 0.7))
    for angle in (45.0, 135.0, 225.0, 315.0):
        for tilt in (12.0, 20.0):
            geom = mug_by_name('nominal')
            add('trunk_lean', 'nominal', 'nominal', _upright_on_base(geom, angle, 0.118, tilt), f'tilt {tilt}')
    for mug in ('nominal', 'cup_radius_0.070'):
        for t in (0.6, 0.75):
            add('outside_peg', mug, 'nominal', _hole_pose(mug_by_name(mug), RACKS['nominal'], t, dy=0.065), 'peg outside the loop')
            add('outside_peg', mug, 'nominal', _hole_pose(mug_by_name(mug), RACKS['nominal'], t, dz=0.07), 'peg above the loop')
    for t in (0.5, 0.8):
        geom = mug_by_name('nominal')
        start, end = peg_endpoints(RACKS['nominal'])
        point = start + t * (end - start)
        bottom = geom.cup_center[2] - geom.cup_half
        add('cup_on_peg', 'nominal', 'nominal', (point + np.array([0.0, 0.0, 0.0125 - bottom + 0.001]), np.array([1.0, 0, 0, 0])))
        add('cup_on_peg', 'nominal', 'nominal', (point + np.array([0.0, 0.03, 0.0125 - bottom + 0.001]), euler_quat(0, 0, 10)))
    for mug in ('nominal', 'handle_dz_+0.025', 'cup_radius_0.070'):
        add('floor', mug, 'nominal', (np.array([0.42, -0.102, 0.128]), np.array([1.0, 0, 0, 0])))
        add('floor', mug, 'nominal', (np.array([0.0, 0.26, 0.003]), euler_quat(30, 0, 0)))
    for rack_name in ('peg_steep_dn30', 'peg_steep_dn45'):
        for t in (0.5, 0.8):
            add('transient', 'nominal', rack_name, _hole_pose(mug_by_name('nominal'), RACKS[rack_name], t))
    for t in (0.55, 0.8):
        add('transient', 'nominal', 'nominal', _hole_pose(mug_by_name('nominal'), RACKS['nominal'], t, dz=-0.03, roll=70.0), 'tipped through the loop')
    return out


def split(case_list: list[dict]) -> dict:
    """Stratified by intent, ordered by a hash of the case id. Fixed before measurement."""
    assignment = {}
    by_intent = {}
    for case in case_list:
        by_intent.setdefault(case['intent'], []).append(case['case_id'])
    for intent, ids in by_intent.items():
        ordered = sorted(ids, key=lambda cid: hashlib.sha1(cid.encode()).hexdigest())
        for index, cid in enumerate(ordered):
            assignment[cid] = 'dev' if index % 2 == 0 else 'heldout'
    return assignment


def build():
    SCENES.mkdir(parents=True, exist_ok=True)
    case_list = cases()
    assignment = split(case_list)
    for case in case_list:
        case['split'] = assignment[case['case_id']]
        geom = mug_by_name(case['mug'])
        write_case_scene(SCENES / f"{case['case_id']}.xml", geom, RACKS[case['rack']], case['position'], case['quat'])
    (OUT / 'cases.json').write_text(json.dumps(case_list, indent=1) + '\n')
    counts = {}
    for case in case_list:
        counts.setdefault(case['intent'], {'dev': 0, 'heldout': 0})[case['split']] += 1
    print(json.dumps(counts, indent=1))
    print(len(case_list), 'cases')


def _measure_case(case_id):
    from mugrack.detector import simulate
    from mugrack.support import measure
    target = MEAS / f'{case_id}.json'
    if target.exists():
        return case_id
    xml = SCENES / f'{case_id}.xml'
    original = simulate(xml, 15.0)
    support = measure(xml, 15.0)
    row = {
        'case_id': case_id,
        'initial_min_dist_m': original['initial_min_dist'],
        'orig_hanging': bool(original['hanging_success']),
        'orig_hanging_failed': '|'.join(original['hanging_failed_criteria']),
        'orig_settled': bool(original['settled']),
        'orig_outcome': original['outcome'],
        'mean_height': original['mean_height'],
        'peg_frac': original['peg_frac'],
        'floor_frac': original['floor_frac'],
        'linear_speed': original['linear_speed'],
        'angular_speed': original['angular_speed'],
        'final_z': float(original['final_pos'][2]),
        **support,
    }
    target.write_text(json.dumps(row))
    return case_id


def measure_all(case_ids=None, workers=10):
    MEAS.mkdir(parents=True, exist_ok=True)
    if case_ids is None:
        case_ids = [c['case_id'] for c in json.loads((OUT / 'cases.json').read_text())]
    todo = [cid for cid in case_ids if not (MEAS / f'{cid}.json').exists()]
    with Pool(workers) as pool:
        for index, _cid in enumerate(pool.imap_unordered(_measure_case, todo), 1):
            if index % 20 == 0 or index == len(todo):
                print(f'measured {index}/{len(todo)}', flush=True)


def _strip(job):
    """Final-state panels with only a sequence number. No detector output is drawn."""
    import mujoco
    from mugrack.detector import simulate
    from mugrack.render import _apply_qpos, _camera, _grab, _stamp, make_renderer
    number, xml = job
    traced = simulate(xml, 15.0, collect_trace=True, trace_dt=0.5)
    qpos = traced['trace_qpos']
    model = mujoco.MjModel.from_xml_path(str(xml))
    renderer = make_renderer(model, 220, 165)
    data = mujoco.MjData(model)
    panels = []
    try:
        final = qpos[-1]
        for azimuth, distance, elevation in ((115.0, 0.42, -15.0), (25.0, 0.42, -15.0)):
            camera = mujoco.MjvCamera()
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            camera.lookat[:] = [final[0], final[1], max(0.05, final[2] + 0.05)]
            camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
            _apply_qpos(model, data, final)
            panels.append(_grab(renderer, data, camera))
        _apply_qpos(model, data, final)
        panels.append(_grab(renderer, data, _camera(final[:3])))
    finally:
        renderer.close()
    strip = np.concatenate(panels, axis=1)
    _stamp(strip, f'{number:02d}')
    return number, strip


def sheets(per_sheet=12):
    from mugrack.render import write_png
    case_list = json.loads((OUT / 'cases.json').read_text())
    jobs = [(index, SCENES / f"{case['case_id']}.xml") for index, case in enumerate(case_list)]
    with Pool(8) as pool:
        strips = dict(pool.map(_strip, jobs))
    sheet_dir = OUT / 'review_sheets'
    sheet_dir.mkdir(parents=True, exist_ok=True)
    index = {}
    for start in range(0, len(jobs), per_sheet):
        numbers = list(range(start, min(start + per_sheet, len(jobs))))
        rows = []
        for pair in range(0, len(numbers), 2):
            left = strips[numbers[pair]]
            right = strips[numbers[pair + 1]] if pair + 1 < len(numbers) else np.full_like(left, 255)
            rows.append(np.concatenate([left, np.full((left.shape[0], 8, 3), 255, np.uint8), right], axis=1))
        sheet = np.concatenate([np.concatenate([row, np.full((6, row.shape[1], 3), 255, np.uint8)], axis=0) for row in rows], axis=0)
        name = f'sheet_{start // per_sheet:02d}.png'
        write_png(sheet_dir / name, sheet)
        index[name] = {f'{n:02d}': case_list[n]['case_id'] for n in numbers}
    (sheet_dir / 'index.json').write_text(json.dumps(index, indent=1) + '\n')
    print(f'{len(index)} sheets')


VIDEO_CASES = (
    'clear_hang_00', 'swing_10', 'base_rest_00', 'mixed_01', 'mixed_07', 'clear_hang_21',
    'floor_00', 'transient_00', 'low_height_04', 'supp_low_02',
)


def _video(case_id):
    from mugrack.detector import simulate
    from mugrack.render import fixed_rack_camera, render_video
    xml = SCENES / f'{case_id}.xml'
    traced = simulate(xml, 15.0, collect_trace=True, trace_dt=0.1)
    npz = MEAS / f'trace_{case_id}.npz'
    np.savez(npz, qpos=traced['trace_qpos'])
    out = OUT / 'videos' / f'{case_id}.mp4'
    render_video(xml, npz, out, camera=fixed_rack_camera(), label=case_id.replace('_', ' '), stride=2)
    return out.name


def videos():
    with Pool(6) as pool:
        print('\n'.join(pool.map(_video, VIDEO_CASES)))


TAUS = [round(0.05 * k, 2) for k in range(1, 20)]
REF_PEG_NECESSARY_M = 0.02
REF_PEG_UNNEEDED_M = 0.01


def reference_label(visual: str, m: dict) -> tuple[str, str]:
    """Fixed before measurements were inspected. Not a detector; combines review and counterfactuals."""
    drop_pegs = m['cf_no_pegs_drop_m']
    if visual == 'hang':
        if drop_pegs < REF_PEG_NECESSARY_M:
            return 'ambiguous', 'visual hang but removing pegs drops < 2 cm'
        if m['touch_frac_base'] > 0 or m['touch_frac_floor'] > 0:
            return 'ambiguous', 'visual hang with base or floor contact in the window'
        return 'hang', ''
    if visual == 'rest':
        if drop_pegs >= REF_PEG_UNNEEDED_M:
            return 'ambiguous', 'visual rest but removing pegs drops >= 1 cm'
        return 'not_hang', ''
    return 'ambiguous', f'visual {visual}'


def support_detector(m: dict, tau: float, use_height: bool = False) -> bool:
    """Provisional support-aware hanging check over the detector window."""
    from mugrack.detector import MAX_FLOOR_CONTACT_FRACTION, MIN_HEIGHT_M, MIN_PEG_CONTACT_FRACTION
    ok = (
        m['share_handle_peg'] >= tau
        and m['peg_frac'] > MIN_PEG_CONTACT_FRACTION
        and m['floor_frac'] < MAX_FLOOR_CONTACT_FRACTION
    )
    if use_height:
        ok = ok and m['mean_height'] > MIN_HEIGHT_M
    return bool(ok)


def _confusion(rows, predict):
    tp = sum(1 for r in rows if r['reference'] == 'hang' and predict(r))
    fn = sum(1 for r in rows if r['reference'] == 'hang' and not predict(r))
    fp = sum(1 for r in rows if r['reference'] == 'not_hang' and predict(r))
    tn = sum(1 for r in rows if r['reference'] == 'not_hang' and not predict(r))
    n = tp + fn + fp + tn
    return {
        'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn, 'n': n,
        'accuracy': (tp + tn) / n if n else None,
        'precision': tp / (tp + fp) if tp + fp else None,
        'recall': tp / (tp + fn) if tp + fn else None,
        'specificity': tn / (tn + fp) if tn + fp else None,
        'balanced_accuracy': 0.5 * ((tp / (tp + fn) if tp + fn else 0) + (tn / (tn + fp) if tn + fp else 0)),
    }


def load_rows():
    case_list = json.loads((OUT / 'cases.json').read_text())
    with (OUT / 'review_labels.csv').open() as handle:
        visual = {row['case_id']: row['visual_label'] for row in csv.DictReader(handle)}
    rows = []
    for case in case_list:
        m = json.loads((MEAS / f"{case['case_id']}.json").read_text())
        ref, reason = reference_label(visual[case['case_id']], m)
        rows.append({**case, **m, 'visual_label': visual[case['case_id']], 'reference': ref, 'reference_reason': reason})
    return rows


def evaluate():
    rows = load_rows()
    dev = [r for r in rows if r['split'] == 'dev' and r['reference'] != 'ambiguous']
    sweep = []
    for use_height in (False, True):
        for tau in TAUS:
            stats = _confusion(dev, lambda r, t=tau, h=use_height: support_detector(r, t, h))
            sweep.append({'split': 'dev', 'use_height': use_height, 'tau': tau, **stats})
    best = max(s['balanced_accuracy'] for s in sweep if not s['use_height'])
    tied = [s['tau'] for s in sweep if not s['use_height'] and s['balanced_accuracy'] == best]
    frozen_tau = tied[len(tied) // 2]
    frozen = {
        'rule': 'share_handle_peg >= tau and peg_frac > 0.20 and floor_frac < 0.05 (no origin-height test)',
        'tau': frozen_tau,
        'dev_best_balanced_accuracy': best,
        'dev_tied_taus': tied,
        'tie_rule': 'median of the tied thresholds',
        'window_s': 0.6,
        'frozen_before_heldout': True,
    }
    (OUT / 'frozen_detector.json').write_text(json.dumps(frozen, indent=1) + '\n')
    print('frozen', frozen, flush=True)

    held = [r for r in rows if r['split'] == 'heldout' and r['reference'] != 'ambiguous']
    for tau in TAUS:
        for use_height in (False, True):
            stats = _confusion(held, lambda r, t=tau, h=use_height: support_detector(r, t, h))
            sweep.append({'split': 'heldout', 'use_height': use_height, 'tau': tau, **stats})
    summary = {}
    for split_name, subset in (('dev', dev), ('heldout', held)):
        summary[split_name] = {
            'original': _confusion(subset, lambda r: r['orig_hanging']),
            'support_frozen': _confusion(subset, lambda r: support_detector(r, frozen_tau)),
            'support_frozen_with_height': _confusion(subset, lambda r: support_detector(r, frozen_tau, True)),
        }
    (OUT / 'validation_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    with (OUT / 'threshold_sweep.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sweep[0].keys()))
        writer.writeheader()
        writer.writerows(sweep)
    fields = [
        'case_id', 'split', 'intent', 'mug', 'rack', 'visual_label', 'reference', 'reference_reason',
        'orig_hanging', 'orig_hanging_failed', 'orig_settled', 'support_hanging_frozen',
        'mean_height', 'peg_frac', 'floor_frac', 'initial_min_dist_m',
        'share_handle_peg', 'share_cup_peg', 'share_pole', 'share_base', 'share_floor', 'share_other',
        'normal_share_handle_peg', 'abs_share_handle_peg', 'touch_frac_handle_peg', 'touch_frac_base', 'touch_frac_pole',
        'hp_share_persist_frac', 'total_support_share', 'expected_total_share',
        'cf_no_pegs_drop_m', 'cf_no_base_drop_m', 'cf_no_pole_drop_m', 'linear_speed', 'angular_speed',
    ]
    for row in rows:
        row['support_hanging_frozen'] = support_detector(row, frozen_tau)
    with (OUT / 'validation_cases.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    if command == 'evaluate':
        evaluate()
        raise SystemExit
    if command == 'videos':
        videos()
        raise SystemExit
    if command == 'supplement':
        extra = supplementary_cases()
        for case in extra:
            write_case_scene(SCENES / f"{case['case_id']}.xml", mug_by_name(case['mug']), RACKS[case['rack']], case['position'], case['quat'])
        (OUT / 'supplementary_cases.json').write_text(json.dumps(extra, indent=1) + '\n')
        measure_all([c['case_id'] for c in extra])
        from mugrack.render import write_png
        with Pool(6) as pool:
            strips = pool.map(_strip, [(90 + i, SCENES / f"{c['case_id']}.xml") for i, c in enumerate(extra)])
        sheet = np.concatenate([s for _n, s in strips], axis=0)
        write_png(OUT / 'review_sheets' / 'supplement.png', sheet)
        raise SystemExit

    if command == 'build':
        build()
    elif command == 'measure':
        measure_all()
    elif command == 'sheets':
        sheets()
    else:
        raise SystemExit('usage: run_support_detector.py build|measure|sheets|evaluate|videos')
