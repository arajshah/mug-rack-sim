"""Seeded initial placements for the hanging detector.

Categories describe how the placement was constructed. They are not outcome
labels. ``baseline_success`` and ``baseline_miss`` use the original scene
files unchanged.
Generated placements are screened for excessive initial contact penetration.
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from mugrack.detector import THRESHOLDS, initial_min_contact_dist
from mugrack.scene import ROOT, build_scene_xml, write_scene
from mugrack.spatial import (
    HOLE_CENTER_LOCAL,
    analyze_pose,
    euler_quat,
    identity_quat,
    pose_through_local_point,
)

SEED = 20261117
SIM_SECONDS = 15.0
N_TRIALS = 40
MAX_PENETRATION_M = -0.004

# Far placements. ``ensure_obvious_miss`` pushes any pose that still threads a peg.
_MISS_SPECS = [
    dict(pos=(0.55, -0.05, 0.18), yaw=0.0, pitch=0.0, roll=0.0, family='far_side'),
    dict(pos=(0.36, 0.22, 0.16), yaw=0.0, pitch=0.0, roll=0.0, family='far_side'),
    dict(pos=(-0.42, 0.02, 0.22), yaw=0.0, pitch=0.0, roll=0.0, family='far_side'),
    dict(pos=(0.02, -0.50, 0.19), yaw=0.0, pitch=0.0, roll=0.0, family='far_side'),
    dict(pos=(-0.02, 0.50, 0.24), yaw=0.0, pitch=0.0, roll=0.0, family='far_side'),
    dict(pos=(0.62, 0.18, 0.28), yaw=15.0, pitch=0.0, roll=0.0, family='far_turned'),
    dict(pos=(-0.28, -0.36, 0.16), yaw=0.0, pitch=10.0, roll=0.0, family='far_turned'),
    dict(pos=(0.33, -0.28, 0.12), yaw=-20.0, pitch=0.0, roll=5.0, family='far_turned'),
    dict(pos=(0.115, -0.102, 0.128), yaw=180.0, pitch=0.0, roll=0.0, family='handle_reversed'),
    dict(pos=(0.48, -0.102, 0.128), yaw=0.0, pitch=0.0, roll=0.0, family='beyond_tip'),
    dict(pos=(0.115, 0.22, 0.13), yaw=0.0, pitch=0.0, roll=0.0, family='lateral'),
    dict(pos=(0.10, -0.28, 0.14), yaw=0.0, pitch=0.0, roll=0.0, family='lateral'),
    dict(pos=(0.20, 0.20, 0.35), yaw=40.0, pitch=15.0, roll=0.0, family='high_offset'),
]


def _scene_ref(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _py(value):
    if isinstance(value, np.ndarray):
        return [ _py(v) for v in value.tolist() ]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_py(v) for v in value]
    return value


def _penetration(pos, quat) -> float | None:
    xml = build_scene_xml(pos, quat)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    return initial_min_contact_dist(model, data)


def _acceptable_contact(pos, quat) -> bool:
    dist = _penetration(pos, quat)
    return dist is None or dist >= MAX_PENETRATION_M


def _pack(category, family, pos, quat, yaw, pitch, roll, intended_peg, scene=None) -> dict:
    pos = np.asarray(pos, dtype=float)
    quat = np.asarray(quat, dtype=float)
    info = analyze_pose(pos, quat)
    return {
        'category': category,
        'family': family,
        'intended_peg': intended_peg,
        'mug_pos': pos,
        'mug_quat': quat,
        'yaw_deg': float(yaw),
        'pitch_deg': float(pitch),
        'roll_deg': float(roll),
        'analysis': info,
        'initial_min_dist_m': _penetration(pos, quat),
        'scene': scene,
    }


def _sample_until(rng, factory, accept, what: str, tries: int = 80) -> dict:
    last = None
    for _ in range(tries):
        pos, quat, yaw, pitch, roll, family, peg = factory(rng)
        info = analyze_pose(pos, quat)
        last = (info, family)
        if not accept(info):
            continue
        if not _acceptable_contact(pos, quat):
            continue
        return _pack('pending', family, pos, quat, yaw, pitch, roll, peg)
    raise RuntimeError(f'could not sample {what} in {tries} draws; last={last}')


def _clear_factory(peg_name, yaw0):
    def factory(rng):
        t = float(rng.uniform(0.50, 0.76))
        yaw = float(yaw0 + rng.uniform(-5.0, 5.0))
        pitch = float(rng.uniform(-3.0, 3.0))
        roll = float(rng.uniform(-3.0, 3.0))
        local_y = float(rng.uniform(0.095, 0.101))
        local_z = float(rng.uniform(0.112, 0.128))
        pos, quat = pose_through_local_point(peg_name, t, local_y, local_z, yaw, pitch, roll)
        return pos, quat, yaw, pitch, roll, f'clear_{peg_name}', peg_name
    return factory


def _accept_clear(info) -> bool:
    return bool(
        info['threaded']
        and info['clearance_m'] is not None
        and info['clearance_m'] >= 0.0015
        and info['peg_t'] is not None
        and 0.45 <= info['peg_t'] <= 0.82
    )


def _border_factories():
    def near_tip(rng):
        t = float(rng.uniform(0.90, 0.97))
        yaw = float(rng.uniform(-4.0, 4.0))
        pitch = float(rng.uniform(-2.0, 2.0))
        roll = float(rng.uniform(-2.0, 2.0))
        local_y = float(rng.uniform(0.096, 0.101))
        local_z = float(rng.uniform(0.114, 0.126))
        pos, quat = pose_through_local_point('rack_peg_x_pos', t, local_y, local_z, yaw, pitch, roll)
        return pos, quat, yaw, pitch, roll, 'near_tip', 'rack_peg_x_pos'

    def just_off_tip(rng):
        t = float(rng.uniform(1.10, 1.22))
        yaw = float(rng.uniform(-4.0, 4.0))
        pitch = float(rng.uniform(-2.0, 2.0))
        roll = float(rng.uniform(-2.0, 2.0))
        pos, quat = pose_through_local_point(
            'rack_peg_x_pos', t, 0.099, 0.120, yaw, pitch, roll,
        )
        return pos, quat, yaw, pitch, roll, 'just_off_tip', 'rack_peg_x_pos'

    def tight_y(rng):
        t = float(rng.uniform(0.55, 0.72))
        yaw = float(rng.uniform(-3.0, 3.0))
        pitch = float(rng.uniform(-2.0, 2.0))
        roll = float(rng.uniform(-2.0, 2.0))
        if rng.random() < 0.5:
            local_y = float(rng.uniform(0.090, 0.093))
        else:
            local_y = float(rng.uniform(0.103, 0.106))
        local_z = float(rng.uniform(0.116, 0.126))
        pos, quat = pose_through_local_point('rack_peg_x_pos', t, local_y, local_z, yaw, pitch, roll)
        return pos, quat, yaw, pitch, roll, 'tight_clearance', 'rack_peg_x_pos'

    def high_z(rng):
        t = float(rng.uniform(0.55, 0.72))
        yaw = float(rng.uniform(-3.0, 3.0))
        pitch = float(rng.uniform(-2.0, 2.0))
        roll = float(rng.uniform(-2.0, 2.0))
        local_y = float(rng.uniform(0.094, 0.099))
        local_z = float(rng.uniform(0.134, 0.142))
        pos, quat = pose_through_local_point('rack_peg_x_pos', t, local_y, local_z, yaw, pitch, roll)
        return pos, quat, yaw, pitch, roll, 'high_in_hole', 'rack_peg_x_pos'

    def yaw_offset(rng):
        t = float(rng.uniform(0.55, 0.72))
        sign = 1.0 if rng.random() < 0.5 else -1.0
        yaw = float(sign * rng.uniform(14.0, 26.0))
        pitch = float(rng.uniform(-2.0, 2.0))
        roll = float(rng.uniform(-2.0, 2.0))
        local_y = float(rng.uniform(0.096, 0.101))
        local_z = float(rng.uniform(0.114, 0.126))
        pos, quat = pose_through_local_point('rack_peg_x_pos', t, local_y, local_z, yaw, pitch, roll)
        return pos, quat, yaw, pitch, roll, 'yaw_offset', 'rack_peg_x_pos'

    return [near_tip, just_off_tip, tight_y, high_z, yaw_offset]


def _accept_border(family):
    def accept(info):
        clearance = info['clearance_m']
        distance = info['handle_hook_distance_m']
        if family == 'near_tip':
            return bool(info['threaded'] and info['peg_t'] is not None and info['peg_t'] >= 0.88 and clearance >= 0.001)
        if family == 'just_off_tip':
            return bool((not info['threaded']) and distance is not None and 0.004 <= distance <= 0.03)
        if family in ('tight_clearance', 'high_in_hole'):
            return bool(clearance is not None and -0.0025 <= clearance <= 0.0025)
        if family == 'yaw_offset':
            return bool(info['threaded'] and clearance is not None and clearance >= 0.0)
        return False
    return accept


def _obvious_misses() -> list[dict]:
    packed = []
    for spec in _MISS_SPECS:
        pos = np.array(spec['pos'], dtype=float)
        quat = euler_quat(spec['yaw'], spec['pitch'], spec['roll'])
        for _ in range(16):
            info = analyze_pose(pos, quat)
            far = (not info['threaded']) and info['handle_hook_distance_m'] is not None and info['handle_hook_distance_m'] > 0.05
            if far and _acceptable_contact(pos, quat):
                break
            horiz = pos[:2].copy()
            if np.linalg.norm(horiz) < 1e-6:
                horiz = np.array([1.0, 0.0])
            step = 0.04 * horiz / np.linalg.norm(horiz)
            pos = pos.copy()
            pos[:2] = pos[:2] + step
        else:
            raise RuntimeError(f'obvious miss stayed near a peg: {spec}')
        packed.append(_pack(
            'obvious_miss', spec['family'], pos, quat,
            spec['yaw'], spec['pitch'], spec['roll'], '',
        ))
    return packed


def generate_trials(out_dir: Path, seed: int = SEED) -> dict:
    """Write scene files and return the config bundle. Does not simulate."""
    out_dir = Path(out_dir)
    scene_dir = out_dir / 'scenes'
    scene_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    trials = []
    baselines = [
        _pack(
            'baseline_success', 'baseline',
            (0.115, -0.102, 0.128), identity_quat(),
            0.0, 0.0, 0.0, 'rack_peg_x_pos', scene='mug_on_rack.xml',
        ),
        _pack(
            'baseline_miss', 'baseline',
            (0.42, -0.102, 0.128), identity_quat(),
            0.0, 0.0, 0.0, '', scene='mug_miss.xml',
        ),
    ]
    trials.extend(baselines)

    for _ in range(9):
        trial = _sample_until(rng, _clear_factory('rack_peg_x_pos', 0.0), _accept_clear, 'clear +X peg')
        trial['category'] = 'clear_success'
        trials.append(trial)
    for _ in range(2):
        trial = _sample_until(rng, _clear_factory('rack_peg_y_pos', 90.0), _accept_clear, 'clear +Y peg')
        trial['category'] = 'clear_success'
        trials.append(trial)

    trials.extend(_obvious_misses())

    counts = {'near_tip': 3, 'just_off_tip': 3, 'tight_clearance': 3, 'high_in_hole': 2, 'yaw_offset': 3}
    factory_by_family = {}
    for fn in _border_factories():
        # The family name is fixed per factory; read it from a dummy draw's closure via a probe.
        probe = fn(np.random.default_rng(0))
        factory_by_family[probe[5]] = fn
    for family, count in counts.items():
        accept = _accept_border(family)
        for _ in range(count):
            trial = _sample_until(rng, factory_by_family[family], accept, family)
            trial['category'] = 'borderline'
            trials.append(trial)

    if len(trials) != N_TRIALS:
        raise RuntimeError(f'expected {N_TRIALS} trials, built {len(trials)}')

    for index, trial in enumerate(trials):
        trial['trial_id'] = f't{index:03d}'
        if trial['scene'] is None:
            scene_path = scene_dir / f"{trial['trial_id']}.xml"
            write_scene(scene_path, trial['mug_pos'], trial['mug_quat'])
            trial['scene'] = _scene_ref(scene_path)

    bundle = {
        'seed': seed,
        'sim_seconds': SIM_SECONDS,
        'n_trials': len(trials),
        'detector_thresholds': THRESHOLDS,
        'hole_center_local': HOLE_CENTER_LOCAL.tolist(),
        'note': (
            'Thresholds are copied from evaluate.py and were not fit on these trials. '
            'category is a construction stratum, not a ground-truth label.'
        ),
        'trials': _py(trials),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'configs.json').write_text(json.dumps(bundle, indent=2) + '\n')
    return bundle
