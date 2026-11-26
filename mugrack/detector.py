"""Provisional hanging detector.

Thresholds are the ones already in ``evaluate.py``. They were not fit on the
trial set under ``results/``. Changing them after looking at that set would
make the reported accuracy circular.

A free joint's ``qvel`` is linear velocity of the body origin in the world
frame, then angular velocity in the joint frame. The speed is the Euclidean
norm, so the angular frame does not change the value. The mug joint is
addressed by name rather than assumed to occupy ``qvel[:6]``; on the current
scenes it is the only joint, and the two reads match.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

# Frozen. Do not retune on results/nominal or results/geometry.
MIN_HEIGHT_M = 0.05
MAX_LINEAR_SPEED = 0.05
MAX_ANGULAR_SPEED = 0.1
MIN_PEG_CONTACT_FRACTION = 0.20
MAX_FLOOR_CONTACT_FRACTION = 0.05
SETTLE_WINDOW_S = 0.6

THRESHOLDS = {
    'min_height_m': MIN_HEIGHT_M,
    'max_linear_speed': MAX_LINEAR_SPEED,
    'max_angular_speed': MAX_ANGULAR_SPEED,
    'min_peg_contact_fraction': MIN_PEG_CONTACT_FRACTION,
    'max_floor_contact_fraction': MAX_FLOOR_CONTACT_FRACTION,
    'settle_window_s': SETTLE_WINDOW_S,
}


def classify(mean_height, linear_speed, angular_speed, peg_frac, floor_frac) -> tuple[bool, list[str]]:
    """Original detector: hanging support and settling together.

    Passing requires every strict inequality used by the original script.
    A value sitting exactly on a threshold is a failure. Kept as the baseline.
    """
    failed = []
    if mean_height <= MIN_HEIGHT_M:
        failed.append('height')
    if linear_speed >= MAX_LINEAR_SPEED:
        failed.append('linear_speed')
    if angular_speed >= MAX_ANGULAR_SPEED:
        failed.append('angular_speed')
    if peg_frac <= MIN_PEG_CONTACT_FRACTION:
        failed.append('peg_contact')
    if floor_frac >= MAX_FLOOR_CONTACT_FRACTION:
        failed.append('floor_contact')
    return len(failed) == 0, failed


def classify_hanging(mean_height, peg_frac, floor_frac) -> tuple[bool, list[str]]:
    """Support by the rack. Linear and angular velocity are not inputs.

    Handle–peg contact is required. Contact with the pole, the base, or the
    cup against a peg does not count. A value exactly on a threshold fails,
    matching the original inequalities.
    """
    failed = []
    if mean_height <= MIN_HEIGHT_M:
        failed.append('height')
    if peg_frac <= MIN_PEG_CONTACT_FRACTION:
        failed.append('peg_contact')
    if floor_frac >= MAX_FLOOR_CONTACT_FRACTION:
        failed.append('floor_contact')
    return len(failed) == 0, failed


def classify_settled(linear_speed, angular_speed) -> tuple[bool, list[str]]:
    """Motion over the same final window. This is not a hanging decision."""
    failed = []
    if linear_speed >= MAX_LINEAR_SPEED:
        failed.append('linear_speed')
    if angular_speed >= MAX_ANGULAR_SPEED:
        failed.append('angular_speed')
    return len(failed) == 0, failed


def outcome_category(hanging: bool, settled: bool) -> str:
    """One of the four combinations of the two independent checks."""
    if hanging and settled:
        return 'hanging_and_settled'
    if hanging and not settled:
        return 'hanging_not_settled'
    if not hanging and settled:
        return 'not_hanging_settled'
    return 'not_hanging_not_settled'


OUTCOMES = (
    'hanging_and_settled',
    'hanging_not_settled',
    'not_hanging_settled',
    'not_hanging_not_settled',
)


def _geom_name(model, gid) -> str:
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(gid)) or ''


def _contact_flags(model, data, mug_body):
    peg = False
    floor = False
    cup_peg = False
    cup_pole = False
    for j in range(data.ncon):
        contact = data.contact[j]
        a = _geom_name(model, contact.geom1)
        b = _geom_name(model, contact.geom2)
        if ('mug_handle' in a and 'rack_peg' in b) or ('rack_peg' in a and 'mug_handle' in b):
            peg = True
        if (a == 'floor' and model.geom_bodyid[contact.geom2] == mug_body) or (
            b == 'floor' and model.geom_bodyid[contact.geom1] == mug_body
        ):
            floor = True
        pair = (a, b)
        if 'mug_cup' in pair and any('rack_peg' in name for name in pair):
            cup_peg = True
        if 'mug_cup' in pair and 'rack_pole' in pair:
            cup_pole = True
    return peg, floor, cup_peg, cup_pole


def initial_min_contact_dist(model, data) -> float | None:
    """Most negative contact distance after ``mj_forward``. None if no contact.

    Negative means penetration. This is recorded only; it is not a detector input.
    """
    mujoco.mj_forward(model, data)
    if data.ncon == 0:
        return None
    return float(min(data.contact[i].dist for i in range(data.ncon)))


def simulate(xml_path: Path, seconds: float = 4.0, *, collect_trace: bool = False, trace_dt: float = 0.05) -> dict:
    """Step the scene and score the final ``SETTLE_WINDOW_S`` seconds.

    ``mj_forward`` is used on a throwaway ``MjData`` so the recorded initial
    penetration does not alter the state the original loop starts from.
    """
    model = mujoco.MjModel.from_xml_path(str(Path(xml_path).resolve()))
    probe = mujoco.MjData(model)
    pen = initial_min_contact_dist(model, probe)
    data = mujoco.MjData(model)
    mug_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'mug')
    mug_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'mug_free')
    if mug_body < 0 or mug_joint < 0:
        raise ValueError(f'{xml_path} is missing the mug body or mug_free joint')
    dof = int(model.jnt_dofadr[mug_joint])
    qadr = int(model.jnt_qposadr[mug_joint])

    steps = int(seconds / model.opt.timestep)
    heights = []
    linear_speeds = []
    angular_speeds = []
    peg_hits = []
    floor_hits = []
    cup_peg_hits = []
    cup_pole_hits = []
    trace_time = []
    trace_qpos = []
    if collect_trace:
        trace_time.append(0.0)
        trace_qpos.append(np.array(data.qpos[qadr:qadr + 7], dtype=np.float64, copy=True))
        next_trace = trace_dt

    for _ in range(steps):
        mujoco.mj_step(model, data)
        if data.time > seconds - SETTLE_WINDOW_S:
            peg, floor, cup_peg, cup_pole = _contact_flags(model, data, mug_body)
            heights.append(float(data.xpos[mug_body, 2]))
            linear_speeds.append(float(np.linalg.norm(data.qvel[dof:dof + 3])))
            angular_speeds.append(float(np.linalg.norm(data.qvel[dof + 3:dof + 6])))
            peg_hits.append(peg)
            floor_hits.append(floor)
            cup_peg_hits.append(cup_peg)
            cup_pole_hits.append(cup_pole)
        if collect_trace and data.time + 1e-9 >= next_trace:
            trace_time.append(float(data.time))
            trace_qpos.append(np.array(data.qpos[qadr:qadr + 7], dtype=np.float64, copy=True))
            next_trace += trace_dt

    if collect_trace and (not trace_time or trace_time[-1] < float(data.time) - 1e-9):
        trace_time.append(float(data.time))
        trace_qpos.append(np.array(data.qpos[qadr:qadr + 7], dtype=np.float64, copy=True))

    n = max(1, len(heights))
    mean_height = sum(heights) / n if heights else 0.0
    linear_speed = sum(linear_speeds) / n if linear_speeds else 0.0
    angular_speed = sum(angular_speeds) / n if angular_speeds else 0.0
    peg_frac = sum(peg_hits) / n if peg_hits else 0.0
    floor_frac = sum(floor_hits) / n if floor_hits else 0.0
    cup_peg_frac = sum(cup_peg_hits) / n if cup_peg_hits else 0.0
    cup_pole_frac = sum(cup_pole_hits) / n if cup_pole_hits else 0.0
    hanging, failed = classify(mean_height, linear_speed, angular_speed, peg_frac, floor_frac)
    hanging_only, hanging_failed = classify_hanging(mean_height, peg_frac, floor_frac)
    settled, settled_failed = classify_settled(linear_speed, angular_speed)
    quat = np.array(data.xquat[mug_body], dtype=float, copy=True)
    result = {
        'seconds': float(data.time),
        'mean_height': mean_height,
        'linear_speed': linear_speed,
        'angular_speed': angular_speed,
        'peg_frac': peg_frac,
        'floor_frac': floor_frac,
        'cup_peg_frac': cup_peg_frac,
        'cup_pole_frac': cup_pole_frac,
        'likely_hanging': hanging,
        'failed_criteria': failed,
        'hanging_success': hanging_only,
        'hanging_failed_criteria': hanging_failed,
        'settled': settled,
        'settled_failed_criteria': settled_failed,
        'outcome': outcome_category(hanging_only, settled),
        'final_pos': np.array(data.xpos[mug_body], dtype=float, copy=True),
        'final_quat': quat,
        'final_linear_speed': float(np.linalg.norm(data.qvel[dof:dof + 3])),
        'final_angular_speed': float(np.linalg.norm(data.qvel[dof + 3:dof + 6])),
        'initial_min_dist': pen,
        'n_window': len(heights),
    }
    if collect_trace:
        result['trace_time'] = np.asarray(trace_time, dtype=np.float64)
        result['trace_qpos'] = np.vstack(trace_qpos)
    return result


def run(xml_path: Path, seconds: float = 4.0) -> dict:
    """Original command-line report. Wording matches the previous script."""
    model = mujoco.MjModel.from_xml_path(str(Path(xml_path).resolve()))
    data = mujoco.MjData(model)
    mug_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'mug')
    mug_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'mug_free')
    dof = int(model.jnt_dofadr[mug_joint])

    def name(gid):
        return _geom_name(model, gid)

    steps = int(seconds / model.opt.timestep)
    settle_samples = []
    event_names = Counter()
    for i in range(steps):
        mujoco.mj_step(model, data)
        peg_handle_contacts = 0
        floor_contacts = 0
        for j in range(data.ncon):
            c = data.contact[j]
            a, b = name(c.geom1), name(c.geom2)
            if ('mug_handle' in a and 'rack_peg' in b) or ('rack_peg' in a and 'mug_handle' in b):
                peg_handle_contacts += 1
            if (a == 'floor' and model.geom_bodyid[c.geom2] == mug_body) or (
                b == 'floor' and model.geom_bodyid[c.geom1] == mug_body
            ):
                floor_contacts += 1
        if data.time > seconds - 0.6:
            linear_speed = np.linalg.norm(data.qvel[dof:dof + 3])
            angular_speed = np.linalg.norm(data.qvel[dof + 3:dof + 6])
            settle_samples.append((
                float(data.xpos[mug_body, 2]),
                linear_speed,
                angular_speed,
                peg_handle_contacts > 0,
                floor_contacts > 0,
            ))
        if i % max(1, int(1.0 / model.opt.timestep)) == 0 or i == steps - 1:
            print(f't={data.time:.2f}s | mug origin z={float(data.xpos[mug_body, 2]):.3f}m | contacts={data.ncon}')
            for j in range(data.ncon):
                c = data.contact[j]
                if model.geom_bodyid[c.geom1] == mug_body or model.geom_bodyid[c.geom2] == mug_body:
                    event_names[tuple(sorted((name(c.geom1), name(c.geom2))))] += 1

    n = max(1, len(settle_samples))
    avg_height = sum(s[0] for s in settle_samples) / n
    linear_speed = sum(s[1] for s in settle_samples) / n
    angular_speed = sum(s[2] for s in settle_samples) / n
    peg_frac = sum(s[3] for s in settle_samples) / n
    floor_frac = sum(s[4] for s in settle_samples) / n
    likely_hanging = avg_height > .05 and linear_speed < .05 and angular_speed < .1 and peg_frac > .20 and floor_frac < .05
    print('\nLast 0.6 s:')
    print(f'  mean mug origin height: {avg_height:.3f} m')
    print(f'  mean freejoint linear speed:    {linear_speed:.3f}')
    print(f'  mean freejoint angular speed:    {angular_speed:.3f}')
    print(f'  handle–peg contact:     {100 * peg_frac:.1f}% of samples')
    print(f'  mug–floor contact:      {100 * floor_frac:.1f}% of samples')
    print(f'  PROVISIONAL hanging check: {"PASS" if likely_hanging else "FAIL"}')
    print('  Contacts seen at sample times:', event_names.most_common(8))
    print('  NOTE: review in WebViewer; approximation and thresholds require validation.')
    return {
        'mean_height': avg_height,
        'linear_speed': linear_speed,
        'angular_speed': angular_speed,
        'peg_frac': peg_frac,
        'floor_frac': floor_frac,
        'likely_hanging': likely_hanging,
    }
