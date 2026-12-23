"""Support measurement for the provisional support-aware hanging detector.

The original detector (mugrack.detector) is unchanged. This module steps the
same scene a second time and records, over the same terminal window, which
rack component carries the mug's weight. MuJoCo is deterministic for a fixed
model and initial state, so the second pass reproduces the original
trajectory; tests check this.

Force convention (MuJoCo, verified in tests/test_support_detector.py):
``mj_contactForce`` returns the contact-frame force exerted by geom1 on geom2;
the first frame row is the normal, pointing from geom1 to geom2. The world
force on geom2 is ``frame.T @ f[:3]``; the force on geom1 is its negative.
Both the normal and the two friction components enter the vertical sum.

See results/support_detector_v1/PROTOCOL.md.
Optional counterfactual trials measure mug drops after disabling selected rack components.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from mugrack.detector import SETTLE_WINDOW_S

GRAVITY = 9.81
COMPONENTS = ('handle_peg', 'cup_peg', 'pole', 'base', 'floor', 'other')
# Counterfactual removal sets: geoms disabled at the terminal state.
REMOVALS = {
    'no_pegs': lambda name: name.startswith('rack_peg'),
    'no_base': lambda name: name == 'rack_base',
    'no_pole': lambda name: name == 'rack_pole',
}
COUNTERFACTUAL_S = 1.0


def _component(mug_geom: str, other: str) -> str:
    if other.startswith('rack_peg'):
        return 'handle_peg' if mug_geom.startswith('mug_handle') else 'cup_peg'
    if other == 'rack_pole':
        return 'pole'
    if other == 'rack_base':
        return 'base'
    if other == 'floor':
        return 'floor'
    return 'other'


def contact_forces_on_mug(model, data, mug_body: int) -> dict:
    """World-frame force on the mug, summed per rack component, for the current step."""
    out = {name: np.zeros(3) for name in COMPONENTS}
    normal_z = {name: 0.0 for name in COMPONENTS}
    count = {name: 0 for name in COMPONENTS}
    force = np.zeros(6)
    for index in range(data.ncon):
        contact = data.contact[index]
        body1 = model.geom_bodyid[contact.geom1]
        body2 = model.geom_bodyid[contact.geom2]
        if mug_body not in (body1, body2) or body1 == body2:
            continue
        mujoco.mj_contactForce(model, data, index, force)
        frame = contact.frame.reshape(3, 3)
        on_geom2 = frame.T @ force[:3]
        normal_on_geom2 = frame[0] * force[0]
        if body2 == mug_body:
            on_mug, normal_on_mug = on_geom2, normal_on_geom2
            mug_geom, other_geom = contact.geom2, contact.geom1
        else:
            on_mug, normal_on_mug = -on_geom2, -normal_on_geom2
            mug_geom, other_geom = contact.geom1, contact.geom2
        name = _component(
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, mug_geom) or '',
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other_geom) or '',
        )
        out[name] += on_mug
        normal_z[name] += float(normal_on_mug[2])
        count[name] += 1
    return {'force': out, 'normal_z': normal_z, 'count': count}


def measure(xml_path, seconds: float = 15.0, window: float = SETTLE_WINDOW_S, counterfactual: bool = True) -> dict:
    """Terminal-window support shares and, optionally, counterfactual removal drops."""
    model = mujoco.MjModel.from_xml_path(str(Path(xml_path).resolve()))
    data = mujoco.MjData(model)
    mug = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'mug')
    weight = float(model.body_subtreemass[mug]) * GRAVITY
    steps = int(seconds / model.opt.timestep)
    shares = {name: [] for name in COMPONENTS}
    normal_shares = {name: [] for name in COMPONENTS}
    abs_shares = {name: [] for name in COMPONENTS}
    touching = {name: [] for name in COMPONENTS}
    com_z = []
    for _ in range(steps):
        mujoco.mj_step(model, data)
        if data.time > seconds - window:
            forces = contact_forces_on_mug(model, data, mug)
            for name in COMPONENTS:
                shares[name].append(forces['force'][name][2] / weight)
                normal_shares[name].append(forces['normal_z'][name] / weight)
                abs_shares[name].append(float(np.linalg.norm(forces['force'][name])) / weight)
                touching[name].append(forces['count'][name] > 0)
            com_z.append(float(data.subtree_com[mug][2]))
    dt = model.opt.timestep
    com_z = np.asarray(com_z)
    # Mean vertical COM acceleration over the window, from the end-point velocities.
    if len(com_z) >= 4:
        v_start = (com_z[1] - com_z[0]) / dt
        v_end = (com_z[-1] - com_z[-2]) / dt
        mean_az = (v_end - v_start) / (dt * (len(com_z) - 1))
    else:
        mean_az = 0.0
    total = np.sum([np.asarray(shares[name]) for name in COMPONENTS], axis=0)
    hp = np.asarray(shares['handle_peg'])
    result = {
        'weight_n': weight,
        'window_steps': len(com_z),
        'total_support_share': float(np.mean(total)),
        'expected_total_share': float(1.0 + mean_az / GRAVITY),
        'com_z_mean': float(np.mean(com_z)) if len(com_z) else float('nan'),
        'hp_share_persist_frac': float(np.mean(hp >= 0.5)) if len(hp) else 0.0,
        'final_pos': [float(v) for v in data.xpos[mug]],
    }
    for name in COMPONENTS:
        result[f'share_{name}'] = float(np.mean(shares[name])) if shares[name] else 0.0
        result[f'normal_share_{name}'] = float(np.mean(normal_shares[name])) if normal_shares[name] else 0.0
        result[f'abs_share_{name}'] = float(np.mean(abs_shares[name])) if abs_shares[name] else 0.0
        result[f'touch_frac_{name}'] = float(np.mean(touching[name])) if touching[name] else 0.0
    if counterfactual:
        terminal = (data.qpos.copy(), data.qvel.copy())
        for label, select in REMOVALS.items():
            result.update(_counterfactual(xml_path, terminal, select, label))
    return result


def _counterfactual(xml_path, terminal, select, label) -> dict:
    """Disable the selected rack geoms at the terminal state and step COUNTERFACTUAL_S seconds."""
    model = mujoco.MjModel.from_xml_path(str(Path(xml_path).resolve()))
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ''
        if select(name):
            model.geom_contype[gid] = 0
            model.geom_conaffinity[gid] = 0
    data = mujoco.MjData(model)
    data.qpos[:] = terminal[0]
    data.qvel[:] = terminal[1]
    mujoco.mj_forward(model, data)
    mug = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'mug')
    start = float(data.subtree_com[mug][2])
    lowest = start
    for _ in range(int(COUNTERFACTUAL_S / model.opt.timestep)):
        mujoco.mj_step(model, data)
        lowest = min(lowest, float(data.subtree_com[mug][2]))
    return {
        f'cf_{label}_drop_m': start - float(data.subtree_com[mug][2]),
        f'cf_{label}_max_drop_m': start - lowest,
    }
