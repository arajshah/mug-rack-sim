"""Capability-based hanging check.

A placement counts if the mug is engaged with one peg and, after the rack base
is removed, stays on that same peg, while removing that peg as well makes it
lose the hang. Load share is recorded and is not a pass/fail threshold.

The original detector and the load-based rule are unchanged.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from mugrack.detector import (
    MAX_FLOOR_CONTACT_FRACTION,
    MIN_PEG_CONTACT_FRACTION,
    SETTLE_WINDOW_S,
    simulate,
)
from mugrack.support import contact_forces_on_mug

# Frozen after the development cases in results/capability_detector_v1.
# A drop or slide larger than this during the base-removed branch is a recatch,
# not a small settle, and is flagged rather than accepted.
MAX_SETTLE_DROP_M = 0.05
MAX_SETTLE_SLIDE_M = 0.04
# Without the intended peg, a drop at least this large means the peg was needed.
MIN_PEG_NECESSARY_DROP_M = 0.03


def _window_stats(model, data, mug, intended, seconds, window):
    peg_hits = 0
    other_peg_hits = 0
    floor_hits = 0
    steps = 0
    shares = []
    coms = []
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
        if data.time <= seconds - window:
            continue
        steps += 1
        coms.append(data.subtree_com[mug].copy())
        peg = other = floor = False
        for index in range(data.ncon):
            contact = data.contact[index]
            bodies = (model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2])
            if mug not in bodies:
                continue
            other_geom = contact.geom2 if bodies[0] == mug else contact.geom1
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other_geom) or ''
            mug_geom = contact.geom1 if bodies[0] == mug else contact.geom2
            mug_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, mug_geom) or ''
            if name == 'floor':
                floor = True
            elif name.startswith('rack_peg') and mug_name.startswith('mug_handle'):
                if name == intended:
                    peg = True
                else:
                    other = True
        peg_hits += peg
        other_peg_hits += other
        floor_hits += floor
        forces = contact_forces_on_mug(model, data, mug)
        weight = float(model.body_subtreemass[mug]) * 9.81
        shares.append(forces['force']['handle_peg'][2] / weight)
    steps = max(1, steps)
    coms = np.asarray(coms) if coms else np.zeros((1, 3))
    return {
        'peg_frac': peg_hits / steps,
        'other_peg_frac': other_peg_hits / steps,
        'floor_frac': floor_hits / steps,
        'share_handle_peg': float(np.mean(shares)) if shares else 0.0,
        'com_end': coms[-1],
        'com_mean': coms.mean(axis=0),
    }


def _intended_peg(model, data, mug, seconds, window):
    counts = {}
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
        if data.time <= seconds - window:
            continue
        for index in range(data.ncon):
            contact = data.contact[index]
            names = []
            bodies = []
            for geom in (contact.geom1, contact.geom2):
                names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or '')
                bodies.append(model.geom_bodyid[geom])
            if mug not in bodies:
                continue
            handle = any(name.startswith('mug_handle') for name in names)
            peg = next((name for name in names if name.startswith('rack_peg')), None)
            if handle and peg:
                counts[peg] = counts.get(peg, 0) + 1
    if not counts:
        return None
    return max(counts, key=counts.get)


def _disable(model, predicate):
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ''
        if predicate(name):
            model.geom_contype[gid] = 0
            model.geom_conaffinity[gid] = 0


def _branch(xml, qpos, qvel, predicate, seconds):
    model = mujoco.MjModel.from_xml_path(str(Path(xml).resolve()))
    _disable(model, predicate)
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    mujoco.mj_forward(model, data)
    mug = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'mug')
    start = data.subtree_com[mug].copy()
    # The intended peg name is not known here; the caller passes stats needs.
    return model, data, mug, start


def evaluate(xml, seconds: float = 15.0, window: float = SETTLE_WINDOW_S) -> dict:
    """Original rollout plus the two counterfactual branches."""
    model = mujoco.MjModel.from_xml_path(str(Path(xml).resolve()))
    data = mujoco.MjData(model)
    mug = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'mug')
    intended = _intended_peg(model, data, mug, seconds, window)
    qpos = data.qpos.copy()
    qvel = data.qvel.copy()
    original = simulate(xml, seconds)
    if intended is None:
        engaged = False
    else:
        # Recompute intended-peg-specific contact. simulate() counts any peg.
        model2 = mujoco.MjModel.from_xml_path(str(Path(xml).resolve()))
        data2 = mujoco.MjData(model2)
        stats = _window_stats(model2, data2, mug, intended, seconds, window)
        engaged = stats['peg_frac'] > MIN_PEG_CONTACT_FRACTION and stats['floor_frac'] < MAX_FLOOR_CONTACT_FRACTION
        qpos = data2.qpos.copy()
        qvel = data2.qvel.copy()
    result = {
        'intended_peg': intended,
        'original_hanging': bool(original['hanging_success']),
        'original_settled': bool(original['settled']),
        'original_peg_frac': original['peg_frac'],
        'original_floor_frac': original['floor_frac'],
        'original_mean_height': original['mean_height'],
        'initial_min_dist_m': original['initial_min_dist'],
        'engaged': bool(engaged) if intended else False,
    }
    if intended is None:
        result.update(capability=False, flag='no_intended_peg', load_based=False)
        return result

    def run_branch(predicate):
        branch_model = mujoco.MjModel.from_xml_path(str(Path(xml).resolve()))
        _disable(branch_model, predicate)
        branch = mujoco.MjData(branch_model)
        branch.qpos[:] = qpos
        branch.qvel[:] = qvel
        mujoco.mj_forward(branch_model, branch)
        start = branch.subtree_com[mug].copy()
        # Step the remaining horizon from the already-terminal state. Time is reset,
        # so the window is the last `window` seconds of this new rollout.
        info = _window_stats(branch_model, branch, mug, intended, seconds, window)
        info['drop_m'] = float(start[2] - info['com_end'][2])
        info['slide_m'] = float(np.linalg.norm(info['com_end'][:2] - start[:2]))
        info.pop('com_end')
        info.pop('com_mean')
        return info

    without_base = run_branch(lambda name: name == 'rack_base')
    without_peg = run_branch(lambda name: name == 'rack_base' or name == intended)
    a_same = (
        without_base['peg_frac'] > MIN_PEG_CONTACT_FRACTION
        and without_base['floor_frac'] < MAX_FLOOR_CONTACT_FRACTION
    )
    a_stable = without_base['drop_m'] <= MAX_SETTLE_DROP_M and without_base['slide_m'] <= MAX_SETTLE_SLIDE_M
    # The intended peg is disabled in this branch, so its contact fraction is zero
    # by construction. Necessity is a fall or a move onto the floor, not that absence.
    b_lost = (
        without_peg['drop_m'] >= MIN_PEG_NECESSARY_DROP_M
        or without_peg['floor_frac'] >= MAX_FLOOR_CONTACT_FRACTION
    )
    flag = ''
    if result['engaged'] and a_same and not a_stable:
        flag = 'recatch'
    elif result['engaged'] and a_same and a_stable and not b_lost:
        flag = 'supported_without_peg'
    elif without_base['other_peg_frac'] > MIN_PEG_CONTACT_FRACTION and a_same:
        flag = 'also_other_peg'
    capability = bool(result['engaged'] and a_same and a_stable and b_lost and flag not in ('recatch', 'supported_without_peg'))
    load = (
        stats['share_handle_peg'] >= 0.60
        and original['peg_frac'] > MIN_PEG_CONTACT_FRACTION
        and original['floor_frac'] < MAX_FLOOR_CONTACT_FRACTION
    )
    result.update({
        'capability': capability,
        'flag': flag,
        'load_based': bool(load),
        'share_handle_peg': stats['share_handle_peg'],
        'a_peg_frac': without_base['peg_frac'],
        'a_floor_frac': without_base['floor_frac'],
        'a_drop_m': without_base['drop_m'],
        'a_slide_m': without_base['slide_m'],
        'b_drop_m': without_peg['drop_m'],
        'b_floor_frac': without_peg['floor_frac'],
        'b_peg_frac': without_peg['peg_frac'],
    })
    return result
