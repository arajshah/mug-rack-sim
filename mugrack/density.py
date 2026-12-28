"""Controlled cup/handle sampling for the Chamfer density experiment.

The per-relationship targets T_HP and T_CP come from Experiment 3's
retargeted Kabsch step and stay fixed inside a condition. Only the cup and
handle point sets used by the whole-object step change.
Skew sampling keeps cup and handle point counts equal.

See results/chamfer_density_v1/PROTOCOL.md.
"""
from __future__ import annotations

import numpy as np

from mugrack.mug_geom import (
    MugGeom,
    align_mug,
    geometry_catalog,
    nominal_mug,
    sample_mug_parts,
)
from mugrack.part_relevance import (
    DEMO_POS,
    DEMO_QUAT,
    apply_transform,
    extract_interactions,
    kabsch,
    nominal_spec,
    pose_error,
    sample_parent_parts,
    transform_from_pose,
    _capsule_frame,
)

# cup:handle point-count ratios. The sparser part keeps BASE_POINTS.
RATIOS = ((1, 1), (2, 1), (5, 1), (10, 1), (20, 1), (1, 2), (1, 5), (1, 10), (1, 20))
BASE_POINTS = 48
# Skew mode keeps both parts at this count and changes density inside the cup.
SKEW_POINTS = 240
MODES = ('duplicate', 'resample', 'skew')
SEEDS = (0, 1, 2, 3, 4)
Z_INSET = 0.004

HP = ('handle', 'peg')
CP = ('cup', 'peg')


def conditions() -> list[dict]:
    """Fixed before any density run. Mug names refer to the Experiment 3 catalog."""
    raised = {**nominal_spec(), 'name': 'Rpeg', 'peg_dz': 0.025}
    return [
        {'name': 'compatible_nominal', 'kind': 'compatible', 'mug': 'nominal', 'rack': nominal_spec()},
        {'name': 'compatible_raised_peg', 'kind': 'compatible', 'mug': 'nominal', 'rack': raised},
        {'name': 'conflict_handle_dz_+0.025', 'kind': 'conflicting', 'mug': 'handle_dz_+0.025', 'rack': nominal_spec()},
        {'name': 'conflict_cup_radius_0.082', 'kind': 'conflicting', 'mug': 'cup_radius_0.082', 'rack': nominal_spec()},
        {'name': 'conflict_low_handle_high_cup', 'kind': 'conflicting', 'mug': 'low_handle_high_cup', 'rack': nominal_spec()},
    ]


def mug_by_name(name: str) -> MugGeom:
    if name == 'nominal':
        return nominal_mug()
    for geom in geometry_catalog():
        if geom.name == name:
            return geom
    raise KeyError(name)


def relationship_targets(condition: dict) -> dict:
    """T_HP and T_CP for one condition, from D0 interaction points."""
    source = nominal_mug()
    geom = mug_by_name(condition['mug'])
    demo = transform_from_pose(DEMO_POS, DEMO_QUAT)
    interactions = extract_interactions(sample_mug_parts(source), sample_parent_parts(nominal_spec()), demo)
    out = {}
    for key, relation in (('HP', HP), ('CP', CP)):
        aligned = align_mug(source, geom, interactions, (relation,), condition['rack'])
        if aligned['status'] != 'ok':
            raise RuntimeError(f"{condition['name']} {key} {aligned['status']}")
        out[key] = aligned['transform']
    out['geom'] = geom
    return out


def sample_cup(geom: MugGeom, count: int, rng: np.random.Generator, near_weight: float = 1.0) -> np.ndarray:
    """Lateral cylinder surface. ``near_weight`` is the density on the handle-side half relative to the far half."""
    if count == 0:
        return np.zeros((0, 3))
    near_prob = near_weight / (near_weight + 1.0)
    near = rng.random(count) < near_prob
    theta = rng.uniform(0.0, np.pi, count)
    theta = np.where(near, theta, theta + np.pi)
    low = geom.cup_center[2] - geom.cup_half + Z_INSET
    high = geom.cup_center[2] + geom.cup_half - Z_INSET
    z_value = rng.uniform(low, high, count)
    return np.column_stack([
        geom.cup_center[0] + geom.cup_radius * np.cos(theta),
        geom.cup_center[1] + geom.cup_radius * np.sin(theta),
        z_value,
    ])


def sample_handle(geom: MugGeom, count: int, rng: np.random.Generator) -> np.ndarray:
    """Lateral surface of the four capsules, area-uniform. Caps are excluded, as in sample_mug_parts."""
    lengths = np.array([np.linalg.norm(end - start) for start, end in geom.capsules])
    which = rng.choice(len(lengths), size=count, p=lengths / lengths.sum())
    along = rng.random(count)
    theta = rng.uniform(0.0, 2.0 * np.pi, count)
    points = np.empty((count, 3))
    for index, (start, end) in enumerate(geom.capsules):
        mask = which == index
        if not np.any(mask):
            continue
        axis, normal, binormal, _length = _capsule_frame(start, end)
        center = start[None] + along[mask, None] * (end - start)[None]
        offset = geom.handle_radius * (
            np.cos(theta[mask])[:, None] * normal[None] + np.sin(theta[mask])[:, None] * binormal[None]
        )
        points[mask] = center + offset
    return points


def sample_parts(geom: MugGeom, mode: str, ratio: tuple[int, int], seed: int) -> dict:
    """Cup and handle point sets for one sampling condition.

    ``duplicate`` tiles one base sample, so geometry coverage is identical
    across ratios. ``resample`` draws fresh points, so coverage also changes.
    ``skew`` keeps equal counts and changes density inside the cup only.
    """
    cup_k, handle_k = ratio
    rng = np.random.default_rng(seed)
    if mode == 'duplicate':
        cup_base = sample_cup(geom, BASE_POINTS, rng)
        handle_base = sample_handle(geom, BASE_POINTS, rng)
        cup = np.tile(cup_base, (cup_k, 1))
        handle = np.tile(handle_base, (handle_k, 1))
        unique = {'cup': BASE_POINTS, 'handle': BASE_POINTS}
    elif mode == 'resample':
        cup = sample_cup(geom, BASE_POINTS * cup_k, rng)
        handle = sample_handle(geom, BASE_POINTS * handle_k, rng)
        unique = {'cup': len(cup), 'handle': len(handle)}
    elif mode == 'skew':
        cup = sample_cup(geom, SKEW_POINTS, rng, near_weight=cup_k / handle_k)
        handle = sample_handle(geom, SKEW_POINTS, rng)
        unique = {'cup': len(cup), 'handle': len(handle)}
    else:
        raise KeyError(mode)
    return {'cup': cup, 'handle': handle, 'unique': unique}


def kabsch_whole(cup: np.ndarray, handle: np.ndarray, t_cp: np.ndarray, t_hp: np.ndarray) -> dict:
    """The second Kabsch step of align_subset / align_mug, on the supplied clouds."""
    source = np.vstack([cup, handle])
    target = np.vstack([apply_transform(cup, t_cp), apply_transform(handle, t_hp)])
    transform = kabsch(source, target)
    residual = np.linalg.norm(apply_transform(source, transform) - target, axis=1)
    return {
        'transform': transform,
        'objective_sum_sq': float(np.sum(residual ** 2)),
        'objective_mean_sq': float(np.mean(residual ** 2)),
    }


def evaluation_sets(geom: MugGeom) -> dict:
    """Fixed per geometry. Not affected by the sampling condition."""
    parts = sample_mug_parts(geom)
    return {'cup': parts['cup']['points'], 'handle': parts['handle']['points']}


def pose_metrics(transform, t_hp, t_cp, baseline, eval_sets) -> dict:
    """Residuals on fixed points, distances to each target, and the HP-to-CP fraction."""
    cup_eval = eval_sets['cup']
    handle_eval = eval_sets['handle']
    hp_res = np.linalg.norm(apply_transform(handle_eval, transform) - apply_transform(handle_eval, t_hp), axis=1)
    cp_res = np.linalg.norm(apply_transform(cup_eval, transform) - apply_transform(cup_eval, t_cp), axis=1)
    every = np.vstack([cup_eval, handle_eval])
    gap = apply_transform(every, t_cp) - apply_transform(every, t_hp)
    denom = float(np.sum(gap * gap))
    if denom < 1e-12:
        toward_cp = None
    else:
        moved = apply_transform(every, transform) - apply_transform(every, t_hp)
        toward_cp = float(np.sum(moved * gap) / denom)
    to_hp = pose_error(transform, t_hp)
    to_cp = pose_error(transform, t_cp)
    row = {
        'hp_residual_m': float(np.mean(hp_res)),
        'cp_residual_m': float(np.mean(cp_res)),
        'to_hp_translation_m': to_hp['translation_m'],
        'to_hp_rotation_deg': to_hp['rotation_deg'],
        'to_cp_translation_m': to_cp['translation_m'],
        'to_cp_rotation_deg': to_cp['rotation_deg'],
        'toward_cp_fraction': toward_cp,
    }
    if baseline is not None:
        delta = pose_error(transform, baseline)
        row['vs_balanced_translation_m'] = delta['translation_m']
        row['vs_balanced_rotation_deg'] = delta['rotation_deg']
    return row
