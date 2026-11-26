"""Mug-part geometry for Experiment 3.

Rack-only changes leave the mug's part layout fixed, so handle-peg and
cup-peg predict the same rigid motion. This module builds cup-only and
handle-only collision geometry, retargets the Experiment 1 anchors onto
that geometry, and reuses the same Kabsch step.

A nominal mug retargets to itself, so a demonstration reconstructed on the
original mug still matches ``align_subset``.
"""
from __future__ import annotations

import numpy as np

from mugrack.part_relevance import (
    MIN_PAIRS,
    MIN_SINGULAR_VALUE_M,
    apply_transform,
    kabsch,
    pose_error,
    realize_parent_point,
    subset_name,
    _capsule_surface,
    _condition,
)
from mugrack.scene import INERTIAL_DIAG, INERTIAL_MASS, INERTIAL_POS
from mugrack.spatial import (
    CUP_CENTER,
    CUP_HALF_HEIGHT,
    CUP_RADIUS,
    HANDLE_FROMTO,
    HANDLE_RADIUS,
    PEG_RADIUS,
    dist_point_segment,
    parse_fromto,
)
from mugrack.part_relevance import _capsule_frame

ROOT_Y = 0.069
OUTER_Y = 0.132


def _nominal_capsules() -> list[tuple[np.ndarray, np.ndarray]]:
    return [parse_fromto(text) for text in HANDLE_FROMTO.values()]


def _capsule_volume(start, end, radius) -> float:
    length = float(np.linalg.norm(np.asarray(end) - np.asarray(start)))
    return float(np.pi * radius ** 2 * length + (4.0 / 3.0) * np.pi * radius ** 3)


def _nominal_volume() -> float:
    cup = float(np.pi * CUP_RADIUS ** 2 * (2.0 * CUP_HALF_HEIGHT))
    handle = sum(_capsule_volume(a, b, HANDLE_RADIUS) for a, b in _nominal_capsules())
    return cup + handle


DENSITY = INERTIAL_MASS / _nominal_volume()


class MugGeom:
    def __init__(self, name, family, *, cup_radius=CUP_RADIUS, cup_half=CUP_HALF_HEIGHT,
                 cup_dy=0.0, cup_dz=0.0, handle_dz=0.0, handle_extend=0.0,
                 opening_scale=1.0, handle_radius=HANDLE_RADIUS, inertia='scaled'):
        self.name = name
        self.family = family
        self.cup_radius = float(cup_radius)
        self.cup_half = float(cup_half)
        self.cup_center = CUP_CENTER + np.array([0.0, float(cup_dy), float(cup_dz)])
        self.handle_dz = float(handle_dz)
        self.handle_extend = float(handle_extend)
        self.opening_scale = float(opening_scale)
        self.handle_radius = float(handle_radius)
        self.inertia_mode = inertia
        self.capsules = self._capsules()
        self.mass, self.com, self.diaginertia, self.inertia_offdiag = self._inertia()

    def map_handle_point(self, point) -> np.ndarray:
        """Move a mug-frame point with the handle centerlines. Radius is not applied."""
        nominal = _nominal_capsules()
        zs = [float(p[2]) for segment in nominal for p in segment]
        mid_z = 0.5 * (min(zs) + max(zs))
        span = OUTER_Y - ROOT_Y
        point = np.asarray(point, dtype=float)
        y_extra = self.handle_extend * max(0.0, (float(point[1]) - ROOT_Y) / span)
        z_value = mid_z + self.opening_scale * (float(point[2]) - mid_z) + self.handle_dz
        return np.array([float(point[0]), float(point[1]) + y_extra, z_value])

    def _capsules(self):
        nominal = _nominal_capsules()
        return [(self.map_handle_point(a), self.map_handle_point(b)) for a, b in nominal]

    def _inertia(self):
        if self.inertia_mode == 'fixed':
            return float(INERTIAL_MASS), INERTIAL_POS.copy(), INERTIAL_DIAG.copy(), 0.0
        cup_vol = float(np.pi * self.cup_radius ** 2 * (2.0 * self.cup_half))
        handle_vols = [_capsule_volume(a, b, self.handle_radius) for a, b in self.capsules]
        total_vol = cup_vol + sum(handle_vols)
        cup_mass = DENSITY * cup_vol
        handle_masses = [DENSITY * volume for volume in handle_vols]
        mass = cup_mass + sum(handle_masses)
        com = cup_mass * self.cup_center
        for mass_i, (start, end) in zip(handle_masses, self.capsules):
            com = com + mass_i * (0.5 * (start + end))
        com = com / mass
        tensor = _cylinder_inertia(cup_mass, self.cup_radius, self.cup_half, self.cup_center, com)
        for mass_i, (start, end) in zip(handle_masses, self.capsules):
            tensor = tensor + _capsule_inertia(mass_i, start, end, self.handle_radius, com)
        off = float(np.max(np.abs(tensor - np.diag(np.diag(tensor)))))
        return float(mass), com, np.diag(tensor).copy(), off

    def scene_dict(self) -> dict:
        nominal = self.is_nominal
        return {
            'cup_center': self.cup_center,
            'cup_radius': self.cup_radius,
            'cup_half': self.cup_half,
            'capsules': self.capsules,
            'handle_radius': self.handle_radius,
            'inertial_pos': self.com,
            'mass': self.mass,
            'diaginertia': self.diaginertia,
            'primitive_visual': not nominal,
        }

    @property
    def is_nominal(self) -> bool:
        return (
            abs(self.cup_radius - CUP_RADIUS) < 1e-12
            and abs(self.cup_half - CUP_HALF_HEIGHT) < 1e-12
            and np.allclose(self.cup_center, CUP_CENTER)
            and abs(self.handle_dz) < 1e-12
            and abs(self.handle_extend) < 1e-12
            and abs(self.opening_scale - 1.0) < 1e-12
            and abs(self.handle_radius - HANDLE_RADIUS) < 1e-12
        )

    def as_record(self) -> dict:
        return {
            'name': self.name,
            'family': self.family,
            'cup_radius': self.cup_radius,
            'cup_half_height': self.cup_half,
            'cup_center': [float(v) for v in self.cup_center],
            'handle_dz': self.handle_dz,
            'handle_extend': self.handle_extend,
            'opening_scale': self.opening_scale,
            'handle_radius': self.handle_radius,
            'inertia_mode': self.inertia_mode,
            'mass': self.mass,
            'com': [float(v) for v in self.com],
            'diaginertia': [float(v) for v in self.diaginertia],
            'inertia_offdiag_max': self.inertia_offdiag,
            'capsules': [[start.tolist(), end.tolist()] for start, end in self.capsules],
        }


def _cylinder_inertia(mass, radius, half_height, center, com) -> np.ndarray:
    height = 2.0 * half_height
    local = np.diag([
        0.25 * mass * radius ** 2 + mass * height ** 2 / 12.0,
        0.25 * mass * radius ** 2 + mass * height ** 2 / 12.0,
        0.5 * mass * radius ** 2,
    ])
    return local + _parallel(mass, center, com)


def _capsule_inertia(mass, start, end, radius, com) -> np.ndarray:
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    axis, normal, binormal, length = _capsule_frame(start, end)
    along = 0.5 * mass * radius ** 2
    perp = mass * length ** 2 / 12.0 + 0.25 * mass * radius ** 2
    rotation = np.column_stack([normal, binormal, axis])
    local = np.diag([perp, perp, along])
    world = rotation @ local @ rotation.T
    return world + _parallel(mass, 0.5 * (start + end), com)


def _parallel(mass, center, com) -> np.ndarray:
    offset = np.asarray(center, dtype=float) - np.asarray(com, dtype=float)
    return mass * (float(np.dot(offset, offset)) * np.eye(3) - np.outer(offset, offset))


def nominal_mug(name='nominal', family='nominal', inertia='scaled') -> MugGeom:
    return MugGeom(name, family, inertia=inertia)


def attachment_report(geom: MugGeom) -> dict:
    """Attached when each handle root intersects the solid cup, including a root buried inside it."""
    roots = [geom.capsules[0][0], geom.capsules[-1][1]]
    gaps = []
    for root in roots:
        radial = float(np.hypot(root[0] - geom.cup_center[0], root[1] - geom.cup_center[1]))
        z_gap = max(0.0, abs(float(root[2] - geom.cup_center[2])) - geom.cup_half)
        outside = max(0.0, radial - geom.cup_radius)
        gaps.append(max(0.0, outside - geom.handle_radius, z_gap - geom.handle_radius))
    worst = float(max(gaps))
    return {'attached': worst <= 1e-4, 'attachment_gap_m': worst}


def hole_center(geom: MugGeom) -> np.ndarray:
    """Nominal opening center, moved with the handle centerlines."""
    return geom.map_handle_point(np.array([0.0, 0.099, 0.120]))


def opening_report(geom: MugGeom) -> dict:
    """Clearance at the handle opening, not at an arbitrary far point."""
    center = hole_center(geom)
    gap = _clearance(geom, center)
    return {
        'opening_clearance_m': float(gap),
        'hole_y': float(center[1]),
        'hole_z': float(center[2]),
        'opening_valid': gap > 0.004,
    }


def _clearance(geom: MugGeom, point) -> float:
    point = np.asarray(point, dtype=float)
    gaps = []
    for start, end in geom.capsules:
        dist, _, _ = dist_point_segment(point, start, end)
        gaps.append(dist - geom.handle_radius - PEG_RADIUS)
    z0 = geom.cup_center[2] - geom.cup_half
    z1 = geom.cup_center[2] + geom.cup_half
    if z0 <= point[2] <= z1:
        radial = float(np.hypot(point[0] - geom.cup_center[0], point[1] - geom.cup_center[1]))
        gaps.append(radial - geom.cup_radius - PEG_RADIUS)
    return float(min(gaps)) if gaps else -1.0


def sample_mug_parts(geom: MugGeom) -> dict:
    thetas = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    z_values = geom.cup_center[2] + np.linspace(-geom.cup_half + 0.004, geom.cup_half - 0.004, 12)
    radial = np.full((len(z_values) * len(thetas), 1), geom.cup_radius)
    cup = []
    for z_value in z_values:
        for theta in thetas:
            cup.append((
                geom.cup_center[0] + geom.cup_radius * np.cos(theta),
                geom.cup_center[1] + geom.cup_radius * np.sin(theta),
                z_value,
            ))
    handle_points = []
    for start, end in geom.capsules:
        points, _params = _capsule_surface(start, end, geom.handle_radius, 6, 8)
        handle_points.append(points)
    return {
        'cup': {'points': np.asarray(cup, dtype=float)},
        'handle': {'points': np.vstack(handle_points)},
    }


def retarget_point(point, child: str, source: MugGeom, target: MugGeom) -> np.ndarray:
    point = np.asarray(point, dtype=float)
    if child == 'cup':
        return _retarget_cup(point, source, target)
    if child == 'handle':
        return _retarget_handle(point, source, target)
    raise KeyError(child)


def _retarget_cup(point, source: MugGeom, target: MugGeom) -> np.ndarray:
    delta = point - source.cup_center
    radius = float(np.hypot(delta[0], delta[1]))
    theta = float(np.arctan2(delta[1], delta[0]))
    radius_scale = target.cup_radius / source.cup_radius
    height_scale = target.cup_half / source.cup_half
    new_radius = radius * radius_scale
    return np.array([
        target.cup_center[0] + new_radius * np.cos(theta),
        target.cup_center[1] + new_radius * np.sin(theta),
        target.cup_center[2] + delta[2] * height_scale,
    ])


def _retarget_handle(point, source: MugGeom, target: MugGeom) -> np.ndarray:
    best = None
    for index, (start, end) in enumerate(source.capsules):
        _dist, closest, tee = dist_point_segment(point, start, end)
        axis, normal, binormal, _length = _capsule_frame(start, end)
        offset = point - closest
        coords = (
            float(np.dot(offset, normal)),
            float(np.dot(offset, binormal)),
            float(np.dot(offset, axis)),
        )
        score = float(np.linalg.norm(point - closest))
        if best is None or score < best[0]:
            best = (score, index, float(tee), coords)
    _score, index, tee, (normal_coord, binormal_coord, axial) = best
    start, end = target.capsules[index]
    axis, normal, binormal, _length = _capsule_frame(start, end)
    center = start + tee * (end - start)
    scale = target.handle_radius / source.handle_radius
    return center + scale * (normal_coord * normal + binormal_coord * binormal) + axial * axis


def align_mug(source: MugGeom, target: MugGeom, interactions, subset, rack_spec, reference=None) -> dict:
    """Kabsch on anchors retargeted from ``source`` mug geometry onto ``target``."""
    name = subset_name(subset)
    missing = [subset_name([relation]) for relation in subset if len(interactions[relation]) == 0]
    if missing:
        return {
            'subset': name, 'status': 'no_interaction_points', 'missing': '|'.join(missing),
            'transform': None, 'n_pairs': 0, 'residual_m': None,
        }
    source_stack, target_stack = [], []
    residuals = []
    singular_values = []
    for relation in subset:
        child_name, parent_name = relation
        kept_source, kept_target = [], []
        for child_frame, parent_param, _distance in interactions[relation]:
            realized = realize_parent_point(parent_name, parent_param, rack_spec)
            if realized is None:
                continue
            kept_source.append(retarget_point(child_frame, child_name, source, target))
            kept_target.append(realized)
        if len(kept_source) < MIN_PAIRS:
            return {
                'subset': name, 'status': 'degenerate_interaction', 'transform': None,
                'n_pairs': len(kept_source), 'residual_m': None, 'missing': '',
            }
        local = np.vstack(kept_source)
        world = np.vstack(kept_target)
        singular_values.append(_condition(local))
        pairwise = kabsch(local, world)
        residuals.append(float(np.mean(np.linalg.norm(apply_transform(local, pairwise) - world, axis=1))))
        full = sample_mug_parts(target)[child_name]['points']
        source_stack.append(full)
        target_stack.append(apply_transform(full, pairwise))
    status = 'poorly_conditioned' if min(singular_values) < MIN_SINGULAR_VALUE_M else 'ok'
    transform = kabsch(np.vstack(source_stack), np.vstack(target_stack))
    result = {
        'subset': name,
        'status': status,
        'transform': transform,
        'n_pairs': int(sum(len(interactions[relation]) for relation in subset)),
        'residual_m': float(np.mean(residuals)),
        'missing': '',
    }
    if reference is not None:
        result.update({
            key: value for key, value in pose_error(transform, reference).items()
            if key != 'relative_transform_check'
        })
    return result


def pose_delta(first: np.ndarray, second: np.ndarray) -> dict:
    error = pose_error(first, second)
    return {'translation_m': error['translation_m'], 'rotation_deg': error['rotation_deg']}


def pilot_geometries() -> list[MugGeom]:
    return [
        MugGeom('cup_radius_0.082', 'cup_radius', cup_radius=0.082),
        MugGeom('handle_dz_+0.030', 'handle_height', handle_dz=0.030),
    ]


def geometry_catalog() -> list[MugGeom]:
    """Fixed before any transfer run. Infeasible members are recorded, not used."""
    items = [
        nominal_mug(),
        nominal_mug('nominal_fixed_inertia', 'inertia_control', inertia='fixed'),
        MugGeom('cup_radius_0.070', 'cup_radius', cup_radius=0.070),
        MugGeom('cup_radius_0.082', 'cup_radius', cup_radius=0.082),
        MugGeom('cup_radius_0.092', 'cup_radius', cup_radius=0.092),
        MugGeom('cup_radius_0.082_fixed_inertia', 'cup_radius', cup_radius=0.082, inertia='fixed'),
        MugGeom('cup_half_0.085', 'cup_height', cup_half=0.085),
        MugGeom('cup_half_0.125', 'cup_height', cup_half=0.125),
        MugGeom('cup_half_0.140', 'cup_height', cup_half=0.140),
        MugGeom('cup_half_0.125_fixed_inertia', 'cup_height', cup_half=0.125, inertia='fixed'),
        MugGeom('cup_dy_+0.004', 'cup_shift', cup_dy=0.004),
        MugGeom('cup_dy_+0.010', 'cup_shift', cup_dy=0.010),
        MugGeom('cup_dy_-0.006', 'cup_shift', cup_dy=-0.006),
        MugGeom('cup_dz_+0.015', 'cup_shift', cup_dz=0.015),
        MugGeom('cup_dz_-0.015', 'cup_shift', cup_dz=-0.015),
        MugGeom('handle_dz_+0.015', 'handle_height', handle_dz=0.015),
        MugGeom('handle_dz_+0.025', 'handle_height', handle_dz=0.025),
        MugGeom('handle_dz_+0.040', 'handle_height', handle_dz=0.040),
        MugGeom('handle_dz_-0.015', 'handle_height', handle_dz=-0.015),
        MugGeom('handle_dz_-0.025', 'handle_height', handle_dz=-0.025),
        MugGeom('handle_dz_+0.025_fixed_inertia', 'handle_height', handle_dz=0.025, inertia='fixed'),
        MugGeom('handle_extend_+0.010', 'handle_extension', handle_extend=0.010),
        MugGeom('handle_extend_+0.015', 'handle_extension', handle_extend=0.015),
        MugGeom('handle_extend_+0.025', 'handle_extension', handle_extend=0.025),
        MugGeom('opening_0.85', 'handle_opening', opening_scale=0.85),
        MugGeom('opening_1.10', 'handle_opening', opening_scale=1.10),
        MugGeom('opening_1.20', 'handle_opening', opening_scale=1.20),
        MugGeom('handle_radius_0.008', 'handle_thickness', handle_radius=0.008),
        MugGeom('handle_radius_0.012', 'handle_thickness', handle_radius=0.012),
        MugGeom('handle_radius_0.012_fixed_inertia', 'handle_thickness', handle_radius=0.012, inertia='fixed'),
        MugGeom('cup092_handle_up', 'combined', cup_radius=0.092, handle_dz=0.030),
        MugGeom('cup_short_handle_out', 'combined', cup_half=0.090, handle_extend=0.020),
        MugGeom('cup_shift_thick', 'combined', cup_dy=0.004, handle_radius=0.011),
        MugGeom('wide_opening_large_cup', 'combined', opening_scale=1.12, cup_radius=0.080),
        MugGeom('low_handle_high_cup', 'combined', handle_dz=-0.020, cup_dz=0.012),
        MugGeom('thin_handle_narrow_cup', 'combined', handle_radius=0.008, cup_radius=0.072),
        MugGeom('raised_handle_extended', 'combined', handle_dz=0.015, handle_extend=0.012),
        MugGeom('taller_cup_lower_handle', 'combined', cup_half=0.120, handle_dz=-0.012),
    ]
    return items


# Chosen before scoring. Demonstrations and held-out names do not overlap.
DEMO_MUGS = ('nominal', 'handle_dz_+0.025', 'cup_radius_0.082')
HELDOUT_MUGS = (
    'cup_radius_0.070',
    'cup_half_0.125',
    'cup_dy_-0.006',
    'handle_dz_-0.025',
    'handle_extend_+0.025',
    'opening_1.20',
    'handle_radius_0.008',
    'cup_short_handle_out',
    'raised_handle_extended',
    'low_handle_high_cup',
)
