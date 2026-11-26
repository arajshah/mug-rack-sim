"""Oracle-geometry diagnostic for part-relationship selection.

The interaction threshold, Kabsch fit, and pose score follow
shape_warping @ a3c67e124a5f. Shape-warping models and the PyTorch chamfer
search are not available as a runnable simulation experiment in that
repository (README: "Coming soon"). This module does not import or modify it.

See results/part_relevance_v1/PROTOCOL.md for the rules fixed before transfer.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from mugrack.spatial import (
    CUP_CENTER,
    CUP_HALF_HEIGHT,
    CUP_RADIUS,
    HANDLE_FROMTO,
    HANDLE_RADIUS,
    PEG_RADIUS,
    parse_fromto,
)

# Trunk radius lives with the scene, not spatial. Keep the nominal value here
# so this module does not depend on a private scene constant.
NOMINAL_POLE_RADIUS = 0.0375
NOMINAL_PEG = parse_fromto('0 0 0.194 0.15 0 0.265')

DEMO_POS = np.array([0.115, -0.102, 0.128])
DEMO_QUAT = np.array([1.0, 0.0, 0.0, 0.0])

# Official get_interaction_points threshold and cap.
INTERACTION_DELTA_M = 0.055
MAX_PAIRS = 100
MIN_PAIRS = 3
MIN_SINGULAR_VALUE_M = 1e-4

# Fixed before any transfer run. See PROTOCOL.md.
TIE_TRANSLATION_M = 0.005
TIE_ROTATION_DEG = 5.0
MAX_PENETRATION_M = -0.004

RELATIONS = (
    ('handle', 'peg'),
    ('handle', 'trunk'),
    ('cup', 'peg'),
    ('cup', 'trunk'),
)


def subsets(relations=RELATIONS) -> list[tuple[tuple[str, str], ...]]:
    """Every nonempty subset, in lexicographic order of its joined name."""
    found = []
    for size in range(1, len(relations) + 1):
        for choice in combinations(relations, size):
            found.append(tuple(choice))
    return sorted(found, key=subset_name)


def subset_name(relations) -> str:
    return '+'.join(f'{child}-{parent}' for child, parent in relations)


def kabsch(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Homogeneous transform mapping source onto target. Same SVD fix as best_fit_transform."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError('Kabsch expects matching (N, 3) arrays')
    if len(source) == 0:
        raise ValueError('Kabsch needs at least one point')
    centroid_s = source.mean(axis=0)
    centroid_t = target.mean(axis=0)
    matrix = (source - centroid_s).T @ (target - centroid_t)
    _u, _s, vt = np.linalg.svd(matrix)
    rotation = vt.T @ _u.T
    if np.linalg.det(rotation) < 0:
        vt = vt.copy()
        vt[-1, :] *= -1
        rotation = vt.T @ _u.T
    translation = centroid_t - rotation @ centroid_s
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def apply_transform(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    return points @ rotation.T + translation


def rotation_angle_rad(rotation: np.ndarray) -> float:
    trace = float(np.clip(np.trace(rotation), -1.0, 3.0))
    return float(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))


def pose_error(predicted: np.ndarray, reference: np.ndarray) -> dict:
    """Translation in meters, SO(3) angle in degrees, and the official mixed score."""
    delta = np.linalg.inv(reference) @ predicted
    # Error of predicted relative to reference, in the reference frame.
    translation = float(np.linalg.norm(predicted[:3, 3] - reference[:3, 3]))
    relative_rotation = reference[:3, :3].T @ predicted[:3, :3]
    radians = rotation_angle_rad(relative_rotation)
    return {
        'translation_m': translation,
        'rotation_deg': float(np.degrees(radians)),
        'official_pose_distance': translation + radians,
        'relative_transform_check': delta,
    }


def mat_to_quat(rotation: np.ndarray) -> np.ndarray:
    """wxyz quaternion from a rotation matrix."""
    matrix = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0:
        scale = np.sqrt(trace + 1.0) * 2.0
        quat = np.array([
            0.25 * scale,
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
        ])
    else:
        index = int(np.argmax(np.diag(matrix)))
        if index == 0:
            scale = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            quat = np.array([
                (matrix[2, 1] - matrix[1, 2]) / scale,
                0.25 * scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
            ])
        elif index == 1:
            scale = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            quat = np.array([
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                0.25 * scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
            ])
        else:
            scale = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            quat = np.array([
                (matrix[1, 0] - matrix[0, 1]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                0.25 * scale,
            ])
    quat = quat / np.linalg.norm(quat)
    if quat[0] < 0:
        quat = -quat
    return quat


def transform_from_pose(position, quat) -> np.ndarray:
    from mugrack.spatial import quat_to_mat
    transform = np.eye(4)
    transform[:3, :3] = quat_to_mat(quat)
    transform[:3, 3] = np.asarray(position, dtype=float)
    return transform


def _cylinder_surface(radius, z_values, thetas) -> tuple[np.ndarray, np.ndarray]:
    points = []
    params = []
    for z_value in z_values:
        for theta in thetas:
            points.append((radius * np.cos(theta), radius * np.sin(theta), z_value))
            params.append((theta, z_value))
    return np.asarray(points, dtype=float), np.asarray(params, dtype=float)


def _capsule_frame(start, end):
    direction = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
    length = float(np.linalg.norm(direction))
    axis = direction / length
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    normal = np.cross(axis, helper)
    normal = normal / np.linalg.norm(normal)
    binormal = np.cross(axis, normal)
    return axis, normal, binormal, length


def _capsule_surface(start, end, radius, count_along, count_around) -> tuple[np.ndarray, np.ndarray]:
    start = np.asarray(start, dtype=float)
    axis, normal, binormal, length = _capsule_frame(start, end)
    points, params = [], []
    for distance in np.linspace(0.0, length, count_along):
        center = start + axis * distance
        for theta in np.linspace(0.0, 2.0 * np.pi, count_around, endpoint=False):
            offset = radius * (np.cos(theta) * normal + np.sin(theta) * binormal)
            points.append(center + offset)
            params.append((distance, theta))
    return np.asarray(points, dtype=float), np.asarray(params, dtype=float)


def realize_parent_point(part: str, param, spec: dict):
    """Map a stored surface parameter onto a modified rack. None if it no longer exists."""
    if part == 'trunk':
        theta, z_value = param
        radius = float(spec.get('pole_radius', NOMINAL_POLE_RADIUS))
        return np.array([radius * np.cos(theta), radius * np.sin(theta), z_value])
    distance, theta = param
    start, end = peg_endpoints(spec)
    axis, normal, binormal, length = _capsule_frame(start, end)
    if distance > length + 1e-9:
        return None
    center = start + axis * distance
    offset = PEG_RADIUS * (np.cos(theta) * normal + np.sin(theta) * binormal)
    return center + offset


def sample_child_parts() -> dict[str, dict]:
    """Mug-frame surface points. The mug is not edited in this experiment."""
    thetas = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    z_values = CUP_CENTER[2] + np.linspace(-CUP_HALF_HEIGHT + 0.004, CUP_HALF_HEIGHT - 0.004, 12)
    cup, cup_params = _cylinder_surface(CUP_RADIUS, z_values, thetas)
    handle_points, handle_params = [], []
    for name, fromto in HANDLE_FROMTO.items():
        start, end = parse_fromto(fromto)
        points, params = _capsule_surface(start, end, HANDLE_RADIUS, 6, 8)
        handle_points.append(points)
        handle_params.append(np.column_stack([np.full(len(points), hash(name) % 997), params]))
    return {
        'cup': {'points': cup, 'params': cup_params},
        'handle': {'points': np.vstack(handle_points), 'params': np.vstack(handle_params)},
    }


def peg_endpoints(spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """+X peg after length, then rotation about +y through the root, then a z shift."""
    root, tip = NOMINAL_PEG
    direction = tip - root
    length_scale = float(spec.get('peg_length_scale', 1.0))
    direction = direction * length_scale
    angle = np.deg2rad(float(spec.get('peg_angle_deg', 0.0)))
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])
    direction = rotation @ direction
    shift = np.array([0.0, 0.0, float(spec.get('peg_dz', 0.0))])
    return root + shift, root + shift + direction


def sample_parent_parts(spec: dict) -> dict[str, dict]:
    radius = float(spec.get('pole_radius', NOMINAL_POLE_RADIUS))
    thetas = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    z_values = np.linspace(0.02, 0.54, 16)
    trunk, trunk_params = _cylinder_surface(radius, z_values, thetas)
    start, end = peg_endpoints(spec)
    peg, peg_params = _capsule_surface(start, end, PEG_RADIUS, 10, 8)
    return {
        'trunk': {'points': trunk, 'params': trunk_params},
        'peg': {'points': peg, 'params': peg_params},
    }


def nominal_spec() -> dict:
    return {
        'name': 'nominal',
        'family': 'nominal',
        'peg_length_scale': 1.0,
        'peg_angle_deg': 0.0,
        'peg_dz': 0.0,
        'pole_radius': NOMINAL_POLE_RADIUS,
        'bulge_radius': None,
    }


def geometry_catalog() -> list[dict]:
    """Small sweep. Built from the constants, not from transfer results."""
    specs = [nominal_spec()]
    for height in (-0.02, -0.01, 0.01, 0.02, 0.03):
        specs.append({**nominal_spec(), 'name': f'peg_dz_{height:+.3f}', 'family': 'peg_height', 'peg_dz': height})
    for scale in (0.67, 0.80, 1.20, 1.35):
        specs.append({**nominal_spec(), 'name': f'peg_scale_{scale:.2f}', 'family': 'peg_length', 'peg_length_scale': scale})
    for angle in (-15.0, -8.0, 8.0, 15.0):
        specs.append({**nominal_spec(), 'name': f'peg_angle_{angle:+.0f}', 'family': 'peg_angle', 'peg_angle_deg': angle})
    for radius in (0.025, 0.050, 0.060):
        specs.append({**nominal_spec(), 'name': f'trunk_r_{radius:.3f}', 'family': 'trunk_radius', 'pole_radius': radius})
    specs.append({**nominal_spec(), 'name': 'trunk_bulge_0.060', 'family': 'trunk_bulge', 'bulge_radius': 0.060})
    specs.append({
        **nominal_spec(), 'name': 'long_peg_thin_trunk', 'family': 'combined',
        'peg_length_scale': 1.27, 'pole_radius': 0.025,
    })
    specs.append({
        **nominal_spec(), 'name': 'short_peg_thick_trunk', 'family': 'combined',
        'peg_length_scale': 0.70, 'pole_radius': 0.055,
    })
    specs.append({
        **nominal_spec(), 'name': 'raised_peg_thick_trunk', 'family': 'combined',
        'peg_dz': 0.02, 'pole_radius': 0.055,
    })
    specs.append({
        **nominal_spec(), 'name': 'angled_peg_thin_trunk', 'family': 'combined',
        'peg_angle_deg': 12.0, 'pole_radius': 0.028,
    })
    return specs


def _farthest_indices(points: np.ndarray, count: int) -> np.ndarray:
    """Farthest-point order starting at index 0. Official code uses a random start."""
    chosen = [0]
    distances = np.full(len(points), np.inf)
    for _ in range(count - 1):
        distances = np.minimum(distances, np.sum((points - points[chosen[-1]]) ** 2, axis=1))
        chosen.append(int(np.argmax(distances)))
    return np.asarray(chosen, dtype=int)


def extract_interactions(child: dict, parent: dict, demo_transform: np.ndarray) -> dict:
    """Nearby pairs in the demonstrated placement. No pairs are invented.

    Each pair stores the child point index and the parent surface parameter,
    so the same parameter can be realized on a modified rack.
    """
    extracted = {}
    for child_name, parent_name in RELATIONS:
        child_world = apply_transform(child[child_name]['points'], demo_transform)
        parent_points = parent[parent_name]['points']
        parent_params = parent[parent_name]['params']
        pairs = []
        block = 64
        for start in range(0, len(child_world), block):
            delta = child_world[start:start + block, None, :] - parent_points[None, :, :]
            dist = np.linalg.norm(delta, axis=2)
            local_i, local_j = np.where(dist <= INTERACTION_DELTA_M)
            for row, col in zip(local_i, local_j):
                parent_world = parent_points[int(col)]
                child_frame = apply_transform(parent_world.reshape(1, 3), np.linalg.inv(demo_transform))[0]
                pairs.append((child_frame, parent_params[int(col)].copy(), float(dist[row, col])))
        if len(pairs) > MAX_PAIRS:
            anchors = np.vstack([item[0] for item in pairs])
            chosen = set(_farthest_indices(anchors, MAX_PAIRS).tolist())
            pairs = [item for index, item in enumerate(pairs) if index in chosen]
        extracted[(child_name, parent_name)] = pairs
    return extracted


def _condition(points: np.ndarray) -> float:
    centered = points - points.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    return float(singular.min()) if len(singular) else 0.0


def align_subset(child, interactions, subset, spec: dict, demo_transform=None) -> dict:
    """Whole-mug transform for one relationship subset.

    Parent points are realized from stored parameters. A parameter past the end
    of a shortened peg is dropped rather than replaced.
    """
    name = subset_name(subset)
    missing = [subset_name([relation]) for relation in subset if len(interactions[relation]) == 0]
    if missing:
        return {
            'subset': name, 'status': 'no_interaction_points', 'missing': '|'.join(missing),
            'transform': None, 'n_pairs': 0, 'min_singular_m': None, 'lost_correspondences': '',
        }
    source_stack = []
    target_stack = []
    pair_counts = {}
    singular_values = {}
    lost = {}
    for relation in subset:
        child_name, parent_name = relation
        kept_source, kept_target = [], []
        for child_frame, parent_param, _distance in interactions[relation]:
            realized = realize_parent_point(parent_name, parent_param, spec)
            if realized is None:
                continue
            kept_source.append(child_frame)
            kept_target.append(realized)
        lost[subset_name([relation])] = len(interactions[relation]) - len(kept_source)
        if len(kept_source) < MIN_PAIRS:
            return {
                'subset': name, 'status': 'degenerate_interaction',
                'n_pairs': len(kept_source), 'min_singular_m': None,
                'lost_correspondences': lost, 'transform': None, 'missing': '',
            }
        source = np.vstack(kept_source)
        target = np.vstack(kept_target)
        pair_counts[subset_name([relation])] = len(source)
        singular_values[subset_name([relation])] = _condition(source)
        pairwise = kabsch(source, target)
        full = child[child_name]['points']
        source_stack.append(full)
        target_stack.append(apply_transform(full, pairwise))
    status = 'poorly_conditioned' if min(singular_values.values()) < MIN_SINGULAR_VALUE_M else 'ok'
    transform = kabsch(np.vstack(source_stack), np.vstack(target_stack))
    result = {
        'subset': name,
        'status': status,
        'transform': transform,
        'n_pairs': pair_counts,
        'min_singular_m': min(singular_values.values()),
        'lost_correspondences': lost,
        'missing': '',
        'source_stack': np.vstack(source_stack),
        'target_stack': np.vstack(target_stack),
    }
    if demo_transform is not None:
        result.update({
            key: value for key, value in pose_error(transform, demo_transform).items()
            if key != 'relative_transform_check'
        })
    return result


def nearest_icp(source: np.ndarray, target: np.ndarray, initial: np.ndarray, iterations: int = 15) -> np.ndarray:
    """Correspondence-free alignment. Same iteration count for every subset."""
    current = initial.copy()
    for _ in range(iterations):
        moved = apply_transform(source, current)
        delta = moved[:, None, :] - target[None, :, :]
        nearest = np.argmin(np.sum(delta * delta, axis=2), axis=1)
        current = kabsch(source, target[nearest])
    return current


def icp_spread(source: np.ndarray, target: np.ndarray, reference: np.ndarray) -> float:
    """Largest official pose distance of four fixed yaw initializations from reference."""
    spread = 0.0
    for yaw in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2):
        initial = np.eye(4)
        initial[:3, :3] = np.array([
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ])
        estimate = nearest_icp(source, target, initial)
        spread = max(spread, pose_error(estimate, reference)['official_pose_distance'])
    return float(spread)


def rank_reconstructions(rows: list[dict]) -> list[dict]:
    """Lowest official score wins. Degenerate rows stay in the table and out of the tie set."""
    eligible = [row for row in rows if row['status'] == 'ok']
    if not eligible:
        for row in rows:
            row['selected'] = False
            row['tied_with_best'] = False
            row['rank'] = None
        return rows
    def _score(row):
        # Pose distances below 1e-8 m+rad are the same rigid pose. The protocol
        # then breaks the tie by subset name, not by floating-point dust.
        distance = float(row['official_pose_distance'])
        return 0.0 if distance < 1e-8 else distance

    best = min(eligible, key=lambda row: (_score(row), row['subset']))
    for row in rows:
        row['selected'] = row['subset'] == best['subset']
        if row['status'] != 'ok':
            row['tied_with_best'] = False
            row['rank'] = None
            continue
        row['tied_with_best'] = (
            row['translation_m'] - best['translation_m'] <= TIE_TRANSLATION_M
            and row['rotation_deg'] - best['rotation_deg'] <= TIE_ROTATION_DEG
        )
    ordered = sorted(eligible, key=lambda row: (_score(row), row['subset']))
    ranks = {row['subset']: index + 1 for index, row in enumerate(ordered)}
    for row in rows:
        row['rank'] = ranks.get(row['subset'])
    return rows
