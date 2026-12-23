"""Poses, handle/peg geometry, and quaternion helpers.

The handle opening is the gap in the capsule collision proxy, not a measured
feature of the visual mesh. HOLE_CENTER_LOCAL sits in the positive-clearance
part of that gap (about y=0.099, z=0.120 in the mug frame).
Pose analysis checks peg crossings against the handle opening and collision clearance.
"""
from __future__ import annotations

import numpy as np

PEG_RADIUS = 0.0125
HOLE_CENTER_LOCAL = np.array([0.0, 0.099, 0.120])
# Opening of the handle in the mug frame. A peg that merely crosses the
# infinite local-x = 0 plane is not threaded; the crossing has to land here.
HOLE_Y_RANGE = (0.086, 0.112)
HOLE_Z_RANGE = (0.098, 0.145)

# Copied from mug_on_rack.xml. Nominal trial scenes reuse these strings so the
# compiled capsules match the baseline files.
NOMINAL_PEG_FROMTO = {
    'rack_peg_x_pos': '0 0 0.194 0.15 0 0.265',
    'rack_peg_x_neg': '0 0 0.194 -0.15 0 0.265',
    'rack_peg_y_pos': '0 0 0.394 0 0.14 0.466',
    'rack_peg_y_neg': '0 0 0.394 0 -0.14 0.466',
}
HANDLE_FROMTO = {
    'mug_handle_lower': '0 0.069 0.063 0 0.114 0.078',
    'mug_handle_outer_lower': '0 0.114 0.078 0 0.132 0.133',
    'mug_handle_outer_upper': '0 0.132 0.133 0 0.105 0.165',
    'mug_handle_upper': '0 0.105 0.165 0 0.069 0.165',
}
HANDLE_RADIUS = 0.010
CUP_CENTER = np.array([0.0, 0.0, 0.107])
CUP_RADIUS = 0.076
CUP_HALF_HEIGHT = 0.105


def parse_fromto(text: str) -> tuple[np.ndarray, np.ndarray]:
    vals = [float(part) for part in text.split()]
    if len(vals) != 6:
        raise ValueError(f'expected 6 fromto values, got {text!r}')
    return np.array(vals[:3], dtype=float), np.array(vals[3:], dtype=float)


def format_fromto(a, b) -> str:
    nums = [float(v) for v in list(a) + list(b)]
    return ' '.join(f'{v:.6g}' for v in nums)


NOMINAL_PEGS = {name: parse_fromto(text) for name, text in NOMINAL_PEG_FROMTO.items()}
HANDLE_CAPSULES = [(*parse_fromto(text), HANDLE_RADIUS) for text in HANDLE_FROMTO.values()]


def axis_angle_quat(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    half = 0.5 * float(angle)
    s = np.sin(half)
    return np.array([np.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=float)


def quat_mul(q1, q2) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def quat_normalize(q) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return q


def euler_quat(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """R = Rz(yaw) @ Ry(pitch) @ Rx(roll). Angles are degrees. Quaternion is wxyz."""
    q = quat_mul(
        axis_angle_quat([0, 0, 1], np.deg2rad(yaw_deg)),
        quat_mul(
            axis_angle_quat([0, 1, 0], np.deg2rad(pitch_deg)),
            axis_angle_quat([1, 0, 0], np.deg2rad(roll_deg)),
        ),
    )
    return quat_normalize(q)


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = quat_normalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


def dist_point_segment(point, a, b):
    point = np.asarray(point, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 0:
        return float(np.linalg.norm(point - a)), a.copy(), 0.0
    t = float(np.clip(np.dot(point - a, ab) / denom, 0.0, 1.0))
    closest = a + t * ab
    return float(np.linalg.norm(point - closest)), closest, t


def clearance_at(local_point, peg_radius: float = PEG_RADIUS) -> float:
    """Signed gap between a peg centerline point and mug collision solids.

    Positive means the peg centerline clears the cup and the handle capsules
    by at least ``peg_radius``.
    """
    point = np.asarray(local_point, dtype=float)
    gaps = []
    for a, b, radius in HANDLE_CAPSULES:
        dist, _, _ = dist_point_segment(point, a, b)
        gaps.append(dist - radius - peg_radius)
    z0 = CUP_CENTER[2] - CUP_HALF_HEIGHT
    z1 = CUP_CENTER[2] + CUP_HALF_HEIGHT
    if z0 <= point[2] <= z1:
        radial = float(np.hypot(point[0] - CUP_CENTER[0], point[1] - CUP_CENTER[1]))
        gaps.append(radial - CUP_RADIUS - peg_radius)
    return float(min(gaps))


def segment_crosses_handle_plane(pos, rotation, a, b):
    """Where the peg segment crosses the mug plane local-x = 0.

    Returns (t, world_point) with t in [0, 1], or None if it misses the segment.
    """
    normal = rotation[:, 0]
    direction = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    denom = float(np.dot(direction, normal))
    if abs(denom) < 1e-9:
        return None
    t = float(np.dot(np.asarray(pos, dtype=float) - np.asarray(a, dtype=float), normal) / denom)
    if t < -1e-6 or t > 1.0 + 1e-6:
        return None
    t = float(np.clip(t, 0.0, 1.0))
    point = np.asarray(a, dtype=float) + t * direction
    return t, point


def analyze_pose(pos, quat, pegs=None, peg_radius: float = PEG_RADIUS) -> dict:
    """Handle/hook relation for one mug pose against a peg set."""
    pos = np.asarray(pos, dtype=float)
    quat = quat_normalize(quat)
    rotation = quat_to_mat(quat)
    hole = pos + rotation @ HOLE_CENTER_LOCAL
    pegs = pegs or NOMINAL_PEGS

    closest = None
    best_threaded = None
    for name, (a, b) in pegs.items():
        center_dist, _, near_t = dist_point_segment(hole, a, b)
        signed = float(center_dist - peg_radius)
        hit = segment_crosses_handle_plane(pos, rotation, a, b)
        clearance = None
        peg_t = None
        local = None
        in_opening = False
        if hit is not None:
            peg_t, point = hit
            local = rotation.T @ (point - pos)
            clearance = clearance_at(local, peg_radius)
            in_opening = (
                HOLE_Y_RANGE[0] <= float(local[1]) <= HOLE_Y_RANGE[1]
                and HOLE_Z_RANGE[0] <= float(local[2]) <= HOLE_Z_RANGE[1]
            )
        entry = {
            'peg_name': name,
            'handle_hook_distance_m': signed,
            'near_t': float(near_t),
            'peg_t': None if peg_t is None else float(peg_t),
            'clearance_m': None if clearance is None else float(clearance),
            'threaded': bool(in_opening and clearance is not None and clearance >= 0.0),
            'local_hit': None if local is None else [float(v) for v in local],
        }
        if closest is None or signed < closest['handle_hook_distance_m']:
            closest = entry
        if entry['threaded'] and (best_threaded is None or clearance > best_threaded['clearance_m']):
            best_threaded = entry

    chosen = best_threaded or closest
    return {
        'hole_center_world': [float(v) for v in hole],
        'handle_hook_distance_m': None if closest is None else closest['handle_hook_distance_m'],
        'closest_peg': None if closest is None else closest['peg_name'],
        'threaded': bool(best_threaded is not None),
        'peg_name': None if chosen is None else chosen['peg_name'],
        'peg_t': None if chosen is None else chosen['peg_t'],
        'clearance_m': None if chosen is None else chosen['clearance_m'],
        'local_hit': None if chosen is None else chosen['local_hit'],
    }


def pose_through_local_point(peg_name, t, local_y, local_z, yaw_deg, pitch_deg, roll_deg, pegs=None):
    """Place the mug so peg parameter ``t`` passes through local (0, y, z).

    ``t`` may lie slightly outside [0, 1] to park the hole beyond a tip.
    """
    pegs = pegs or NOMINAL_PEGS
    a, b = pegs[peg_name]
    point = np.asarray(a, dtype=float) + float(t) * (np.asarray(b, dtype=float) - np.asarray(a, dtype=float))
    quat = euler_quat(yaw_deg, pitch_deg, roll_deg)
    pos = point - quat_to_mat(quat) @ np.array([0.0, local_y, local_z], dtype=float)
    return pos, quat


def identity_quat() -> np.ndarray:
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
