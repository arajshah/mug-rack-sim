"""Whole-object alignment objectives for the density experiments.

`kabsch_equal_points` is the Experiment 1–3 objective: every point has weight 1.
`kabsch_part_normalized` gives each semantic part total weight 1, split evenly
across its points, so duplicating a part does not change the result.
`kabsch_unique` gives each distinct coordinate weight 1, which removes exact
duplicates and is the surface-uniform limit of the duplicate mode.

None of these is the upstream Chamfer objective.
"""
from __future__ import annotations

import numpy as np

from mugrack.part_relevance import apply_transform


def weighted_kabsch(source: np.ndarray, target: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Least-squares rigid transform. Weights are positive and need not sum to 1."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if source.shape != target.shape or len(source) != len(weights):
        raise ValueError('source, target and weights must share the point count')
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError('weights must be non-negative and not all zero')
    weights = weights / weights.sum()
    centroid_s = weights @ source
    centroid_t = weights @ target
    centered_s = source - centroid_s
    centered_t = target - centroid_t
    matrix = (centered_s * weights[:, None]).T @ centered_t
    _u, _s, vt = np.linalg.svd(matrix)
    rotation = vt.T @ _u.T
    # Correct reflections so the fitted transform uses a proper rotation.
    if np.linalg.det(rotation) < 0:
        vt = vt.copy()
        vt[-1] *= -1
        rotation = vt.T @ _u.T
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = centroid_t - rotation @ centroid_s
    return transform


def _stack(cup, handle, t_cp, t_hp):
    source = np.vstack([cup, handle])
    target = np.vstack([apply_transform(cup, t_cp), apply_transform(handle, t_hp)])
    return source, target


def kabsch_equal_points(cup, handle, t_cp, t_hp) -> np.ndarray:
    source, target = _stack(cup, handle, t_cp, t_hp)
    return weighted_kabsch(source, target, np.ones(len(source)))


def kabsch_part_normalized(cup, handle, t_cp, t_hp) -> np.ndarray:
    """Each part has total weight 1, independent of its point count."""
    if len(cup) == 0 or len(handle) == 0:
        raise ValueError('both parts need at least one point')
    weights = np.concatenate([np.full(len(cup), 1.0 / len(cup)), np.full(len(handle), 1.0 / len(handle))])
    source, target = _stack(cup, handle, t_cp, t_hp)
    return weighted_kabsch(source, target, weights)


def kabsch_unique(cup, handle, t_cp, t_hp) -> np.ndarray:
    """Exact duplicate coordinates share one weight, split across the copies."""
    source, target = _stack(cup, handle, t_cp, t_hp)
    _unique, inverse, counts = np.unique(np.round(source, 9), axis=0, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    return weighted_kabsch(source, target, weights)


def one_sided_chamfer(source, target, *, squared=False, part_ids_source=None, part_ids_target=None) -> float:
    """Mean nearest-neighbour distance. Part ids, when given, forbid cross-part matches.

    This is a diagnostic of the upstream cost, not a call into the upstream optimizer.
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if part_ids_source is None:
        groups = [(np.arange(len(source)), np.arange(len(target)))]
    else:
        groups = []
        for part in np.unique(part_ids_source):
            groups.append((np.flatnonzero(part_ids_source == part), np.flatnonzero(part_ids_target == part)))
    total = 0.0
    count = 0
    for rows, cols in groups:
        if len(rows) == 0 or len(cols) == 0:
            continue
        delta = source[rows, None, :] - target[None, cols, :]
        dist2 = np.sum(delta * delta, axis=2)
        nearest = dist2.min(axis=1)
        total += float(nearest.sum() if squared else np.sqrt(nearest).sum())
        count += len(rows)
    if count == 0:
        raise ValueError('no points to score')
    return total / count
