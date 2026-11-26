"""Selectable Chamfer costs for the upstream pose optimizer.

The default `original` path calls the upstream `mask_and_cost_batch_pt` and does
not change it. The other modes are local alternatives.

Relational labels still define which points may match. Semantic-part
normalization then gives each part the same total weight:

    L = (1/|P|) sum_{p in P} mean_{labels in p} Chamfer(obs_{p,label}, constraint_{p,label})

Within-part density weights replace the uniform mean inside a part by a
weighted mean. A point's weight is the square of its distance to the nearest
other point in the same part, clipped to the 5th–95th percentile of those
distances, then normalized to sum to 1 inside the part. Exact copies get a
near-zero distance and therefore a near-zero weight.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_UPSTREAM = Path(__file__).resolve().parents[1] / '.upstream' / 'shape_warping' / 'src'
if str(_UPSTREAM) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM))

from shape_warping.shape_reconstruction import mask_and_cost_batch_pt  # noqa: E402


def _chamfer(source, target, squared=False):
    if source.numel() == 0 or target.numel() == 0:
        return source.new_zeros(())
    diff = torch.sum((source[:, None, :] - target[None, :, :]) ** 2, dim=2)
    nearest = diff.min(dim=1).values
    if not squared:
        nearest = torch.sqrt(nearest.clamp_min(0))
    return nearest


def _density_weights(points):
    if len(points) <= 1:
        return np.ones(len(points), dtype=np.float64)
    delta = points[:, None, :] - points[None, :, :]
    dist = np.sqrt(np.sum(delta * delta, axis=2))
    np.fill_diagonal(dist, np.inf)
    nearest = dist.min(axis=1)
    nearest = np.clip(nearest, np.quantile(nearest, 0.05), np.quantile(nearest, 0.95))
    weights = nearest ** 2
    total = weights.sum()
    if total <= 0:
        return np.ones(len(points), dtype=np.float64) / len(points)
    return weights / total


def part_cost(obs, constraint, obs_labels, con_labels, part_obs, part_con, *, squared=False, density=False):
    """Equal weight per semantic part. `obs` and `constraint` are (N, 3) tensors."""
    parts = [int(v) for v in np.unique(part_obs)]
    costs = []
    for part in parts:
        obs_index = np.flatnonzero(part_obs == part)
        con_index = np.flatnonzero(part_con == part)
        if len(obs_index) == 0 or len(con_index) == 0:
            continue
        labels = np.unique(obs_labels[obs_index])
        label_costs = []
        label_weights = []
        for label in labels:
            o_rows = obs_index[obs_labels[obs_index] == label]
            c_rows = con_index[con_labels[con_index] == label]
            if len(o_rows) == 0 or len(c_rows) == 0:
                continue
            distances = _chamfer(obs[o_rows], constraint[c_rows], squared=squared)
            if density:
                weights = torch.tensor(_density_weights(obs[o_rows].detach().cpu().numpy()), dtype=obs.dtype, device=obs.device)
                label_costs.append(torch.sum(weights * distances))
            else:
                label_costs.append(distances.mean())
            label_weights.append(1.0)
        if label_costs:
            costs.append(torch.stack(label_costs).mean())
    if not costs:
        raise RuntimeError('no overlapping part labels')
    return torch.stack(costs).mean()


def _group_indices(obs_labels, con_labels, part_obs, part_con, obs_points, density, by_part):
    """Fixed index groups and observation weights. The observation cloud does not move.

    Anisotropic scaling changes distances inside the warped constraint, so those
    nearest neighbours are recomputed every step. Weights live on the fixed
    observation, whose pairwise distances are invariant to the rigid pose and
    are not affected by the constraint's scale.
    """
    groups = []
    if by_part:
        part_ids = [int(v) for v in np.unique(part_obs)]
        buckets = []
        for part in part_ids:
            obs_index = np.flatnonzero(part_obs == part)
            con_index = np.flatnonzero(part_con == part)
            if len(obs_index) == 0 or len(con_index) == 0:
                continue
            label_groups = []
            for label in np.unique(obs_labels[obs_index]):
                o_rows = obs_index[obs_labels[obs_index] == label]
                c_rows = con_index[con_labels[con_index] == label]
                if len(o_rows) == 0 or len(c_rows) == 0:
                    continue
                weights = _density_weights(obs_points[o_rows]) if density else None
                label_groups.append((o_rows, c_rows, weights))
            if label_groups:
                buckets.append(label_groups)
        return buckets
    pooled = []
    for label in np.unique(obs_labels):
        o_rows = np.flatnonzero(obs_labels == label)
        c_rows = np.flatnonzero(con_labels == label)
        if len(o_rows) == 0 or len(c_rows) == 0:
            continue
        pooled.append((o_rows, c_rows, None))
    return [pooled]


def _nearest(source, target, squared):
    """source (N, 3), target (B, M, 3) -> (B, N) nearest distance."""
    dist2 = torch.sum((source[None, :, None, :] - target[:, None, :, :]) ** 2, dim=-1)
    nearest = dist2.min(dim=-1).values
    if squared:
        return nearest
    return torch.sqrt(nearest.clamp_min(0))


def make_cost(mode, obs_labels, part_obs, part_con):
    """Return a function with the upstream signature (observed, warped, canon_labels)."""
    if mode == 'original':
        def cost(observed, warped, canon_labels):
            return mask_and_cost_batch_pt(observed, canon_labels, warped, [obs_labels], switch_sides=True)
        return cost

    squared = mode in ('squared', 'squared_part', 'squared_density')
    density = mode in ('density', 'combined', 'squared_density')
    by_part = mode in ('part', 'combined', 'squared_part', 'squared_density', 'density')
    cache = {}

    def cost(observed, warped, canon_labels):
        if 'groups' not in cache:
            points = observed[0].detach().cpu().numpy()
            cache['groups'] = _group_indices(
                obs_labels, canon_labels[0], part_obs, part_con, points, density, by_part,
            )
            cache['device_weights'] = {}
        device = warped.device
        dtype = warped.dtype
        part_values = []
        for label_groups in cache['groups']:
            label_values = []
            for o_rows, c_rows, weights in label_groups:
                distances = _nearest(observed[0, o_rows], warped[:, c_rows], squared)
                if weights is None:
                    label_values.append(distances.mean(dim=-1))
                else:
                    key = (id(weights), device, dtype)
                    stored = cache['device_weights'].get(key)
                    if stored is None:
                        stored = torch.tensor(weights, dtype=dtype, device=device)
                        cache['device_weights'][key] = stored
                    label_values.append(distances @ stored)
            if label_values:
                stacked = torch.stack(label_values, dim=0)
                part_values.append(stacked.mean(dim=0) if by_part else stacked.sum(dim=0))
        if not part_values:
            raise RuntimeError('no overlapping part labels')
        stacked_parts = torch.stack(part_values, dim=0)
        return stacked_parts.mean(dim=0) if by_part else stacked_parts.sum(dim=0)
    return cost
