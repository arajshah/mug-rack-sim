#!/usr/bin/env python3
"""Stage 3 synthetic SE(3) checks and correspondence counts. CPU only.

Synthetic clouds use seed 0 with 40 points per part and three fixed cases: translation, rotation, and both.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mugrack.alignment_objectives import one_sided_chamfer, weighted_kabsch
from mugrack.part_relevance import apply_transform

OUT = Path('results/chamfer_mechanism_v2')


def rigid(translation, yaw_deg=0.0):
    yaw = np.deg2rad(yaw_deg)
    transform = np.eye(4)
    transform[:3, :3] = [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
    transform[:3, 3] = translation
    return transform


def cloud(rng, count, center):
    return rng.normal(size=(count, 3)) * 0.02 + center


def best_alpha(cup, handle, t_hp, t_cp, *, squared, restricted):
    parts = np.array([0] * len(cup) + [1] * len(handle))
    constraint = np.vstack([apply_transform(cup, t_cp), apply_transform(handle, t_hp)])
    alphas = np.linspace(0, 1, 21)
    losses = []
    for alpha in alphas:
        # Interpolate translation and yaw independently. This is a path, not a geodesic.
        trans = (1 - alpha) * t_hp[:3, 3] + alpha * t_cp[:3, 3]
        yaw = (1 - alpha) * np.degrees(np.arctan2(t_hp[1, 0], t_hp[0, 0])) + alpha * np.degrees(np.arctan2(t_cp[1, 0], t_cp[0, 0]))
        moved = apply_transform(np.vstack([cup, handle]), rigid(trans, yaw))
        losses.append(one_sided_chamfer(
            moved, constraint, squared=squared,
            part_ids_source=parts if restricted else None,
            part_ids_target=parts if restricted else None,
        ))
    return float(alphas[int(np.argmin(losses))]), float(min(losses))


def cross_part_fraction(cup, handle, t_hp, t_cp):
    constraint = np.vstack([apply_transform(cup, t_cp), apply_transform(handle, t_hp)])
    parts_c = np.array([0] * len(cup) + [1] * len(handle))
    obs = np.vstack([cup, handle])
    # At the HP pose, how often a cup point's nearest constraint point is a handle point.
    moved = apply_transform(obs, t_hp)
    delta = moved[:, None, :] - constraint[None, :, :]
    nearest = np.argmin(np.sum(delta * delta, axis=2), axis=1)
    cup_rows = np.arange(len(cup))
    return float(np.mean(parts_c[nearest[cup_rows]] == 1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    cup = cloud(rng, 40, np.array([0.0, 0.0, 0.1]))
    handle = cloud(rng, 40, np.array([0.0, 0.12, 0.12]))
    cases = {
        'translation': (rigid([0, 0, 0]), rigid([0, 0, 0.03])),
        'rotation': (rigid([0.1, 0, 0.1], 0), rigid([0.1, 0, 0.1], 25)),
        'both': (rigid([0.1, -0.05, 0.12], -10), rigid([0.12, -0.02, 0.15], 15)),
    }
    rows = []
    for name, (t_hp, t_cp) in cases.items():
        for ratio in (1, 5):
            cup_use = np.vstack([cup] * ratio)
            for squared in (False, True):
                for restricted in (False, True):
                    alpha, loss = best_alpha(cup_use, handle, t_hp, t_cp, squared=squared, restricted=restricted)
                    rows.append({'case': name, 'cup_copies': ratio, 'squared': squared, 'restricted': restricted,
                                 'argmin_alpha': alpha, 'min_loss': loss})
        rows.append({'case': name, 'cross_part_fraction_at_hp': cross_part_fraction(cup, handle, t_hp, t_cp)})
    # Known-correspondence Kabsch on the same clouds, equal vs part-normalized weights.
    t_hp, t_cp = cases['both']
    source = np.vstack([np.vstack([cup] * 5), handle])
    target = np.vstack([apply_transform(np.vstack([cup] * 5), t_cp), apply_transform(handle, t_hp)])
    equal = weighted_kabsch(source, target, np.ones(len(source)))
    part_w = np.concatenate([np.full(len(cup) * 5, 1 / (5 * len(cup))), np.full(len(handle), 1 / len(handle))])
    balanced = weighted_kabsch(source, target, part_w)
    summary = {
        'landscape': rows,
        'kabsch_equal_translation_m': float(np.linalg.norm(equal[:3, 3] - t_hp[:3, 3])),
        'kabsch_balanced_translation_m': float(np.linalg.norm(balanced[:3, 3] - t_hp[:3, 3])),
    }
    (OUT / 'synthetic.json').write_text(json.dumps(summary, indent=1) + '\n')
    for row in rows:
        if 'argmin_alpha' in row:
            print(row['case'], 'x', row['cup_copies'], 'sq', row['squared'], 'rest', row['restricted'], 'alpha', row['argmin_alpha'])


if __name__ == '__main__':
    main()
