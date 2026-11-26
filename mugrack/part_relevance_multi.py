"""Cross-demonstration scores for the oracle part-relationship diagnostic.

The score is not in the PSW paper. Reconstruction of a demonstration from its
own points remains the Experiment 1 procedure. See
results/part_relevance_v2/PROTOCOL.md.
"""
from __future__ import annotations

from mugrack.part_relevance import (
    TIE_ROTATION_DEG,
    TIE_TRANSLATION_M,
    align_subset,
    nominal_spec,
    pose_error,
    subset_name,
    subsets,
)

SCORE_FLOOR = 1e-8


def heldout_catalog() -> list[dict]:
    """Racks that are not any demonstration in the protocol."""
    specs = []

    def add(name, family, **kwargs):
        specs.append({**nominal_spec(), 'name': name, 'family': family, **kwargs})

    for height in (-0.030, -0.012, 0.012, 0.018, 0.035):
        add(f'hold_dz_{height:+.3f}', 'peg_height', peg_dz=height)
    for scale in (0.60, 0.75, 0.90, 1.10, 1.25, 1.45):
        add(f'hold_scale_{scale:.2f}', 'peg_length', peg_length_scale=scale)
    for angle in (-18.0, -12.0, -5.0, 5.0, 10.0, 18.0):
        add(f'hold_angle_{angle:+.0f}', 'peg_angle', peg_angle_deg=angle)
    for radius in (0.022, 0.032, 0.042, 0.058, 0.070):
        add(f'hold_trunk_{radius:.3f}', 'trunk_radius', pole_radius=radius)
    add('hold_bulge_0.055', 'trunk_bulge', bulge_radius=0.055)
    add('hold_short_thick', 'combined', peg_length_scale=0.75, pole_radius=0.050)
    add('hold_raised_tilt', 'combined', peg_dz=0.015, peg_angle_deg=6.0)
    add('hold_long_thin', 'combined', peg_length_scale=1.30, pole_radius=0.030)
    add('hold_low_midtrunk', 'combined', peg_dz=-0.015, pole_radius=0.045)
    add('hold_tilt_long', 'combined', peg_angle_deg=10.0, peg_length_scale=1.15)
    return specs


def pair_alignment(source: dict, target: dict, subset) -> dict:
    """Predict target's placement from source's interaction parameters."""
    aligned = align_subset(
        source['child'], source['interactions'], subset, target['spec'], target['transform'],
    )
    row = {
        'source': source['name'],
        'target': target['name'],
        'subset': subset_name(subset),
        'status': aligned['status'],
        'translation_m': aligned.get('translation_m'),
        'rotation_deg': aligned.get('rotation_deg'),
        'official_pose_distance': aligned.get('official_pose_distance'),
    }
    return row


def aggregate_pairs(pair_rows: list[dict]) -> dict:
    """Mean geometric error. Any failed pair makes the subset ineligible."""
    if not pair_rows or any(row['status'] != 'ok' for row in pair_rows):
        return {
            'status': 'incomplete',
            'n_pairs': len(pair_rows),
            'mean_translation_m': None,
            'mean_rotation_deg': None,
            'mean_official_pose_distance': None,
        }
    def mean(key):
        return float(sum(row[key] for row in pair_rows) / len(pair_rows))
    return {
        'status': 'ok',
        'n_pairs': len(pair_rows),
        'mean_translation_m': mean('translation_m'),
        'mean_rotation_deg': mean('rotation_deg'),
        'mean_official_pose_distance': mean('official_pose_distance'),
    }


def rank_scores(rows: list[dict]) -> list[dict]:
    """Same tolerances as Experiment 1, applied to mean cross-demonstration error."""
    eligible = [row for row in rows if row['status'] == 'ok']
    for row in rows:
        row['selected'] = False
        row['tied_with_best'] = False
        row['rank'] = None
    if not eligible:
        return rows

    def score(row):
        distance = float(row['mean_official_pose_distance'])
        return 0.0 if distance < SCORE_FLOOR else distance

    best = min(eligible, key=lambda row: (score(row), row['subset']))
    for row in rows:
        if row['status'] != 'ok':
            continue
        row['tied_with_best'] = (
            abs(row['mean_translation_m'] - best['mean_translation_m']) <= TIE_TRANSLATION_M
            and abs(row['mean_rotation_deg'] - best['mean_rotation_deg']) <= TIE_ROTATION_DEG
        )
    ordered = sorted(eligible, key=lambda row: (score(row), row['subset']))
    ranks = {row['subset']: index + 1 for index, row in enumerate(ordered)}
    for row in rows:
        row['rank'] = ranks.get(row['subset'])
        row['selected'] = row['subset'] == best['subset']
    return rows
