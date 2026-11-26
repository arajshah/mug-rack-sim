#!/usr/bin/env python3
"""Stage 6: cross-demonstration scores with equal and part-normalized Kabsch.

Uses the capability-valid demonstration set: D0, the original raised-handle
demonstration (capability-valid), Dcup, and Rpeg. D2 from Experiment 2 is not
capability-valid; its replacement is scored as a separate rack-only pair.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

from mugrack.alignment_objectives import weighted_kabsch
from mugrack.density import mug_by_name
from mugrack.mug_geom import (
    align_mug,
    retarget_point,
    sample_mug_parts,
)
from mugrack.part_relevance import (
    DEMO_POS,
    DEMO_QUAT,
    MIN_PAIRS,
    MIN_SINGULAR_VALUE_M,
    _condition,
    apply_transform,
    extract_interactions,
    kabsch,
    nominal_spec,
    pose_error,
    realize_parent_point,
    sample_parent_parts,
    subset_name,
    subsets,
    transform_from_pose,
)
from mugrack.part_relevance_multi import rank_scores

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'part_relevance_v5'
ELIGIBLE = (
    'cup-peg', 'cup-peg+cup-trunk', 'cup-trunk', 'handle-peg', 'handle-peg+cup-peg',
    'handle-peg+cup-peg+cup-trunk', 'handle-peg+cup-trunk',
)


def _pose(path):
    text = Path(path).read_text()
    found = re.search(r'<body name="mug" pos="([^"]+)"(?: quat="([^"]+)")?', text)
    position = np.array([float(v) for v in found.group(1).split()])
    quat = np.array([float(v) for v in found.group(2).split()]) if found.group(2) else np.array([1.0, 0, 0, 0])
    return position, quat


def align(source, target, interactions, subset, rack, reference, normalized):
    stacks = []
    for relation in subset:
        child_name, _parent = relation
        kept_s, kept_t = [], []
        for child_frame, parent_param, _distance in interactions[relation]:
            realized = realize_parent_point(_parent, parent_param, rack)
            if realized is None:
                continue
            kept_s.append(retarget_point(child_frame, child_name, source, target))
            kept_t.append(realized)
        if len(kept_s) < MIN_PAIRS:
            return None
        local, world = np.vstack(kept_s), np.vstack(kept_t)
        pairwise = kabsch(local, world)
        full = sample_mug_parts(target)[child_name]['points']
        stacks.append((full, apply_transform(full, pairwise)))
    source_pts = np.vstack([item[0] for item in stacks])
    target_pts = np.vstack([item[1] for item in stacks])
    if normalized:
        weights = np.concatenate([np.full(len(item[0]), 1.0 / len(item[0])) for item in stacks])
        transform = weighted_kabsch(source_pts, target_pts, weights)
    else:
        transform = kabsch(source_pts, target_pts)
    return pose_error(transform, reference)


def score_group(demos, names, normalized):
    rows = []
    for subset in subsets():
        if subset_name(subset) not in ELIGIBLE:
            continue
        distances = []
        ok = True
        for source_name, target_name in ((a, b) for a in names for b in names if a != b):
            source, target = demos[source_name], demos[target_name]
            error = align(source['geom'], target['geom'], source['interactions'], subset, target['rack'], target['transform'], normalized)
            if error is None:
                ok = False
                break
            distances.append(error)
        rows.append({
            'subset': subset_name(subset),
            'status': 'ok' if ok else 'incomplete',
            'mean_official_pose_distance': None if not ok else float(np.mean([e['official_pose_distance'] for e in distances])),
            'mean_translation_m': None if not ok else float(np.mean([e['translation_m'] for e in distances])),
            'mean_rotation_deg': None if not ok else float(np.mean([e['rotation_deg'] for e in distances])),
        })
    return rank_scores(rows)


def build_exp3():
    scenes = ROOT / 'results' / 'part_relevance_v3' / 'scenes'
    rack = nominal_spec()
    raised = {**rack, 'name': 'Rpeg', 'peg_dz': 0.025}

    def make(name, geom_name, rack_spec, position, quat):
        geom = mug_by_name(geom_name)
        transform = transform_from_pose(position, quat)
        return {
            'geom': geom, 'rack': rack_spec, 'transform': transform,
            'interactions': extract_interactions(sample_mug_parts(geom), sample_parent_parts(rack_spec), transform),
        }

    handle_pos, handle_quat = _pose(scenes / 'ref_handle_dz_+0.025_0.xml')
    cup_pos, cup_quat = _pose(scenes / 'ref_cup_radius_0.082_0.xml')
    rpeg = sorted(scenes.glob('ref_Rpeg_*.xml'))[0]
    r_pos, r_quat = _pose(rpeg)
    return {
        'D0': make('D0', 'nominal', rack, DEMO_POS, DEMO_QUAT),
        'Dhandle': make('Dhandle', 'handle_dz_+0.025', rack, handle_pos, handle_quat),
        'Dcup': make('Dcup', 'cup_radius_0.082', rack, cup_pos, cup_quat),
        'Rpeg': make('Rpeg', 'nominal', raised, r_pos, r_quat),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    demos = build_exp3()
    groups = {
        'single': ['D0'],
        'rack_only': ['D0', 'Rpeg'],
        'mug_only': ['D0', 'Dhandle', 'Dcup'],
        'mug_and_rack': ['D0', 'Dhandle', 'Dcup', 'Rpeg'],
    }
    rows = []
    for normalized, label in ((False, 'equal_kabsch'), (True, 'part_normalized_kabsch')):
        for strategy, names in groups.items():
            if strategy == 'single':
                ranked = []
                for subset in subsets():
                    if subset_name(subset) not in ELIGIBLE:
                        continue
                    error = align(demos['D0']['geom'], demos['D0']['geom'], demos['D0']['interactions'], subset, demos['D0']['rack'], demos['D0']['transform'], normalized)
                    ranked.append({'subset': subset_name(subset), 'status': 'ok',
                                   'official_pose_distance': error['official_pose_distance'],
                                   'translation_m': error['translation_m'], 'rotation_deg': error['rotation_deg']})
                from mugrack.part_relevance import rank_reconstructions
                ranked = rank_reconstructions(ranked)
            else:
                ranked = score_group(demos, names, normalized)
            for row in ranked:
                rows.append({'objective': label, 'strategy': strategy, **row})
            chosen = next(r['subset'] for r in ranked if r['selected'])
            tied = [r['subset'] for r in ranked if r['tied_with_best']]
            print(label, strategy, 'selects', chosen, 'ties', tied, flush=True)
    with (OUT / 'selection.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
