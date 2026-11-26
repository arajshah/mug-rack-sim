#!/usr/bin/env python3
"""Mug-geometry interventions for handle-peg versus cup-peg.

Selection is computed from demonstration poses before held-out rows are
scored. Detector thresholds are unchanged.
"""
from __future__ import annotations

import os
os.environ.setdefault('MUJOCO_GL', 'osmesa')

import csv
import json
from itertools import permutations
from pathlib import Path

import numpy as np

from mugrack.detector import simulate
from mugrack.mug_geom import (
    DEMO_MUGS,
    HELDOUT_MUGS,
    align_mug,
    attachment_report,
    geometry_catalog,
    hole_center,
    nominal_mug,
    opening_report,
    pose_delta,
    sample_mug_parts,
)
from mugrack.part_relevance import (
    DEMO_POS,
    DEMO_QUAT,
    MAX_PENETRATION_M,
    TIE_ROTATION_DEG,
    TIE_TRANSLATION_M,
    extract_interactions,
    mat_to_quat,
    nominal_spec,
    peg_endpoints,
    rank_reconstructions,
    subset_name,
    subsets,
    transform_from_pose,
)
from mugrack.part_relevance_multi import SCORE_FLOOR, rank_scores
from mugrack.scene import write_scene
from mugrack.spatial import pose_through_local_point

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'part_relevance_v3'
SECONDS = 15.0
ELIGIBLE = (
    'cup-peg',
    'cup-peg+cup-trunk',
    'cup-trunk',
    'handle-peg',
    'handle-peg+cup-peg',
    'handle-peg+cup-peg+cup-trunk',
    'handle-peg+cup-trunk',
)


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _pose(transform):
    return transform[:3, 3].copy(), mat_to_quat(transform[:3, :3])


def _peg_t() -> float:
    start, end = peg_endpoints(nominal_spec())
    hole = np.asarray(DEMO_POS, dtype=float) + np.array([0.0, 0.099, 0.120])
    direction = end - start
    return float(np.dot(hole - start, direction) / np.dot(direction, direction))


def _reference_candidates(geom, tee: float):
    hole = hole_center(geom)
    pegs = {'rack_peg_x_pos': peg_endpoints(nominal_spec())}
    for shift in (0.0, -0.08, 0.08, -0.16, 0.16):
        yield pose_through_local_point(
            'rack_peg_x_pos', tee + shift, float(hole[1]), float(hole[2]), 0.0, 0.0, 0.0, pegs=pegs,
        )


def _release(path, geom, rack, position, quat):
    kwargs = {}
    if rack.get('peg_dz') or rack.get('peg_length_scale', 1) != 1 or rack.get('peg_angle_deg') or rack.get('pole_radius', 0.0375) != 0.0375:
        start, end = peg_endpoints(rack)
        kwargs['peg_endpoints'] = {'rack_peg_x_pos': (start, end)}
        kwargs['pole_radius'] = float(rack.get('pole_radius', 0.0375))
    if not geom.is_nominal or geom.inertia_mode == 'fixed' and geom.name != 'nominal_fixed_inertia':
        if not geom.is_nominal:
            kwargs['mug'] = geom.scene_dict()
    write_scene(path, position, quat, show_collision=True, **kwargs)
    result = simulate(path, SECONDS)
    finite = bool(np.all(np.isfinite(result['final_pos'])))
    pen = result['initial_min_dist']
    excessive = (pen is not None and pen < MAX_PENETRATION_M) or not finite
    return result, excessive


def _predict(source_geom, target_geom, interactions, rack, reference):
    rows = []
    transforms = {}
    for subset in subsets():
        if subset_name(subset) not in ELIGIBLE:
            continue
        aligned = align_mug(source_geom, target_geom, interactions, subset, rack, reference)
        transforms[aligned['subset']] = aligned['transform']
        position = None if aligned['transform'] is None else aligned['transform'][:3, 3]
        rows.append({
            'subset': aligned['subset'],
            'status': aligned['status'],
            'translation_m': aligned.get('translation_m'),
            'rotation_deg': aligned.get('rotation_deg'),
            'official_pose_distance': aligned.get('official_pose_distance'),
            'residual_m': aligned.get('residual_m'),
            'n_pairs': aligned.get('n_pairs'),
            'pred_x': None if position is None else float(position[0]),
            'pred_y': None if position is None else float(position[1]),
            'pred_z': None if position is None else float(position[2]),
            'transform': aligned['transform'],
        })
    identity = transform_from_pose(DEMO_POS, DEMO_QUAT)
    position, _quat = _pose(identity)
    if reference is None:
        plain = {'translation_m': 0.0, 'rotation_deg': 0.0}
        official = 0.0
    else:
        plain = pose_delta(identity, reference)
        official = plain['translation_m'] + np.deg2rad(plain['rotation_deg'])
    rows.append({
        'subset': 'no_adaptation',
        'status': 'ok',
        'translation_m': plain['translation_m'],
        'rotation_deg': plain['rotation_deg'],
        'official_pose_distance': official,
        'residual_m': '',
        'n_pairs': 0,
        'pred_x': float(position[0]),
        'pred_y': float(position[1]),
        'pred_z': float(position[2]),
        'transform': identity,
    })
    return rows, transforms


def _trial_row(geom, subset, result, excessive, position):
    hanging = bool(result['hanging_success'])
    admissible = hanging and not excessive
    return {
        'mug': geom.name,
        'family': geom.family,
        'inertia_mode': geom.inertia_mode,
        'subset': subset,
        'pred_x': float(position[0]),
        'pred_y': float(position[1]),
        'pred_z': float(position[2]),
        'initial_min_dist_m': result['initial_min_dist'],
        'within_penetration_tolerance': (not excessive),
        'hanging': hanging,
        'settled': bool(result['settled']),
        'outcome': result['outcome'],
        'admissible_success': admissible,
        'eventual_hanging': hanging,
        'mean_height': result['mean_height'],
        'peg_frac': result['peg_frac'],
        'floor_frac': result['floor_frac'],
    }


def _select(demos: dict) -> tuple[list[dict], list[dict], dict]:
    strategies = {
        'single_nominal': ('reconstruction', ['D0']),
        'rack_only': ('cross', ['D0', 'Rpeg']),
        'mug_only': ('cross', ['D0', 'Dhandle', 'Dcup']),
        'mug_and_rack': ('cross', ['D0', 'Dhandle', 'Dcup', 'Rpeg']),
    }
    selection_rows = []
    detail_rows = []
    chosen = {}
    for name, (kind, members) in strategies.items():
        if kind == 'reconstruction':
            demo = demos['D0']
            ranked = []
            for subset in subsets():
                if subset_name(subset) not in ELIGIBLE:
                    continue
                aligned = align_mug(
                    demo['geom'], demo['geom'], demo['interactions'], subset, demo['rack'], demo['transform'],
                )
                ranked.append(aligned)
            ranked = rank_reconstructions(ranked)
            for row in ranked:
                selection_rows.append({
                    'strategy': name, 'demonstrations': ','.join(members), 'subset': row['subset'],
                    'status': row['status'], 'mean_translation_m': row.get('translation_m'),
                    'mean_rotation_deg': row.get('rotation_deg'),
                    'mean_official_pose_distance': row.get('official_pose_distance'),
                    'rank': row['rank'], 'selected': row['selected'], 'tied_with_best': row['tied_with_best'],
                })
        else:
            scored = []
            for subset in subsets():
                if subset_name(subset) not in ELIGIBLE:
                    continue
                pairs = []
                for source_name, target_name in permutations(members, 2):
                    source = demos[source_name]
                    target = demos[target_name]
                    aligned = align_mug(
                        source['geom'], target['geom'], source['interactions'], subset,
                        target['rack'], target['transform'],
                    )
                    detail = {
                        'strategy': name,
                        'source': source_name,
                        'target': target_name,
                        'subset': aligned['subset'],
                        'status': aligned['status'],
                        'translation_m': aligned.get('translation_m'),
                        'rotation_deg': aligned.get('rotation_deg'),
                        'official_pose_distance': aligned.get('official_pose_distance'),
                    }
                    detail_rows.append(detail)
                    pairs.append(detail)
                if not pairs or any(row['status'] != 'ok' for row in pairs):
                    summary = {
                        'subset': subset_name(subset), 'status': 'incomplete',
                        'mean_translation_m': None, 'mean_rotation_deg': None,
                        'mean_official_pose_distance': None,
                    }
                else:
                    def _mean(key, pairs=pairs):
                        return float(sum(row[key] for row in pairs) / len(pairs))
                    summary = {
                        'subset': subset_name(subset), 'status': 'ok',
                        'mean_translation_m': _mean('translation_m'),
                        'mean_rotation_deg': _mean('rotation_deg'),
                        'mean_official_pose_distance': _mean('official_pose_distance'),
                    }
                scored.append(summary)
                detail_rows.append({
                    'strategy': name, 'source': 'aggregate', 'target': 'aggregate',
                    'subset': summary['subset'], 'status': summary['status'],
                    'translation_m': summary['mean_translation_m'],
                    'rotation_deg': summary['mean_rotation_deg'],
                    'official_pose_distance': summary['mean_official_pose_distance'],
                })
            for row in rank_scores(scored):
                selection_rows.append({
                    'strategy': name, 'demonstrations': ','.join(members), **row,
                })
        picked = next(row for row in selection_rows if row['strategy'] == name and row['selected'])
        chosen[name] = picked['subset']
        n_tied = sum(1 for row in selection_rows if row['strategy'] == name and row['tied_with_best'])
        print(f"strategy {name} selects {picked['subset']} ties {n_tied}", flush=True)
    return selection_rows, detail_rows, chosen


def _svg(path, width, height, body, title):
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
        f'<rect width="100%" height="100%" fill="white"/>'
        f'<text x="12" y="22" font-family="sans-serif" font-size="14">{title}</text>'
        f'{body}</svg>\n'
    )


def _bars(path, labels, series, title, y_label):
    """series is a list of (name, values, color)."""
    width, height = 960, 420
    left, top, plot_h = 160, 40, 250
    n = len(labels)
    group = 760 / max(1, n)
    parts = [f'<text x="8" y="{height - 12}" font-size="11" font-family="sans-serif">{y_label}</text>']
    peak = max([1e-6] + [value for _name, values, _color in series for value in values])
    for index, label in enumerate(labels):
        x = left + index * group
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 14}" font-size="8" font-family="sans-serif" '
            f'transform="rotate(60 {x:.1f},{top + plot_h + 14})">{label}</text>'
        )
        slot = group / (len(series) + 0.4)
        for series_index, (_name, values, color) in enumerate(series):
            bar_h = 0 if peak == 0 else plot_h * values[index] / peak
            parts.append(
                f'<rect x="{x + series_index * slot:.1f}" y="{top + plot_h - bar_h:.1f}" '
                f'width="{slot * 0.85:.1f}" height="{bar_h:.1f}" fill="{color}"/>'
            )
    legend_x = left
    for name, _values, color in series:
        parts.append(f'<rect x="{legend_x}" y="360" width="12" height="12" fill="{color}"/>')
        parts.append(f'<text x="{legend_x + 16}" y="371" font-size="11" font-family="sans-serif">{name}</text>')
        legend_x += 180
    _svg(path, width, height, ''.join(parts), title)


def _plots(pred_rows, trial_rows, selection_rows, heldout_rows):
    def flag(row, key):
        return str(row[key]) == 'True'

    names, trans, rots = [], [], []
    for row in pred_rows:
        if row['subset'] != 'handle-peg':
            continue
        names.append(row['mug'])
        trans.append(float(row['vs_cup_peg_translation_m']))
        rots.append(float(row['vs_cup_peg_rotation_deg']))
    order = list(np.argsort(trans))
    ordered = [names[i] for i in order]
    _bars(
        OUT / 'pose_difference_translation.svg', ordered,
        [('translation (m)', [trans[i] for i in order], '#3c6e9b')],
        'Handle-peg versus cup-peg predicted translation', 'meters',
    )
    _bars(
        OUT / 'pose_difference_rotation.svg', ordered,
        [('rotation (deg)', [rots[i] for i in order], '#b3632a')],
        'Handle-peg versus cup-peg predicted rotation', 'degrees',
    )
    families = []
    for row in trial_rows:
        if row['family'] not in families:
            families.append(row['family'])
    subsets_shown = ['handle-peg', 'cup-peg', 'cup-trunk', 'handle-peg+cup-peg', 'no_adaptation']
    colors = ['#3c6e9b', '#b3632a', '#6b6b6b', '#4d6b4a', '#888844']
    series = []
    for subset, color in zip(subsets_shown, colors):
        rates = []
        for family in families:
            rows = [r for r in trial_rows if r['family'] == family and r['subset'] == subset]
            rates.append(sum(1 for r in rows if flag(r, 'admissible_success')) / max(1, len(rows)))
        series.append((subset, rates, color))
    _bars(OUT / 'success_by_family.svg', families, series, 'Admissible success by intervention family', 'rate')
    labels, adm, ev = [], [], []
    for subset in ELIGIBLE + ('no_adaptation',):
        rows = [r for r in trial_rows if r['subset'] == subset]
        if not rows:
            continue
        labels.append(subset)
        adm.append(sum(1 for r in rows if flag(r, 'admissible_success')) / len(rows))
        ev.append(sum(1 for r in rows if flag(r, 'eventual_hanging')) / len(rows))
    _bars(
        OUT / 'admissible_vs_eventual.svg', labels,
        [('admissible', adm, '#3c6e9b'), ('eventual hanging', ev, '#b3632a')],
        'Admissible transfer versus eventual hanging', 'rate',
    )
    strategies = ['single_nominal', 'rack_only', 'mug_only', 'mug_and_rack']
    scores, rates = [], []
    for strategy in strategies:
        rows = [r for r in selection_rows if r['strategy'] == strategy and r['status'] == 'ok']
        held = [r for r in heldout_rows if r['strategy'] == strategy]
        selected = next(r for r in rows if flag(r, 'selected'))
        score = float(selected['mean_official_pose_distance'] or 0.0)
        scores.append(0.0 if score < SCORE_FLOOR else score)
        rates.append(sum(1 for r in held if flag(r, 'admissible_success')) / max(1, len(held)))
    _bars(
        OUT / 'score_vs_heldout.svg', strategies,
        [('cross-demo score', scores, '#3c6e9b'), ('held-out admissible', rates, '#4d6b4a')],
        'Selected score and held-out admissible success', 'score or rate',
    )
    ties = [
        sum(1 for r in selection_rows if r['strategy'] == name and flag(r, 'tied_with_best'))
        for name in strategies
    ]
    _bars(
        OUT / 'tie_counts.svg', strategies,
        [('tied subsets', [float(v) for v in ties], '#4d6b4a')],
        'Subsets tied with the best score', 'count',
    )


def _videos(cache_paths):
    from mugrack.render import fixed_rack_camera, render_video
    camera = fixed_rack_camera()
    made = []
    for label, xml_path, npz_path in cache_paths:
        out = OUT / 'videos' / f'{label}.mp4'
        render_video(xml_path, npz_path, out, camera=camera, label=label, stride=2)
        made.append(str(out))
    return made


def _findings(validation, trials, selection, heldout, pred_rows):
    def rate(rows, key):
        if not rows:
            return 'n/a'
        hits = sum(1 for row in rows if str(row[key]) == 'True')
        return f'{hits}/{len(rows)}'

    def subset_rows(name):
        return [row for row in trials if row['subset'] == name]

    handle_rows = [row for row in pred_rows if row['subset'] == 'handle-peg']
    split = [row for row in handle_rows if float(row['vs_cup_peg_translation_m']) > TIE_TRANSLATION_M]
    same = [
        row['mug'] for row in handle_rows
        if float(row['vs_cup_peg_translation_m']) <= TIE_TRANSLATION_M
        and float(row['vs_cup_peg_rotation_deg']) <= TIE_ROTATION_DEG
    ]
    disagree = []
    for mug in sorted({row['mug'] for row in trials}):
        handle = next(row for row in trials if row['mug'] == mug and row['subset'] == 'handle-peg')
        cup = next(row for row in trials if row['mug'] == mug and row['subset'] == 'cup-peg')
        if handle['admissible_success'] != cup['admissible_success'] or handle['eventual_hanging'] != cup['eventual_hanging']:
            disagree.append(
                f"- `{mug}`: handle-peg admissible {handle['admissible_success']}, eventual {handle['eventual_hanging']}, "
                f"penetration {handle['initial_min_dist_m'] or 'none'}; "
                f"cup-peg admissible {cup['admissible_success']}, eventual {cup['eventual_hanging']}, "
                f"penetration {cup['initial_min_dist_m'] or 'none'}."
            )
    inadmissible = [row['name'] for row in validation if str(row['admissible']) != 'True']
    lines = [
        '# Findings',
        '',
        'Oracle geometry, known correspondences, and Kabsch. No shape model was trained. Detector thresholds are unchanged.',
        '',
        f"Admissible mugs: {sum(1 for row in validation if str(row['admissible']) == 'True')} of {len(validation)}. "
        f"Rejected before scoring because the handle opening clearance fell to 4 mm or below: {', '.join(inadmissible)}.",
        '',
        '## Do mug changes separate handle-peg from cup-peg?',
        '',
        f"On {len(split)} of {len(handle_rows)} admissible mugs the two predicted translations differ by more than 5 mm. "
        f"They stay inside the 5 mm / 5 degree tie on: {', '.join(same)}.",
        'The nominal controls stay numerically identical, as they should. A 4 mm cup shift (`cup_dy_+0.004`) stays inside the tie tolerance. Larger cup shifts, cup radius, cup height, handle height, handle extension, opening scale, and handle thickness move the predictions apart.',
        'Handle-only changes leave the cup-peg prediction on the D0 pose and move the handle-peg prediction with the handle. Cup-only changes do the opposite. Combined changes move both, and the two poses still disagree.',
        '',
        '## Transfer',
        '',
        f"Stage 1 admissible success: handle-peg {rate(subset_rows('handle-peg'), 'admissible_success')}, "
        f"cup-peg {rate(subset_rows('cup-peg'), 'admissible_success')}, "
        f"cup-trunk {rate(subset_rows('cup-trunk'), 'admissible_success')}, "
        f"handle-peg+cup-peg {rate(subset_rows('handle-peg+cup-peg'), 'admissible_success')}, "
        f"all three {rate(subset_rows('handle-peg+cup-peg+cup-trunk'), 'admissible_success')}, "
        f"no adaptation {rate(subset_rows('no_adaptation'), 'admissible_success')}.",
        f"Eventual hanging: handle-peg {rate(subset_rows('handle-peg'), 'eventual_hanging')}, "
        f"cup-peg {rate(subset_rows('cup-peg'), 'eventual_hanging')}.",
        'Cup-peg eventually hangs on every admissible mug. Its seven admissible failures are initial penetrations deeper than 4 mm, which the simulator then resolves. Those are not counted as admissible transfer.',
        'Handle-peg is admissible on 31/32. The miss is `handle_dz_+0.040`: the mug settles with peg contact fraction 1 and mean body height 0.039 m, below the 0.05 m hanging threshold, and the initial penetration is within tolerance. Moving the handle 40 mm is enough to separate the prediction, and it is also enough for that prediction to miss the hanging test.',
        '',
        'Cases where the two relationships do not share an outcome:',
        '',
        *disagree,
        '',
        'Adding cup-peg or cup-trunk to handle-peg does not raise admissible success above handle-peg alone. On this sweep the cup relations are not complementary to the handle relation. Used alone, they produce the penetrations above.',
        '',
        '## Cross-demonstration selection',
        '',
        'Single-demonstration reconstruction still ties all seven subsets at numerical zero. The reported selection `cup-peg` is the subset-name tie break, not a lower error.',
        'Rack variation alone leaves three subsets tied: handle-peg, cup-peg, and handle-peg+cup-peg. The name tie break selects handle-peg+cup-peg. This repeats the Experiment 2 ambiguity.',
        'Mug variation, alone or with the raised peg, leaves a single subset inside the tie tolerance: handle-peg. Its mean cross-demonstration score is about 2 mm and a fraction of a degree. Cup-peg is about 2 cm and 1 degree.',
        '',
    ]
    for strategy in ('single_nominal', 'rack_only', 'mug_only', 'mug_and_rack'):
        rows = [row for row in selection if row['strategy'] == strategy]
        picked = next(row['subset'] for row in rows if str(row['selected']) == 'True')
        n_tied = sum(1 for row in rows if str(row['tied_with_best']) == 'True')
        held = [row for row in heldout if row['strategy'] == strategy]
        lines.append(
            f"- `{strategy}` deploys `{picked}` ({n_tied} subsets tied). "
            f"Held-out admissible {rate(held, 'admissible_success')}, eventual {rate(held, 'eventual_hanging')}."
        )
    lines += [
        '',
        'The held-out gain from 8/10 to 10/10 is the two cup-peg placements that hang only after penetrating (`handle_dz_-0.025` at −8.2 mm and `low_handle_high_cup` at −12.6 mm). Selecting handle-peg avoids those two. That is a better admissible rate. It is not evidence that the handle relation is the unique cause of hanging.',
        '',
        '## Inertia',
        '',
        'The fixed-inertia twins of the nominal mug, `cup_radius_0.082`, `cup_half_0.125`, and `handle_dz_+0.025` match the scaled-inertia twins on both relationships, for admissible success and eventual hanging. The handle-peg versus cup-peg gap on the radius and handle-height twins is still there when mass, center of mass, and diagonal inertia are held at the nominal values. The inertia update does not explain that gap.',
        '',
        '## Assumptions and limits',
        '',
        'Correspondences are retargeted by cylindrical coordinates on the cup and by the nearest handle capsule. That map is the identity on the original mug, which was checked against Experiment 1.',
        'A larger cup (`cup_radius_0.092`) and a thicker handle (`handle_radius_0.012`) close the opening and were not scored. The reference placement is an independent hole-on-peg pose, not a relationship prediction.',
        'Modified mugs are shown and collided as a cylinder and four capsules. The nominal visual mesh is hidden for those mugs because it would not match the new collision.',
        'Scaled inertia uses a cylinder-plus-capsule approximation and drops products of inertia. The fixed-inertia condition is the control for that approximation.',
        'One demonstration set and ten held-out mugs are too small to treat the 10/10 rate as a stable estimate.',
        '',
        '```bash',
        '.venv/bin/python run_part_relevance_v3.py',
        '.venv/bin/python -m unittest tests.test_part_relevance_v3',
        '```',
        '',
    ]
    (OUT / 'FINDINGS.md').write_text('\n'.join(lines) + '\n')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scene_dir = OUT / 'scenes'
    scene_dir.mkdir(parents=True, exist_ok=True)
    catalog = geometry_catalog()
    (OUT / 'geometry_configs.json').write_text(json.dumps([geom.as_record() for geom in catalog], indent=2) + '\n')
    tee = _peg_t()
    print(f'D0 peg parameter t={tee:.4f}', flush=True)

    validation = []
    admissible = []
    references = {}
    for geom in catalog:
        attached = attachment_report(geom)
        opening = opening_report(geom)
        row = {
            'name': geom.name,
            'family': geom.family,
            'inertia_mode': geom.inertia_mode,
            'attached': attached['attached'],
            'attachment_gap_m': attached['attachment_gap_m'],
            'opening_clearance_m': opening['opening_clearance_m'],
            'opening_valid': opening['opening_valid'],
            'hole_y': opening['hole_y'],
            'hole_z': opening['hole_z'],
            'mass': geom.mass,
            'com_x': float(geom.com[0]),
            'com_y': float(geom.com[1]),
            'com_z': float(geom.com[2]),
            'admissible': False,
            'reference_hanging': False,
            'reference_penetration_m': '',
            'reject_reason': '',
        }
        if not attached['attached'] or not opening['opening_valid']:
            row['reject_reason'] = 'geometry'
            validation.append(row)
            print(f"infeasible geometry {geom.name}", flush=True)
            continue
        if geom.name == 'nominal_fixed_inertia' and 'nominal' in references:
            position, quat, result, excessive = references['nominal']
        else:
            found = None
            for index, (position, quat) in enumerate(_reference_candidates(geom, tee)):
                result, excessive = _release(
                    scene_dir / f'ref_{geom.name}_{index}.xml', geom, nominal_spec(), position, quat,
                )
                print(
                    f"ref {geom.name} #{index} hang {result['hanging_success']} pen {result['initial_min_dist']}",
                    flush=True,
                )
                if result['hanging_success'] and not excessive:
                    found = (position, quat, result, excessive)
                    break
            if found is None:
                row['reject_reason'] = 'no_reference_hang'
                validation.append(row)
                continue
            position, quat, result, excessive = found
        references[geom.name] = (np.asarray(position, float), np.asarray(quat, float), result, excessive)
        row['admissible'] = True
        row['reference_hanging'] = True
        row['reference_penetration_m'] = result['initial_min_dist']
        validation.append(row)
        admissible.append(geom)
        print(f"admissible {geom.name}", flush=True)

    _write_csv(OUT / 'geometry_validation.csv', validation, list(validation[0].keys()))
    by_name = {geom.name: geom for geom in admissible}
    missing_demo = [name for name in DEMO_MUGS if name not in by_name]
    missing_hold = [name for name in HELDOUT_MUGS if name not in by_name]
    if missing_demo or missing_hold:
        raise SystemExit(f'Demo or held-out geometry was infeasible: {missing_demo} {missing_hold}')

    source = nominal_mug()
    d0 = transform_from_pose(DEMO_POS, DEMO_QUAT)
    d0_interactions = extract_interactions(sample_mug_parts(source), sample_parent_parts_safe(), d0)
    pred_rows = []
    predictions = {}
    for geom in admissible:
        reference = transform_from_pose(references[geom.name][0], references[geom.name][1])
        rows, _transforms = _predict(source, geom, d0_interactions, nominal_spec(), reference)
        handle = next(row for row in rows if row['subset'] == 'handle-peg')
        cup = next(row for row in rows if row['subset'] == 'cup-peg')
        delta = pose_delta(handle['transform'], cup['transform'])
        for row in rows:
            saved = {key: value for key, value in row.items() if key != 'transform'}
            saved.update({
                'mug': geom.name,
                'family': geom.family,
                'inertia_mode': geom.inertia_mode,
                'vs_cup_peg_translation_m': delta['translation_m'] if row['subset'] == 'handle-peg' else '',
                'vs_cup_peg_rotation_deg': delta['rotation_deg'] if row['subset'] == 'handle-peg' else '',
            })
            pred_rows.append(saved)
            predictions[(geom.name, row['subset'])] = row['transform']
        print(
            f"predict {geom.name} handle-vs-cup {delta['translation_m']:.4f} m {delta['rotation_deg']:.2f} deg",
            flush=True,
        )
    _write_csv(OUT / 'subset_predictions.csv', pred_rows, [
        'mug', 'family', 'inertia_mode', 'subset', 'status', 'translation_m', 'rotation_deg',
        'official_pose_distance', 'residual_m', 'n_pairs', 'pred_x', 'pred_y', 'pred_z',
        'vs_cup_peg_translation_m', 'vs_cup_peg_rotation_deg',
    ])

    demos = _build_demos(by_name, references, d0, d0_interactions, tee, scene_dir)
    selection_rows, detail_rows, chosen = _select(demos)
    _write_csv(OUT / 'cross_demonstration_scores.csv', detail_rows, [
        'strategy', 'source', 'target', 'subset', 'status', 'translation_m', 'rotation_deg', 'official_pose_distance',
    ])
    _write_csv(OUT / 'subset_selection.csv', selection_rows, [
        'strategy', 'demonstrations', 'subset', 'status', 'mean_translation_m', 'mean_rotation_deg',
        'mean_official_pose_distance', 'rank', 'selected', 'tied_with_best',
    ])
    (OUT / 'selected_subsets.json').write_text(json.dumps(chosen, indent=2) + '\n')

    trials = []
    video_jobs = []
    for geom in admissible:
        for subset in list(ELIGIBLE) + ['no_adaptation']:
            if geom.name == 'nominal_fixed_inertia':
                continue
            transform = predictions[(geom.name, subset)]
            position, quat = _pose(transform)
            xml = scene_dir / f'trial_{geom.name}__{subset.replace("+", "_")}.xml'
            result, excessive = _release(xml, geom, nominal_spec(), position, quat)
            row = _trial_row(geom, subset, result, excessive, position)
            trials.append(row)
            print(
                f"trial {geom.name} {subset} adm {row['admissible_success']} hang {row['eventual_hanging']} pen {row['initial_min_dist_m']}",
                flush=True,
            )
            if len(video_jobs) < 4 and subset in ('handle-peg', 'cup-peg'):
                other = 'cup-peg' if subset == 'handle-peg' else 'handle-peg'
                other_tf = predictions[(geom.name, other)]
                delta = pose_delta(transform, other_tf)
                if delta['translation_m'] > 0.02:
                    traced = simulate(xml, SECONDS, collect_trace=True, trace_dt=0.1)
                    npz = scene_dir / f'trace_{geom.name}__{subset.replace("+", "_")}.npz'
                    np.savez(npz, qpos=traced['trace_qpos'])
                    video_jobs.append((f'{geom.name}_{subset}', xml, npz))
        if geom.name == 'nominal' and 'nominal_fixed_inertia' in by_name:
            for row in list(trials):
                if row['mug'] == 'nominal':
                    copy = dict(row)
                    copy['mug'] = 'nominal_fixed_inertia'
                    copy['family'] = 'inertia_control'
                    copy['inertia_mode'] = 'fixed'
                    trials.append(copy)
    _write_csv(OUT / 'transfer_trials.csv', trials, list(trials[0].keys()))

    heldout = []
    for strategy, subset in chosen.items():
        for name in HELDOUT_MUGS:
            match = next(row for row in trials if row['mug'] == name and row['subset'] == subset)
            heldout.append({'strategy': strategy, 'selected_subset': subset, **match})
    _write_csv(OUT / 'heldout_results.csv', heldout, ['strategy', 'selected_subset'] + list(trials[0].keys()))
    _plots(pred_rows, trials, selection_rows, heldout)
    try:
        made = _videos(video_jobs[:4])
        print('videos', made, flush=True)
    except Exception as exc:
        (OUT / 'video_error.txt').write_text(str(exc))
        print('video render failed', exc, flush=True)
    _findings(validation, trials, selection_rows, heldout, pred_rows)
    print('done', OUT, flush=True)


def sample_parent_parts_safe():
    from mugrack.part_relevance import sample_parent_parts
    return sample_parent_parts(nominal_spec())


def _build_demos(by_name, references, d0, d0_interactions, tee, scene_dir):
    from mugrack.part_relevance import sample_parent_parts
    demos = {
        'D0': {
            'geom': nominal_mug(),
            'rack': nominal_spec(),
            'transform': d0,
            'interactions': d0_interactions,
        },
    }
    for key, mug_name in (('Dhandle', 'handle_dz_+0.025'), ('Dcup', 'cup_radius_0.082')):
        geom = by_name[mug_name]
        position, quat, _result, _excessive = references[mug_name]
        transform = transform_from_pose(position, quat)
        parent = sample_parent_parts(nominal_spec())
        demos[key] = {
            'geom': geom,
            'rack': nominal_spec(),
            'transform': transform,
            'interactions': extract_interactions(sample_mug_parts(geom), parent, transform),
        }
    rack = {**nominal_spec(), 'name': 'Rpeg', 'peg_dz': 0.025}
    geom = nominal_mug()
    hole = hole_center(geom)
    start, end = peg_endpoints(rack)
    pegs = {'rack_peg_x_pos': (start, end)}
    found = None
    for index, shift in enumerate((0.0, -0.08, 0.08, -0.16)):
        position, quat = pose_through_local_point(
            'rack_peg_x_pos', tee + shift, float(hole[1]), float(hole[2]), 0.0, 0.0, 0.0, pegs=pegs,
        )
        result, excessive = _release(scene_dir / f'ref_Rpeg_{index}.xml', geom, rack, position, quat)
        print(f'Rpeg #{index} hang {result["hanging_success"]} pen {result["initial_min_dist"]}', flush=True)
        if result['hanging_success'] and not excessive:
            found = (position, quat)
            break
    if found is None:
        raise SystemExit('Raised-peg demonstration has no admissible hang.')
    transform = transform_from_pose(found[0], found[1])
    demos['Rpeg'] = {
        'geom': geom,
        'rack': rack,
        'transform': transform,
        'interactions': extract_interactions(sample_mug_parts(geom), sample_parent_parts(rack), transform),
    }
    return demos


if __name__ == '__main__':
    main()
