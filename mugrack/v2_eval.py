"""Rerun the saved trials with hanging and settling scored separately.

The original detector is still recorded. New files go under ``results/v2`` and
do not replace ``results/nominal`` or ``results/geometry``.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from mugrack.batch import result_row, write_rows
from mugrack.detector import OUTCOMES
from mugrack.detector import simulate
from mugrack.geometry import (
    MAX_PENETRATION_M,
    NOT_IMPLEMENTED,
    _reliable,
    _scene_kwargs,
    pegs_of,
    variant_specs,
)
from mugrack.labels import read_labels
from mugrack.metrics import format_report, score_predictions, write_report
from mugrack.scene import ROOT, resolve_scene, write_scene
from mugrack.spatial import NOMINAL_PEGS, analyze_pose
from mugrack.trials import SIM_SECONDS

V2_FIELDS = [
    'trial_id', 'variant', 'category', 'family', 'intended_peg',
    'mug_x', 'mug_y', 'mug_z',
    'quat_w', 'quat_x', 'quat_y', 'quat_z',
    'yaw_deg', 'pitch_deg', 'roll_deg',
    'handle_hook_distance_m', 'threaded', 'clearance_m', 'peg_t', 'closest_peg',
    'initial_min_dist_m', 'reliable_initial_condition',
    'final_x', 'final_y', 'final_z',
    'final_qw', 'final_qx', 'final_qy', 'final_qz',
    'final_threaded', 'final_clearance_m', 'final_handle_hook_distance_m', 'final_closest_peg',
    'mean_height_m', 'mean_linear_speed', 'mean_angular_speed',
    'final_linear_speed', 'final_angular_speed',
    'peg_contact_frac', 'floor_contact_frac',
    'cup_peg_contact_frac', 'cup_pole_contact_frac',
    'support_mode',
    'original_prediction', 'original_failed_criteria',
    'hanging_prediction', 'hanging_failed_criteria',
    'settled_prediction', 'settled_failed_criteria',
    'outcome',
    'sim_seconds', 'scene', 'trajectory',
]

# Clips for the report. Outcomes are filled from the rerun, not assumed.
REPRESENTATIVE = (
    ('nominal', 't000', '01_original_success'),
    ('nominal', 't001', '02_original_failure'),
    ('nominal', 't026', '03_borderline_success'),
    ('nominal', 't029', '04_borderline_failure'),
    ('longer_x_peg', 't029', '05_longer_peg_becomes_hang'),
    ('shorter_x_peg', 't000', '06_shorter_peg_becomes_failure'),
    ('mug_scale_105', 't008', '07_larger_mug_still_swinging'),
    ('mug_scale_105', 't033', '08_larger_mug_still_swinging'),
)


def _rel(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def support_mode(peg_frac, floor_frac, pole_frac, height) -> str:
    """Describe which body is holding the mug. Not a detector output.

    ``handle_peg`` is the hanging contact. ``pole_without_handle`` is a lean
    or brace that never puts the handle on a peg.
    """
    if peg_frac > 0.20 and floor_frac < 0.05 and height > 0.05:
        return 'handle_peg'
    if floor_frac >= 0.05:
        return 'floor'
    if pole_frac > 0.20 and peg_frac <= 0.20 and height > 0.05:
        return 'pole_without_handle'
    return 'other'


def split_fields(sim: dict) -> dict:
    reliable = _reliable(sim['initial_min_dist']) and bool(np.all(np.isfinite(sim['final_pos'])))
    return {
        'original_prediction': 'PASS' if sim['likely_hanging'] else 'FAIL',
        'original_failed_criteria': '|'.join(sim['failed_criteria']),
        'hanging_prediction': 'PASS' if sim['hanging_success'] else 'FAIL',
        'hanging_failed_criteria': '|'.join(sim['hanging_failed_criteria']),
        'settled_prediction': 'SETTLED' if sim['settled'] else 'NOT_SETTLED',
        'settled_failed_criteria': '|'.join(sim['settled_failed_criteria']),
        'outcome': sim['outcome'],
        'reliable_initial_condition': reliable,
    }


def _final_geometry(sim: dict, pegs) -> dict:
    info = analyze_pose(sim['final_pos'], sim['final_quat'], pegs=pegs)
    return {
        'final_threaded': bool(info['threaded']),
        'final_clearance_m': info['clearance_m'],
        'final_handle_hook_distance_m': info['handle_hook_distance_m'],
        'final_closest_peg': info['closest_peg'] or '',
    }


def _row_from_sim(trial: dict, sim: dict, trajectory: Path, variant: str, pegs, scene: str) -> dict:
    base = result_row(trial, sim, trajectory)
    base['scene'] = scene
    base.update(split_fields(sim))
    base.update(_final_geometry(sim, pegs))
    base['variant'] = variant
    base['support_mode'] = support_mode(
        sim['peg_frac'], sim['floor_frac'], sim['cup_pole_frac'], sim['mean_height'],
    )
    base['trial_id'] = trial['trial_id'] if variant == 'nominal' else f"{variant}/{trial['trial_id']}"
    return base


def _simulate_saved(bundle: dict, out_dir: Path, seconds: float) -> list[dict]:
    nominal_dir = out_dir / 'nominal'
    traj_dir = nominal_dir / 'trajectories'
    traj_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    trials = bundle['trials']
    for index, trial in enumerate(trials, start=1):
        scene = resolve_scene(trial['scene'])
        sim = simulate(scene, seconds, collect_trace=True, trace_dt=0.05)
        trajectory = traj_dir / f"{trial['trial_id']}.npz"
        np.savez_compressed(trajectory, time=sim['trace_time'], qpos=sim['trace_qpos'])
        rows.append(_row_from_sim(trial, sim, trajectory, 'nominal', NOMINAL_PEGS, trial['scene']))
        print(f"nominal {trial['trial_id']} ({index}/{len(trials)}) {rows[-1]['outcome']}", flush=True)
    write_rows(nominal_dir / 'trials.csv', rows, fields=V2_FIELDS)
    return rows


def _simulate_variants(bundle: dict, out_dir: Path, seconds: float) -> list[dict]:
    geo = out_dir / 'geometry'
    geo.mkdir(parents=True, exist_ok=True)
    (geo / 'not_implemented.json').write_text(json.dumps(NOT_IMPLEMENTED, indent=2) + '\n')
    combined = []
    for spec in variant_specs():
        print(f"variant {spec['name']}", flush=True)
        vdir = geo / spec['name']
        scene_dir = vdir / 'scenes'
        traj_dir = vdir / 'trajectories'
        scene_dir.mkdir(parents=True, exist_ok=True)
        traj_dir.mkdir(parents=True, exist_ok=True)
        pegs = pegs_of(spec)
        rows = []
        (vdir / 'description.txt').write_text(spec['description'] + '\n')
        for index, trial in enumerate(bundle['trials'], start=1):
            scene_path = scene_dir / f"{trial['trial_id']}.xml"
            write_scene(scene_path, trial['mug_pos'], trial['mug_quat'], **_scene_kwargs(spec))
            posed = dict(trial)
            posed['analysis'] = analyze_pose(trial['mug_pos'], trial['mug_quat'], pegs=pegs)
            sim = simulate(scene_path, seconds, collect_trace=True, trace_dt=0.05)
            trajectory = traj_dir / f"{trial['trial_id']}.npz"
            np.savez_compressed(trajectory, time=sim['trace_time'], qpos=sim['trace_qpos'])
            row = _row_from_sim(posed, sim, trajectory, spec['name'], pegs, _rel(scene_path))
            rows.append(row)
            print(f"  {spec['name']} {trial['trial_id']} ({index}/{len(bundle['trials'])}) {row['outcome']}", flush=True)
        write_rows(vdir / 'trials.csv', rows, fields=V2_FIELDS)
        combined.extend(rows)
    write_rows(geo / 'all_trials.csv', combined, fields=V2_FIELDS)
    return combined


def _counts(rows: list[dict]) -> dict:
    reliable = [row for row in rows if str(row['reliable_initial_condition']) in ('True', 'true', '1')]
    unreliable = [row for row in rows if row not in reliable]
    return {
        'n': len(rows),
        'n_reliable': len(reliable),
        'n_unreliable': len(unreliable),
        'unreliable_ids': [row['trial_id'] for row in unreliable],
        'outcomes': dict(Counter(row['outcome'] for row in reliable)),
        'original_pass': sum(row['original_prediction'] == 'PASS' for row in reliable),
        'hanging_pass': sum(row['hanging_prediction'] == 'PASS' for row in reliable),
        'changed_from_original': [
            row['trial_id'] for row in reliable
            if (row['original_prediction'] == 'PASS') != (row['hanging_prediction'] == 'PASS')
        ],
    }


def _score_block(rows, labels, key: str) -> dict:
    report = score_predictions(rows, labels, prediction_key=key)
    return report


def write_comparison(out_dir: Path, nominal_rows: list[dict], geometry_rows: list[dict]) -> dict:
    nominal_labels = read_labels(ROOT / 'results/nominal/manual_labels.csv')
    geometry_labels = read_labels(ROOT / 'results/geometry/manual_labels.csv')
    # Score only rows that have labels. Unreliable labeled rows, if any, stay in
    # the score because the label file is the review set; they are also listed.
    nominal_original = _score_block(nominal_rows, nominal_labels, 'original_prediction')
    nominal_hanging = _score_block(nominal_rows, nominal_labels, 'hanging_prediction')
    geometry_original = _score_block(geometry_rows, geometry_labels, 'original_prediction')
    geometry_hanging = _score_block(geometry_rows, geometry_labels, 'hanging_prediction')
    write_report(out_dir / 'nominal' / 'original_accuracy.md', nominal_original)
    write_report(out_dir / 'nominal' / 'hanging_accuracy.md', nominal_hanging)
    write_report(out_dir / 'geometry' / 'original_accuracy.md', geometry_original)
    write_report(out_dir / 'geometry' / 'hanging_accuracy.md', geometry_hanging)

    by_variant = {'nominal': _counts(nominal_rows)}
    grouped: dict[str, list] = {}
    for row in geometry_rows:
        grouped.setdefault(row['variant'], []).append(row)
    for name, rows in grouped.items():
        by_variant[name] = _counts(rows)

    labeled_geom = [row for row in geometry_rows if row['trial_id'] in geometry_labels and geometry_labels[row['trial_id']]['label']]
    focus = []
    for row in nominal_rows + geometry_rows:
        if row['trial_id'] in ('t008', 't033', 'mug_scale_105/t008', 'mug_scale_105/t033', 'shorter_x_peg/t005'):
            focus.append({key: row.get(key) for key in (
                'trial_id', 'outcome', 'original_prediction', 'hanging_prediction', 'settled_prediction',
                'mean_height_m', 'mean_linear_speed', 'mean_angular_speed',
                'peg_contact_frac', 'floor_contact_frac', 'cup_pole_contact_frac',
                'support_mode', 'final_threaded', 'reliable_initial_condition',
                'hanging_failed_criteria', 'settled_failed_criteria',
            )})

    leans = [
        row['trial_id'] for row in nominal_rows + geometry_rows
        if row['support_mode'] == 'pole_without_handle' and str(row['reliable_initial_condition']) in ('True', 'true', '1')
    ]
    contact_without_final_thread = []
    for row in nominal_rows + geometry_rows:
        threaded = str(row['final_threaded']) in ('True', 'true', '1')
        if row['hanging_prediction'] == 'PASS' and not threaded:
            contact_without_final_thread.append(row['trial_id'])

    summary = {
        'note': (
            'Hanging and settling were separated because two labeled hangs on the '
            'scaled mug were still swinging at 15 s. Scores on these same labels are '
            'retrospective. They are not an unbiased test of the revised rule.'
        ),
        'thresholds': {
            'min_height_m': 0.05,
            'min_peg_contact_fraction': 0.20,
            'max_floor_contact_fraction': 0.05,
            'max_linear_speed': 0.05,
            'max_angular_speed': 0.10,
            'window_s': 0.6,
            'max_initial_penetration_m': MAX_PENETRATION_M,
        },
        'outcomes': list(OUTCOMES),
        'by_variant': by_variant,
        'nominal_original': {k: nominal_original[k] for k in ('n_scored', 'n_unlabeled', 'n_ambiguous', 'counts', 'accuracy', 'precision_success', 'recall_success', 'false_positives', 'false_negatives', 'confusion_matrix')},
        'nominal_hanging': {k: nominal_hanging[k] for k in ('n_scored', 'n_unlabeled', 'n_ambiguous', 'counts', 'accuracy', 'precision_success', 'recall_success', 'false_positives', 'false_negatives', 'confusion_matrix')},
        'geometry_original': {k: geometry_original[k] for k in ('n_scored', 'n_unlabeled', 'n_ambiguous', 'counts', 'accuracy', 'precision_success', 'recall_success', 'false_positives', 'false_negatives', 'confusion_matrix')},
        'geometry_hanging': {k: geometry_hanging[k] for k in ('n_scored', 'n_unlabeled', 'n_ambiguous', 'counts', 'accuracy', 'precision_success', 'recall_success', 'false_positives', 'false_negatives', 'confusion_matrix')},
        'geometry_labeled_n': len(labeled_geom),
        'focus_trials': focus,
        'pole_without_handle': leans,
        'hanging_pass_but_final_centerline_not_in_opening': contact_without_final_thread,
        'nominal_disagreements': nominal_hanging['paired'] and [item for item in nominal_hanging['paired'] if item['kind'] in ('FP', 'FN')],
        'geometry_disagreements': [item for item in geometry_hanging['paired'] if item['kind'] in ('FP', 'FN')],
        'original_geometry_disagreements': [item for item in geometry_original['paired'] if item['kind'] in ('FP', 'FN')],
    }
    # paired lists are large; disagreements already extracted. Drop them from the json via the copies above.
    (out_dir / 'comparison.json').write_text(json.dumps(summary, indent=2) + '\n')
    lines = [
        '# Detector comparison',
        '',
        summary['note'],
        '',
        'Scores use the existing visual labels only. Unlabeled trials are excluded.',
        '',
        '## Nominal labels',
        '',
        'Original detector (hanging and settled):',
        '',
        format_report(nominal_original),
        '',
        'Hanging check only:',
        '',
        format_report(nominal_hanging),
        '',
        '## Reviewed geometry labels',
        '',
        'Original detector:',
        '',
        format_report(geometry_original),
        '',
        'Hanging check only:',
        '',
        format_report(geometry_hanging),
        '',
    ]
    (out_dir / 'comparison.md').write_text('\n'.join(lines))
    return summary


def render_representative(out_dir: Path, nominal_rows: list[dict], geometry_rows: list[dict]) -> list[dict]:
    from mugrack.render import fixed_rack_camera, render_video

    by_id = {row['trial_id']: row for row in nominal_rows}
    by_id.update({row['trial_id']: row for row in geometry_rows})
    camera = fixed_rack_camera()
    video_dir = out_dir / 'videos'
    manifest = []
    for variant, trial_id, stem in REPRESENTATIVE:
        key = trial_id if variant == 'nominal' else f'{variant}/{trial_id}'
        row = by_id[key]
        label = f"{key}  {row['outcome']}"
        out = video_dir / f"{stem}.mp4"
        render_video(
            resolve_scene(row['scene']),
            resolve_scene(row['trajectory']),
            out,
            fps=15,
            width=640,
            height=480,
            stride=2,
            camera=camera,
            label=label,
        )
        manifest.append({
            'file': _rel(out),
            'trial_id': key,
            'outcome': row['outcome'],
            'original_prediction': row['original_prediction'],
            'hanging_prediction': row['hanging_prediction'],
            'settled_prediction': row['settled_prediction'],
            'role': stem,
        })
        print(f'video {out.name}', flush=True)
    (video_dir / 'index.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def run_v2(config_path: Path, out_dir: Path, seconds: float = SIM_SECONDS, render: bool = True) -> dict:
    bundle = json.loads(Path(config_path).read_text())
    out_dir = Path(out_dir)
    nominal_rows = _simulate_saved(bundle, out_dir, seconds)
    geometry_rows = _simulate_variants(bundle, out_dir, seconds)
    write_rows(out_dir / 'all_trials.csv', nominal_rows + geometry_rows, fields=V2_FIELDS)
    summary = write_comparison(out_dir, nominal_rows, geometry_rows)
    if render:
        summary['videos'] = render_representative(out_dir, nominal_rows, geometry_rows)
        (out_dir / 'comparison.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary
