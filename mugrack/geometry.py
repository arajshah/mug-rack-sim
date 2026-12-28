"""Controlled geometry changes that keep convex, non-degenerate colliders.

The rack and mug OBJ files are not used as collision meshes. MuJoCo would
replace each mesh with its convex hull, which seals the handle hole and fuses
the pegs into the rack. Those variants are listed in NOT_IMPLEMENTED and are
not simulated.
Geometry variants compare hanging predictions against nominal trials.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mugrack.batch import RESULT_FIELDS, read_rows, write_rows
from mugrack.detector import simulate
from mugrack.labels import write_template
from mugrack.scene import ROOT, resolve_scene, write_scene
from mugrack.spatial import NOMINAL_PEGS, analyze_pose

NOT_IMPLEMENTED = [
    {
        'name': 'concave_obj_collision',
        'reason': (
            'MuJoCo collides a mesh geom as its convex hull. Using mug_upright.obj '
            'or rack_meters.obj as collision geometry would close the handle opening '
            'and merge separate pegs into one hull, so the hanging task would no longer '
            'be the one the capsule model tests.'
        ),
    },
    {
        'name': 'handle_only_scale',
        'reason': (
            'Scaling the handle capsules without the visual mesh would make a rendered '
            'label refer to different geometry than the contact model. That comparison '
            'was not run.'
        ),
    },
]

MAX_PENETRATION_M = -0.004
GEOMETRY_FIELDS = RESULT_FIELDS + [
    'variant', 'nominal_prediction', 'reliable_initial_condition', 'prediction_flip',
]


def _scale_tip(a, b, tip_x: float):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    span = b[0] - a[0]
    if abs(span) < 1e-9:
        raise ValueError('peg has no x-span to rescale')
    return a, a + (b - a) * ((tip_x - a[0]) / span)


def variant_specs() -> list[dict]:
    x_a, x_b = NOMINAL_PEGS['rack_peg_x_pos']
    long_a, long_b = _scale_tip(x_a, x_b, 0.19)
    short_a, short_b = _scale_tip(x_a, x_b, 0.10)
    raise_dz = np.array([0.0, 0.0, 0.015])
    return [
        {
            'name': 'longer_x_peg',
            'description': 'Extend the +X peg tip from x=0.15 m to x=0.19 m along the same slope. Radius unchanged.',
            'peg_endpoints': {'rack_peg_x_pos': (long_a, long_b)},
            'mug_scale': 1.0,
            'pole_radius': 0.0375,
            'show_collision': True,
        },
        {
            'name': 'shorter_x_peg',
            'description': 'Shorten the +X peg tip from x=0.15 m to x=0.10 m along the same slope. Radius unchanged.',
            'peg_endpoints': {'rack_peg_x_pos': (short_a, short_b)},
            'mug_scale': 1.0,
            'pole_radius': 0.0375,
            'show_collision': True,
        },
        {
            'name': 'raised_x_peg',
            'description': 'Translate the +X peg up by 1.5 cm. Length, slope, and radius unchanged. The root stays inside the pole.',
            'peg_endpoints': {'rack_peg_x_pos': (x_a + raise_dz, x_b + raise_dz)},
            'mug_scale': 1.0,
            'pole_radius': 0.0375,
            'show_collision': True,
        },
        {
            'name': 'mug_scale_105',
            'description': (
                'Uniform mug scale 1.05 on the visual mesh, collision primitives, and inertia '
                '(mass scales with volume, inertia with length^5). Rack geometry unchanged.'
            ),
            'peg_endpoints': None,
            'mug_scale': 1.05,
            'pole_radius': 0.0375,
            'show_collision': False,
        },
        {
            'name': 'thicker_pole',
            'description': 'Increase the rack pole radius from 3.75 cm to 5.0 cm. Pegs and the mug are unchanged.',
            'peg_endpoints': None,
            'mug_scale': 1.0,
            'pole_radius': 0.050,
            'show_collision': True,
        },
    ]


def pegs_of(spec: dict) -> dict:
    pegs = {name: (np.array(a, dtype=float), np.array(b, dtype=float)) for name, (a, b) in NOMINAL_PEGS.items()}
    if spec['peg_endpoints']:
        for name, (a, b) in spec['peg_endpoints'].items():
            pegs[name] = (np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return pegs


def _scene_kwargs(spec: dict) -> dict:
    return dict(
        peg_endpoints=spec['peg_endpoints'],
        mug_scale=spec['mug_scale'],
        pole_radius=spec['pole_radius'],
        show_collision=spec['show_collision'],
    )


def _rel(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _reliable(dist) -> bool:
    if dist is None or dist == '':
        return True
    try:
        value = float(dist)
    except ValueError:
        return False
    if not np.isfinite(value):
        return False
    return value >= MAX_PENETRATION_M


def run_variants(config_path: Path, nominal_csv: Path, out_dir: Path, seconds: float = 15.0) -> dict:
    bundle = json.loads(Path(config_path).read_text())
    nominal_rows = {row['trial_id']: row for row in read_rows(nominal_csv)}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'not_implemented.json').write_text(json.dumps(NOT_IMPLEMENTED, indent=2) + '\n')
    summaries = []
    combined = []
    for spec in variant_specs():
        print(f"variant {spec['name']}", flush=True)
        vdir = out_dir / spec['name']
        scene_dir = vdir / 'scenes'
        traj_dir = vdir / 'trajectories'
        scene_dir.mkdir(parents=True, exist_ok=True)
        traj_dir.mkdir(parents=True, exist_ok=True)
        pegs = pegs_of(spec)
        rows = []
        # One prototype scene is enough to render every trajectory for this variant.
        prototype = None
        for index, trial in enumerate(bundle['trials'], start=1):
            scene_path = scene_dir / f"{trial['trial_id']}.xml"
            write_scene(scene_path, trial['mug_pos'], trial['mug_quat'], **_scene_kwargs(spec))
            if prototype is None:
                prototype = scene_path
            analysis = analyze_pose(trial['mug_pos'], trial['mug_quat'], pegs=pegs)
            sim = simulate(scene_path, seconds, collect_trace=True, trace_dt=0.05)
            trajectory = traj_dir / f"{trial['trial_id']}.npz"
            np.savez_compressed(trajectory, time=sim['trace_time'], qpos=sim['trace_qpos'])
            nominal = nominal_rows[trial['trial_id']]
            prediction = 'PASS' if sim['likely_hanging'] else 'FAIL'
            reliable = _reliable(sim['initial_min_dist']) and np.all(np.isfinite(sim['final_pos']))
            row = {
                'trial_id': trial['trial_id'],
                'category': trial['category'],
                'family': trial['family'],
                'intended_peg': trial.get('intended_peg') or '',
                'mug_x': trial['mug_pos'][0],
                'mug_y': trial['mug_pos'][1],
                'mug_z': trial['mug_pos'][2],
                'quat_w': trial['mug_quat'][0],
                'quat_x': trial['mug_quat'][1],
                'quat_y': trial['mug_quat'][2],
                'quat_z': trial['mug_quat'][3],
                'yaw_deg': trial['yaw_deg'],
                'pitch_deg': trial['pitch_deg'],
                'roll_deg': trial['roll_deg'],
                'handle_hook_distance_m': analysis['handle_hook_distance_m'],
                'threaded': bool(analysis['threaded']),
                'clearance_m': analysis['clearance_m'],
                'peg_t': analysis['peg_t'],
                'closest_peg': analysis['closest_peg'] or '',
                'initial_min_dist_m': sim['initial_min_dist'],
                'final_x': sim['final_pos'][0],
                'final_y': sim['final_pos'][1],
                'final_z': sim['final_pos'][2],
                'final_qw': sim['final_quat'][0],
                'final_qx': sim['final_quat'][1],
                'final_qy': sim['final_quat'][2],
                'final_qz': sim['final_quat'][3],
                'mean_height_m': sim['mean_height'],
                'mean_linear_speed': sim['linear_speed'],
                'mean_angular_speed': sim['angular_speed'],
                'final_linear_speed': sim['final_linear_speed'],
                'final_angular_speed': sim['final_angular_speed'],
                'peg_contact_frac': sim['peg_frac'],
                'floor_contact_frac': sim['floor_frac'],
                'cup_peg_contact_frac': sim['cup_peg_frac'],
                'cup_pole_contact_frac': sim['cup_pole_frac'],
                'prediction': prediction,
                'failed_criteria': '|'.join(sim['failed_criteria']),
                'sim_seconds': sim['seconds'],
                'scene': _rel(scene_path),
                'trajectory': _rel(trajectory),
                'review_image': '',
                'video': '',
                'variant': spec['name'],
                'nominal_prediction': nominal['prediction'],
                'reliable_initial_condition': reliable,
                'prediction_flip': bool(reliable and prediction != nominal['prediction']),
            }
            rows.append(row)
            print(f"  {spec['name']} {trial['trial_id']} ({index}/{len(bundle['trials'])})", flush=True)
        _render_variant_reviews(spec, prototype, rows, vdir)
        write_rows(vdir / 'trials.csv', rows, fields=GEOMETRY_FIELDS)
        for row in rows:
            combined.append(dict(row, trial_id=f"{spec['name']}/{row['trial_id']}"))
        (vdir / 'description.txt').write_text(spec['description'] + '\n')
        reliable_rows = [row for row in rows if row['reliable_initial_condition']]
        flips = [row for row in reliable_rows if row['prediction_flip']]
        unreliable = [row for row in rows if not row['reliable_initial_condition']]
        summaries.append({
            'name': spec['name'],
            'description': spec['description'],
            'render_model': _rel(prototype),
            'n_trials': len(rows),
            'n_reliable': len(reliable_rows),
            'n_unreliable_initial_condition': len(unreliable),
            'n_prediction_pass': sum(row['prediction'] == 'PASS' for row in reliable_rows),
            'n_nominal_pass_on_same_trials': sum(row['nominal_prediction'] == 'PASS' for row in reliable_rows),
            'n_prediction_flips': len(flips),
            'flip_trial_ids': [row['trial_id'] for row in flips],
            'unreliable_trial_ids': [row['trial_id'] for row in unreliable],
        })
    (out_dir / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
    write_rows(out_dir / 'all_trials.csv', combined, fields=GEOMETRY_FIELDS)
    label_ids = [row['trial_id'] for row in combined if row.get('review_image')]
    write_template(out_dir / 'manual_labels.csv', label_ids)
    _write_summary_md(out_dir / 'summary.md', summaries)
    return {'summaries': summaries, 'combined': combined}


def _render_variant_reviews(spec, prototype, rows, vdir: Path) -> None:
    """Render flips and two controls. Unrendered trials are not labeled from pictures."""
    from mugrack.render import render_reviews

    reliable = [row for row in rows if row['reliable_initial_condition']]
    flips = [row for row in reliable if row['prediction_flip']]
    controls = []
    for want_nominal, want_variant in (('PASS', 'PASS'), ('FAIL', 'FAIL')):
        for row in reliable:
            if row['prediction_flip']:
                continue
            if row['nominal_prediction'] == want_nominal and row['prediction'] == want_variant:
                controls.append(row)
                break
    chosen = flips + controls
    if not chosen:
        return
    jobs = [{'trial_id': row['trial_id'], 'trajectory': resolve_scene(row['trajectory'])} for row in chosen]
    written = render_reviews(prototype, jobs, vdir / 'review')
    by_id = {path.stem: path for path in written}
    for row in rows:
        image = by_id.get(row['trial_id'])
        if image is not None:
            row['review_image'] = _rel(image)


def _write_summary_md(path: Path, summaries: list[dict]) -> None:
    lines = [
        '# Geometry robustness',
        '',
        'Predictions use the same frozen detector as the nominal scenes.',
        'A trial with initial penetration deeper than 4 mm, or a non-finite pose, is an unreliable initial condition and is excluded from the flip count.',
        'Prediction flips are not accuracy. Accuracy is computed only where an independent visual label exists.',
        '',
        'Not simulated:',
        '',
    ]
    for item in NOT_IMPLEMENTED:
        lines.append(f"- `{item['name']}`: {item['reason']}")
    lines.append('')
    for summary in summaries:
        lines.append(f"## {summary['name']}")
        lines.append('')
        lines.append(summary['description'])
        lines.append('')
        lines.append(f"- Reliable trials: {summary['n_reliable']} / {summary['n_trials']}")
        lines.append(f"- Unreliable initial conditions: {summary['n_unreliable_initial_condition']}")
        lines.append(
            f"- Detector PASS on reliable trials: {summary['n_prediction_pass']} "
            f"(nominal PASS on those same trials: {summary['n_nominal_pass_on_same_trials']})"
        )
        lines.append(f"- Prediction flips vs nominal: {summary['n_prediction_flips']}")
        if summary['flip_trial_ids']:
            lines.append(f"- Flip ids: {', '.join(summary['flip_trial_ids'])}")
        if summary['unreliable_trial_ids']:
            lines.append(f"- Unreliable ids: {', '.join(summary['unreliable_trial_ids'])}")
        lines.append('')
    path.write_text('\n'.join(lines))
