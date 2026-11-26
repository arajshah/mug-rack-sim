"""Run seeded trials and write predictions. Does not write ground-truth labels."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from mugrack.detector import simulate
from mugrack.labels import write_template
from mugrack.scene import ROOT, resolve_scene
from mugrack.trials import SEED, SIM_SECONDS, generate_trials

RESULT_FIELDS = [
    'trial_id', 'category', 'family', 'intended_peg',
    'mug_x', 'mug_y', 'mug_z',
    'quat_w', 'quat_x', 'quat_y', 'quat_z',
    'yaw_deg', 'pitch_deg', 'roll_deg',
    'handle_hook_distance_m', 'threaded', 'clearance_m', 'peg_t', 'closest_peg',
    'initial_min_dist_m',
    'final_x', 'final_y', 'final_z',
    'final_qw', 'final_qx', 'final_qy', 'final_qz',
    'mean_height_m', 'mean_linear_speed', 'mean_angular_speed',
    'final_linear_speed', 'final_angular_speed',
    'peg_contact_frac', 'floor_contact_frac',
    'cup_peg_contact_frac', 'cup_pole_contact_frac',
    'prediction', 'failed_criteria',
    'sim_seconds', 'scene', 'trajectory', 'review_image', 'video',
]


def _cell(value) -> str:
    if value is None:
        return ''
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return 'nan'
        return f'{float(value):.8g}'
    if isinstance(value, (list, tuple)):
        return '|'.join(str(part) for part in value)
    return str(value)


def write_rows(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    fields = list(fields or RESULT_FIELDS)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _cell(row.get(field, '')) for field in fields})


def read_rows(path: Path) -> list[dict]:
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def _rel(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_bundle(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def result_row(trial: dict, sim: dict, trajectory: Path) -> dict:
    pos = trial['mug_pos']
    quat = trial['mug_quat']
    analysis = trial['analysis']
    final = sim['final_pos']
    final_quat = sim['final_quat']
    prediction = 'PASS' if sim['likely_hanging'] else 'FAIL'
    return {
        'trial_id': trial['trial_id'],
        'category': trial['category'],
        'family': trial['family'],
        'intended_peg': trial.get('intended_peg') or '',
        'mug_x': pos[0], 'mug_y': pos[1], 'mug_z': pos[2],
        'quat_w': quat[0], 'quat_x': quat[1], 'quat_y': quat[2], 'quat_z': quat[3],
        'yaw_deg': trial['yaw_deg'], 'pitch_deg': trial['pitch_deg'], 'roll_deg': trial['roll_deg'],
        'handle_hook_distance_m': analysis.get('handle_hook_distance_m'),
        'threaded': bool(analysis.get('threaded')),
        'clearance_m': analysis.get('clearance_m'),
        'peg_t': analysis.get('peg_t'),
        'closest_peg': analysis.get('closest_peg') or '',
        'initial_min_dist_m': sim['initial_min_dist'],
        'final_x': final[0], 'final_y': final[1], 'final_z': final[2],
        'final_qw': final_quat[0], 'final_qx': final_quat[1], 'final_qy': final_quat[2], 'final_qz': final_quat[3],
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
        'scene': trial['scene'],
        'trajectory': _rel(trajectory),
        'review_image': '',
        'video': '',
    }


def simulate_bundle(bundle: dict, out_dir: Path, seconds: float) -> list[dict]:
    out_dir = Path(out_dir)
    traj_dir = out_dir / 'trajectories'
    traj_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    trials = bundle['trials']
    for index, trial in enumerate(trials, start=1):
        scene = resolve_scene(trial['scene'])
        sim = simulate(scene, seconds, collect_trace=True, trace_dt=0.05)
        trajectory = traj_dir / f"{trial['trial_id']}.npz"
        np.savez_compressed(trajectory, time=sim['trace_time'], qpos=sim['trace_qpos'])
        rows.append(result_row(trial, sim, trajectory))
        print(f"simulated {trial['trial_id']} ({index}/{len(trials)})", flush=True)
    return rows


def load_or_generate(out_dir: Path, seed: int, regenerate: bool) -> dict:
    out_dir = Path(out_dir)
    config_path = out_dir / 'configs.json'
    if config_path.exists() and not regenerate:
        return load_bundle(config_path)
    return generate_trials(out_dir, seed)


def render_nominal_media(rows: list[dict], out_dir: Path, trials: list[dict], with_video: bool) -> None:
    from mugrack.render import render_reviews, render_video, representative_video_ids

    review_dir = out_dir / 'review'
    jobs = []
    for row in rows:
        jobs.append({'trial_id': row['trial_id'], 'trajectory': resolve_scene(row['trajectory'])})
    # Nominal geometry is the baseline scene. Trajectories overwrite qpos.
    written = render_reviews('mug_on_rack.xml', jobs, review_dir)
    by_id = {path.stem: path for path in written}
    video_ids = set(representative_video_ids(trials)) if with_video else set()
    video_dir = out_dir / 'videos'
    for row in rows:
        image = by_id.get(row['trial_id'])
        if image is not None:
            row['review_image'] = _rel(image)
        if row['trial_id'] in video_ids:
            video_path = render_video(
                'mug_on_rack.xml',
                resolve_scene(row['trajectory']),
                video_dir / f"{row['trial_id']}.mp4",
            )
            row['video'] = _rel(video_path)


def run_nominal(out_dir: Path, *, seed: int = SEED, seconds: float = SIM_SECONDS, regenerate: bool = False, render: bool = True, with_video: bool = True) -> list[dict]:
    out_dir = Path(out_dir)
    bundle = load_or_generate(out_dir, seed, regenerate)
    rows = simulate_bundle(bundle, out_dir, seconds)
    write_rows(out_dir / 'trials.csv', rows)
    write_template(out_dir / 'manual_labels.csv', [row['trial_id'] for row in rows])
    if render:
        print('rendering review frames', flush=True)
        render_nominal_media(rows, out_dir, bundle['trials'], with_video=with_video)
        write_rows(out_dir / 'trials.csv', rows)
    return rows
