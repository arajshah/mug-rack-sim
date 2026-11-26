#!/usr/bin/env python3
"""Capability-based detector: validate, then reassess every saved scene.

    .venv/bin/python run_capability_detector.py validate
    .venv/bin/python run_capability_detector.py reassess
"""
from __future__ import annotations

import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / 'results'
VAL = RES / 'capability_detector_v1'
RE = RES / 'capability_reassessment_v1'


def _confusion(rows):
    def pos(r):
        return r['reference'] == 'hang'
    def pred(r):
        return r['capability'] is True or r['capability'] == 'True'
    scored = [r for r in rows if r['reference'] in ('hang', 'not_hang')]
    tp = sum(1 for r in scored if pos(r) and pred(r))
    fn = sum(1 for r in scored if pos(r) and not pred(r))
    fp = sum(1 for r in scored if not pos(r) and pred(r))
    tn = sum(1 for r in scored if not pos(r) and not pred(r))
    n = tp + fn + fp + tn
    return {'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn, 'n': n,
            'accuracy': (tp + tn) / n if n else None}


def _one(case):
    from mugrack.capability import evaluate
    path = RES / 'support_detector_v1' / 'scenes' / f"{case['case_id']}.xml"
    if not path.exists():
        path = RES / 'support_detector_v1' / 'scenes' / f"{case['case_id']}.xml"
    out = VAL / 'measurements' / f"{case['case_id']}.json"
    if out.exists():
        return case['case_id']
    result = evaluate(path)
    result['case_id'] = case['case_id']
    for key, value in result.items():
        if hasattr(value, 'tolist'):
            result[key] = value.tolist()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result))
    return case['case_id']


def validate():
    cases = json.loads((RES / 'support_detector_v1' / 'cases.json').read_text())
    extra = RES / 'support_detector_v1' / 'supplementary_cases.json'
    if extra.exists():
        cases += json.loads(extra.read_text())
    visual = {r['case_id']: r['visual_label'] for r in csv.DictReader((RES / 'support_detector_v1' / 'review_labels.csv').open())}
    if (RES / 'support_detector_v1' / 'review_labels_supplement.csv').exists():
        for r in csv.DictReader((RES / 'support_detector_v1' / 'review_labels_supplement.csv').open()):
            visual[r['case_id']] = r['visual_label']
    todo = [c for c in cases if not (VAL / 'measurements' / f"{c['case_id']}.json").exists()]
    with Pool(4) as pool:
        for i, _ in enumerate(pool.imap_unordered(_one, todo), 1):
            if i % 10 == 0 or i == len(todo):
                print(f'validated {i}/{len(todo)}', flush=True)
    rows = []
    for case in cases:
        measured = json.loads((VAL / 'measurements' / f"{case['case_id']}.json").read_text())
        label = visual.get(case['case_id'], 'unclear')
        # Agreed definition: a visually peg-engaged pose counts, including base support.
        # Resting poses do not. Unclear frames stay out of the score.
        if label in ('hang', 'mixed'):
            reference = 'hang'
        elif label == 'rest':
            reference = 'not_hang'
        else:
            reference = 'ambiguous'
        rows.append({**case, **measured, 'visual_label': label, 'reference': reference})
    summary = {
        'dev': _confusion([r for r in rows if r.get('split') == 'dev']),
        'heldout': _confusion([r for r in rows if r.get('split') == 'heldout']),
        'supplement': _confusion([r for r in rows if r.get('split') == 'heldout_supplement']),
    }
    (VAL / 'validation_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    fields = ['case_id', 'split', 'intent', 'visual_label', 'reference', 'capability', 'flag',
              'original_hanging', 'load_based', 'share_handle_peg', 'a_drop_m', 'b_drop_m', 'intended_peg']
    with (VAL / 'validation_cases.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=1))


def _reassess(job):
    from mugrack.capability import evaluate
    exp, path = job
    target = RE / 'measurements' / exp / (path.replace('/', '__') + '.json')
    if target.exists():
        return 0
    result = evaluate(ROOT / path)
    for key, value in list(result.items()):
        if hasattr(value, 'tolist'):
            result[key] = value.tolist()
    result['scene'] = path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result))
    return 1


def reassess():
    from run_support_reassessment import scene_jobs
    jobs = []
    for exp, path in scene_jobs():
        rel = str(Path(path).resolve().relative_to(ROOT))
        jobs.append((exp, rel))
    todo = [job for job in jobs if not (RE / 'measurements' / job[0] / (job[1].replace('/', '__') + '.json')).exists()]
    print(f'{len(todo)} scenes', flush=True)
    with Pool(4) as pool:
        done = 0
        for n in pool.imap_unordered(_reassess, todo, chunksize=2):
            done += 1
            if done % 50 == 0 or done == len(todo):
                print(f'reassessed {done}/{len(todo)}', flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'validate':
        validate()
    elif cmd == 'reassess':
        reassess()
    else:
        raise SystemExit('usage: run_capability_detector.py validate|reassess')
