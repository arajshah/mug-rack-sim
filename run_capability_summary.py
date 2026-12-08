#!/usr/bin/env python3
"""Join capability measurements with the earlier paired tables.
The script writes updated paired CSV tables and a JSON summary of outcome rates.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RE = ROOT / 'results' / 'capability_reassessment_v1'
OLD = ROOT / 'results' / 'support_reassessment_v1'


def load_measurements():
    found = {}
    for path in (RE / 'measurements').rglob('*.json'):
        row = json.loads(path.read_text())
        found[row['scene']] = row
    return found


def main():
    measured = load_measurements()
    print(f'{len(measured)} capability measurements')
    summary = {}
    for name in ('v2', 'exp1', 'exp2', 'exp3', 'density'):
        rows = list(csv.DictReader((OLD / f'paired_{name}.csv').open()))
        out = []
        missing = 0
        for row in rows:
            cap = measured.get(row['scene'])
            if cap is None:
                missing += 1
                continue
            out.append({
                'item': row['item'],
                'scene': row['scene'],
                'subset': row.get('subset', ''),
                'geometry': row.get('geometry', ''),
                'original_hanging': row['replay_original_hanging'],
                'load_based': cap.get('load_based'),
                'capability': cap.get('capability'),
                'flag': cap.get('flag', ''),
                'admissible_original': row['original_admissible'],
                'admissible_capability': str(cap.get('capability') is True and row['within_penetration_tolerance'] == 'True'),
                'settled': row['settled'],
                'share_handle_peg': cap.get('share_handle_peg'),
            })
        (RE / f'paired_{name}.csv').write_text('')
        if out:
            with (RE / f'paired_{name}.csv').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(out[0].keys()))
                writer.writeheader()
                writer.writerows(out)
        def rate(key, value='True'):
            return f"{sum(1 for r in out if str(r[key]) == value)}/{len(out)}"
        summary[name] = {
            'n': len(out), 'missing': missing,
            'original': rate('original_hanging'),
            'load_based': rate('load_based'),
            'capability': rate('capability'),
            'admissible_capability': rate('admissible_capability'),
        }
        print(name, summary[name])
    (RE / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')


if __name__ == '__main__':
    main()
