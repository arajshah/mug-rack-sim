#!/usr/bin/env python3
"""Inspect or set independent visual labels.

This command never copies detector predictions into the label column.
Labels are set by inspection, never copied from detector predictions.
The status command reports counts for each allowed label and for unlabeled trials.
The set command records a trial label with optional reviewer, notes, and evidence fields.
"""
import argparse
import sys
from pathlib import Path

from mugrack.labels import LABELS, read_labels, set_label


def _paths(results: Path, labels: Path | None):
    return labels or (results / 'manual_labels.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    status = sub.add_parser('status')
    status.add_argument('--results', type=Path, default=Path('results/nominal'))
    status.add_argument('--labels', type=Path, default=None)

    setter = sub.add_parser('set')
    setter.add_argument('trial_id')
    setter.add_argument('label', choices=LABELS)
    setter.add_argument('--notes', default='')
    setter.add_argument('--reviewer', default='')
    setter.add_argument('--evidence', default='')
    setter.add_argument('--results', type=Path, default=Path('results/nominal'))
    setter.add_argument('--labels', type=Path, default=None)

    args = parser.parse_args()
    path = _paths(args.results, args.labels)
    if not path.exists():
        print(f'missing label file: {path}', file=sys.stderr)
        return 2
    if args.cmd == 'status':
        rows = read_labels(path)
        counts = {name: 0 for name in ('',) + LABELS}
        # Count labels outside the allowed set as unlabeled.
        for row in rows.values():
            key = row['label'] if row['label'] in LABELS else ''
            counts[key] = counts.get(key, 0) + 1
        print(f'{path}: {len(rows)} rows')
        print(f"  unlabeled: {counts['']}")
        for name in LABELS:
            print(f'  {name}: {counts[name]}')
        return 0
    set_label(path, args.trial_id, args.label, args.reviewer, args.notes, args.evidence)
    print(f'{args.trial_id} -> {args.label.upper()}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
