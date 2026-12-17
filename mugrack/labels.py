"""Independent outcome labels. Empty labels are never filled from predictions."""
from __future__ import annotations

import csv
from pathlib import Path

LABELS = ('SUCCESS', 'FAILURE', 'AMBIGUOUS')
FIELDS = ['trial_id', 'label', 'reviewer', 'notes', 'evidence']


def template_rows(trial_ids) -> list[dict]:
    return [
        {'trial_id': trial_id, 'label': '', 'reviewer': '', 'notes': '', 'evidence': ''}
        for trial_id in trial_ids
    ]


def write_template(path: Path, trial_ids) -> Path:
    """Create a blank label file. Existing files are left untouched."""
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    _write(path, template_rows(trial_ids))
    return path


def read_labels(path: Path) -> dict[str, dict]:
    path = Path(path)
    if not path.exists():
        return {}
    with path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    labels = {}
    for row in rows:
        trial_id = (row.get('trial_id') or '').strip()
        if not trial_id:
            continue
        # Strip surrounding whitespace and convert labels to uppercase.
        label = (row.get('label') or '').strip().upper()
        labels[trial_id] = {
            'trial_id': trial_id,
            'label': label,
            'reviewer': (row.get('reviewer') or '').strip(),
            'notes': (row.get('notes') or '').strip(),
            'evidence': (row.get('evidence') or '').strip(),
        }
    return labels


def set_label(path: Path, trial_id: str, label: str, reviewer: str, notes: str, evidence: str) -> None:
    label = label.strip().upper()
    if label not in LABELS:
        raise ValueError(f'label must be one of {LABELS}, got {label!r}')
    path = Path(path)
    current = read_labels(path)
    if trial_id not in current:
        raise KeyError(f'{trial_id} is not in {path}')
    current[trial_id].update({
        'label': label,
        'reviewer': reviewer,
        'notes': notes,
        'evidence': evidence,
    })
    ordered = [current[key] for key in current]
    _write(path, ordered)


def _write(path: Path, rows: list[dict]) -> None:
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, '') for field in FIELDS})
