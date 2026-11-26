"""Accuracy from independent labels only.

Unlabeled trials and AMBIGUOUS labels are excluded from accuracy, precision,
recall, and the confusion matrix. They are counted in the report instead.
Predictions are never used as a substitute label.
"""
from __future__ import annotations

import json
from pathlib import Path


def _rate(numerator, denominator):
    if denominator == 0:
        return None
    return numerator / denominator


def score_predictions(rows: list[dict], labels: dict[str, dict], prediction_key: str = 'prediction') -> dict:
    """Score detector PASS/FAIL against SUCCESS/FAILURE labels.

    ``rows`` are trial-result dicts. ``prediction_key`` selects which column is
    the prediction. Unlabeled and AMBIGUOUS rows are excluded.
    """
    unlabeled = []
    ambiguous = []
    invalid = []
    paired = []
    for row in rows:
        trial_id = row['trial_id']
        entry = labels.get(trial_id)
        if entry is None or entry.get('label', '') == '':
            unlabeled.append(trial_id)
            continue
        label = entry['label']
        if label == 'AMBIGUOUS':
            ambiguous.append({
                'trial_id': trial_id,
                'prediction': row.get(prediction_key, ''),
                'notes': entry.get('notes', ''),
                'evidence': entry.get('evidence', ''),
            })
            continue
        if label not in ('SUCCESS', 'FAILURE'):
            invalid.append({'trial_id': trial_id, 'label': label})
            continue
        if row.get(prediction_key) not in ('PASS', 'FAIL'):
            invalid.append({'trial_id': trial_id, 'label': label, 'prediction': row.get(prediction_key)})
            continue
        pred_success = row[prediction_key] == 'PASS'
        true_success = label == 'SUCCESS'
        kind = {
            (True, True): 'TP',
            (True, False): 'FP',
            (False, True): 'FN',
            (False, False): 'TN',
        }[(pred_success, true_success)]
        paired.append({
            'trial_id': trial_id,
            'label': label,
            'prediction': row[prediction_key],
            'kind': kind,
            'failed_criteria': row.get('failed_criteria', ''),
            'notes': entry.get('notes', ''),
            'category': row.get('category', ''),
            'mean_height_m': row.get('mean_height_m', ''),
            'mean_linear_speed': row.get('mean_linear_speed', ''),
            'mean_angular_speed': row.get('mean_angular_speed', ''),
            'peg_contact_frac': row.get('peg_contact_frac', ''),
            'floor_contact_frac': row.get('floor_contact_frac', ''),
        })

    counts = {name: sum(item['kind'] == name for item in paired) for name in ('TP', 'FP', 'FN', 'TN')}
    n = len(paired)
    report = {
        'n_predictions': len(rows),
        'n_scored': n,
        'n_unlabeled': len(unlabeled),
        'n_ambiguous': len(ambiguous),
        'n_invalid': len(invalid),
        'unlabeled_trial_ids': unlabeled,
        'ambiguous': ambiguous,
        'invalid': invalid,
        'counts': counts,
        'accuracy': _rate(counts['TP'] + counts['TN'], n),
        'precision_success': _rate(counts['TP'], counts['TP'] + counts['FP']),
        'recall_success': _rate(counts['TP'], counts['TP'] + counts['FN']),
        'false_positives': counts['FP'],
        'false_negatives': counts['FN'],
        'confusion_matrix': {
            'rows': ['SUCCESS', 'FAILURE'],
            'columns': ['PASS', 'FAIL'],
            'values': [
                [counts['TP'], counts['FN']],
                [counts['FP'], counts['TN']],
            ],
        },
        'paired': paired,
        'accuracy_reported': n > 0 and not invalid,
    }
    return report


def format_report(report: dict) -> str:
    if report['n_scored'] == 0:
        lines = [
            '# Detector accuracy',
            '',
            'Accuracy is not reported. No trial has an independent SUCCESS or FAILURE label.',
            f"Unlabeled: {report['n_unlabeled']}. Ambiguous: {report['n_ambiguous']}.",
            'Predictions were not used as ground truth.',
            '',
        ]
        return '\n'.join(lines)
    acc = report['accuracy']
    prec = report['precision_success']
    rec = report['recall_success']
    matrix = report['confusion_matrix']['values']
    lines = [
        '# Detector accuracy',
        '',
        'Scored only on trials with an independent SUCCESS or FAILURE label.',
        'AMBIGUOUS and unlabeled trials are excluded from the rates below.',
        '',
        f"Scored trials: {report['n_scored']}",
        f"Unlabeled (excluded): {report['n_unlabeled']}",
        f"Ambiguous (excluded): {report['n_ambiguous']}",
        f"Accuracy: {acc:.3f}",
        f"Precision (SUCCESS): {('undefined' if prec is None else f'{prec:.3f}')}",
        f"Recall (SUCCESS): {('undefined' if rec is None else f'{rec:.3f}')}",
        f"False positives (predicted PASS, labeled FAILURE): {report['false_positives']}",
        f"False negatives (predicted FAIL, labeled SUCCESS): {report['false_negatives']}",
        '',
        'Confusion matrix (rows are labels, columns are detector PASS / FAIL):',
        '',
        '| label \\ detector | PASS | FAIL |',
        '| --- | --- | --- |',
        f"| SUCCESS | {matrix[0][0]} | {matrix[0][1]} |",
        f"| FAILURE | {matrix[1][0]} | {matrix[1][1]} |",
        '',
    ]
    if report['ambiguous']:
        lines.append('Ambiguous trials:')
        lines.append('')
        for item in report['ambiguous']:
            lines.append(f"- {item['trial_id']}: detector {item['prediction']}. {item['notes']}")
        lines.append('')
    disagreements = [item for item in report['paired'] if item['kind'] in ('FP', 'FN')]
    if disagreements:
        lines.append('Disagreements:')
        lines.append('')
        for item in disagreements:
            lines.append(
                f"- {item['trial_id']} {item['kind']}: label {item['label']}, "
                f"detector {item['prediction']}, failed [{item['failed_criteria']}]. {item['notes']}"
            )
        lines.append('')
    if not report['accuracy_reported']:
        lines.append('Invalid label rows were present, so this file is not a final accuracy claim.')
        lines.append('')
    return '\n'.join(lines)


def write_report(path: Path, report: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    public = {key: value for key, value in report.items() if key != 'paired'}
    path.with_suffix('.json').write_text(json.dumps(public, indent=2) + '\n')
    path.with_suffix('.md').write_text(format_report(report))
