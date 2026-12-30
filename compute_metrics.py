#!/usr/bin/env python3
"""Score the detector against independent labels.

Exits with status 2 when no SUCCESS/FAILURE labels are present. Predictions
are not copied into the label file.
The accuracy report is written to a Markdown file and printed to standard output.
Labels are read independently of the predictions being scored.
The script exits with status 2 if either input file is missing.
"""
import argparse
import sys
from pathlib import Path

from mugrack.batch import read_rows
from mugrack.labels import read_labels
from mugrack.metrics import format_report, score_predictions, write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results/nominal'))
    parser.add_argument('--predictions', type=Path, default=None)
    parser.add_argument('--labels', type=Path, default=None)
    parser.add_argument('--report', type=Path, default=None)
    args = parser.parse_args()
    predictions = args.predictions or (args.results / 'trials.csv')
    labels = args.labels or (args.results / 'manual_labels.csv')
    report_path = args.report or (args.results / 'accuracy_report.md')
    if not predictions.exists():
        print(f'missing predictions: {predictions}', file=sys.stderr)
        return 2
    if not labels.exists():
        print(f'missing labels: {labels}', file=sys.stderr)
        print('Accuracy is not reported because there is no independent label file.', file=sys.stderr)
        return 2
    # Read predictions and independent labels separately before scoring.
    report = score_predictions(read_rows(predictions), read_labels(labels))
    write_report(report_path, report)
    print(format_report(report))
    if report['n_scored'] == 0:
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
