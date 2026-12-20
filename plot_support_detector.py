#!/usr/bin/env python3
"""Stage 1 plots. Needs matplotlib (.venv-psw).
The script plots support shares by reference class and detector threshold sensitivity.
Threshold curves compare development and held-out balanced accuracy with the height test on and off.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / 'results' / 'support_detector_v1'
COLORS = {'hang': '#3c6e9b', 'not_hang': '#b3632a', 'ambiguous': '#777777'}


def main():
    rows = list(csv.DictReader((OUT / 'validation_cases.csv').open()))
    tau = json.loads((OUT / 'frozen_detector.json').read_text())['tau']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for ref, color in COLORS.items():
        sel = [r for r in rows if r['reference'] == ref]
        ax.scatter([float(r['share_base']) for r in sel], [float(r['share_handle_peg']) for r in sel],
                   c=color, s=22, label=f'{ref} ({len(sel)})', alpha=0.8,
                   marker='o' if ref != 'ambiguous' else 'x')
    ax.axhline(tau, color='k', ls='--', lw=0.8)
    ax.text(0.62, tau + 0.02, f'frozen tau = {tau}', fontsize=8)
    ax.set_xlabel('rack-base share of mug weight (window mean)')
    ax.set_ylabel('handle-peg share of mug weight')
    ax.legend(fontsize=8)
    ax.set_title('Support shares by reference class', fontsize=9)

    sweep = list(csv.DictReader((OUT / 'threshold_sweep.csv').open()))
    ax = axes[1]
    for split_name, style in (('dev', '-'), ('heldout', '--')):
        for use_height, color in (('False', '#3c6e9b'), ('True', '#4d6b4a')):
            sel = [s for s in sweep if s['split'] == split_name and s['use_height'] == use_height]
            ax.plot([float(s['tau']) for s in sel], [float(s['balanced_accuracy']) for s in sel], style, color=color,
                    label=f"{split_name}, height test {'on' if use_height == 'True' else 'off'}")
    ambiguous = [r for r in rows if r['reference'] == 'ambiguous']
    taus = [float(s['tau']) for s in sweep if s['split'] == 'dev' and s['use_height'] == 'False']
    frac = [sum(float(r['share_handle_peg']) >= t for r in ambiguous) / len(ambiguous) for t in taus]
    ax.plot(taus, frac, ':', color='#777777', label='ambiguous cases accepted (fraction)')
    ax.axvline(tau, color='k', ls='--', lw=0.8)
    ax.set_xlabel('handle-peg share threshold tau')
    ax.set_ylabel('balanced accuracy / fraction')
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=7)
    ax.set_title('Threshold sensitivity (clear cases) and ambiguous acceptance', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'support_shares_and_threshold.png', dpi=130)
    print('plot written')


if __name__ == '__main__':
    main()
