#!/usr/bin/env python3
"""Plots for results/chamfer_density_v1. Needs matplotlib (.venv-psw).
Plots compare alignment errors and physical success rates across sampling ratios.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent / 'results' / 'chamfer_density_v1'
ORDER = ['1:20', '1:10', '1:5', '1:2', '1:1', '2:1', '5:1', '10:1', '20:1']
OBJECTIVES = ['kabsch_local', 'psw_chamfer']
MODES = ['duplicate', 'resample', 'skew']
COLORS = {'duplicate': '#3c6e9b', 'resample': '#b3632a', 'skew': '#4d6b4a'}
CONFLICTS = ['conflict_handle_dz_+0.025', 'conflict_cup_radius_0.082', 'conflict_low_handle_high_cup']
COMPATIBLE = ['compatible_nominal', 'compatible_raised_peg']


def load(name):
    with (OUT / name).open() as handle:
        return list(csv.DictReader(handle))


def num(value):
    return float(value) if value not in ('', None, 'None') else np.nan


def series(rows, key, transform=lambda v: v):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['ratio']].append(transform(row[key]))
    x, mean, low, high = [], [], [], []
    for index, ratio in enumerate(ORDER):
        values = np.array([v for v in grouped.get(ratio, []) if not np.isnan(v)])
        if len(values) == 0:
            continue
        x.append(index)
        mean.append(values.mean())
        low.append(values.min())
        high.append(values.max())
    return np.array(x), np.array(mean), np.array(low), np.array(high)


def frame(ax, ylabel):
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels(ORDER, fontsize=7)
    ax.set_xlabel('cup:handle (skew: cup near:far)', fontsize=7)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.axvline(4, color='0.8', lw=0.8)
    ax.tick_params(labelsize=7)


def plot_grid(rows, conds, key, ylabel, filename, transform=lambda v: num(v), ref=None, title=''):
    objectives = [o for o in OBJECTIVES + ['psw_chamfer_fixed_scale'] if any(r['objective'] == o for r in rows)]
    fig, axes = plt.subplots(len(objectives), len(conds), figsize=(3.4 * len(conds), 2.7 * len(objectives)), squeeze=False)
    for i, objective in enumerate(objectives):
        for j, cond in enumerate(conds):
            ax = axes[i][j]
            for mode in MODES:
                sel = [r for r in rows if r['objective'] == objective and r['condition'] == cond and r['mode'] == mode]
                if not sel:
                    continue
                x, mean, low, high = series(sel, key, transform)
                ax.plot(x, mean, '-o', ms=3, color=COLORS[mode], label=mode)
                ax.fill_between(x, low, high, color=COLORS[mode], alpha=0.15)
            if ref is not None:
                for value in ref:
                    ax.axhline(value, color='k', lw=0.6, ls=':')
            ax.set_title(f'{objective}\n{cond}', fontsize=7)
            frame(ax, ylabel)
    axes[0][0].legend(fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=130)
    plt.close(fig)


def plot_residuals(rows):
    objectives = [o for o in OBJECTIVES if any(r['objective'] == o for r in rows)]
    fig, axes = plt.subplots(len(objectives), len(CONFLICTS), figsize=(3.6 * len(CONFLICTS), 2.8 * len(objectives)), squeeze=False)
    for i, objective in enumerate(objectives):
        for j, cond in enumerate(CONFLICTS):
            ax = axes[i][j]
            for mode, style in (('duplicate', '-'), ('resample', '--'), ('skew', ':')):
                sel = [r for r in rows if r['objective'] == objective and r['condition'] == cond and r['mode'] == mode]
                for key, color in (('hp_residual_m', '#3c6e9b'), ('cp_residual_m', '#b3632a')):
                    x, mean, _low, _high = series(sel, key, lambda v: num(v) * 1000)
                    ax.plot(x, mean, style, marker='o', ms=2.5, color=color,
                            label=f"{key.split('_')[0].upper()} {mode}")
            ax.set_title(f'{objective}\n{cond}', fontsize=7)
            frame(ax, 'residual on fixed points (mm)')
    axes[0][0].legend(fontsize=6, ncol=2)
    fig.suptitle('HP and CP residuals versus sampling ratio', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'residuals_vs_ratio.png', dpi=130)
    plt.close(fig)


def plot_success(phys):
    objectives = [o for o in OBJECTIVES + ['psw_chamfer_fixed_scale'] if any(r['objective'] == o for r in phys)]
    conds = CONFLICTS + COMPATIBLE
    fig, axes = plt.subplots(len(objectives), len(conds), figsize=(3.0 * len(conds), 2.6 * len(objectives)), squeeze=False)
    for i, objective in enumerate(objectives):
        for j, cond in enumerate(conds):
            ax = axes[i][j]
            for mode in ('duplicate', 'resample', 'skew'):
                sel = [r for r in phys if r['objective'] == objective and r['condition'] == cond and r['mode'] == mode]
                if not sel:
                    continue
                for key, style, name in (
                    ('admissible_success', '-', 'admissible'),
                    ('eventual_hanging', ':', 'eventual'),
                    ('adm_peg', '--', 'admissible & peg-supported (diag)'),
                ):
                    x, mean, _l, _h = series(sel, key, lambda v: 1.0 if v == 'True' else 0.0)
                    ax.plot(x, mean, style, marker='o', ms=2.5, color=COLORS[mode], label=f'{mode} {name}')
            ax.set_ylim(-0.05, 1.05)
            ax.set_title(f'{objective}\n{cond}', fontsize=7)
            frame(ax, 'success rate')
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=7)
    fig.suptitle('Admissible transfer (solid), eventual hanging (dotted), admissible and <50% load on rack base (dashed, diagnostic)', fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / 'success_vs_ratio.png', dpi=130)
    plt.close(fig)


def main():
    rows = load('alignment_results.csv')
    phys = load('physical_results.csv')
    for row in phys:
        row['adm_peg'] = str(row['admissible_success'] == 'True' and row['diag_peg_supported_hanging'] == 'True')
    plot_grid(rows, CONFLICTS, 'toward_cp_fraction', 'fraction toward CP target', 'pose_toward_cp_vs_ratio.png',
              ref=(0.0, 1.0), title='Predicted pose position between HP target (0) and CP target (1)')
    plot_grid(rows, CONFLICTS + COMPATIBLE, 'vs_balanced_translation_m', 'shift from 1:1 (mm)',
              'pose_displacement_vs_ratio.png', transform=lambda v: num(v) * 1000,
              title='Translation change relative to the balanced (1:1) prediction, same seed')
    plot_grid(rows, CONFLICTS + COMPATIBLE, 'vs_balanced_rotation_deg', 'rotation from 1:1 (deg)',
              'pose_rotation_vs_ratio.png', title='Rotation change relative to the balanced (1:1) prediction, same seed')
    plot_residuals(rows)
    plot_grid(phys, CONFLICTS + COMPATIBLE, 'initial_min_dist_m', 'initial contact distance (mm)',
              'penetration_vs_ratio.png', transform=lambda v: num(v) * 1000 if v not in ('', None) else 0.0,
              ref=(-4.0,), title='Initial penetration (negative = interpenetration); dotted line is the -4 mm tolerance')
    plot_success(phys)
    print('plots written')


if __name__ == '__main__':
    main()
