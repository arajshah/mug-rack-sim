#!/usr/bin/env python3
"""Three-GPU queue for Chamfer alternatives. One process per visible GPU.

Each finished configuration is written to results/chamfer_density_v3/runs/.
The queue skips configurations that already have a result file.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'chamfer_density_v3' / 'runs'
SAMPLES = ROOT / 'results' / 'chamfer_density_v1' / 'samples'
MODES = ('original', 'part', 'density', 'combined', 'squared', 'squared_part')
RATIOS = {'1:20', '1:2', '1:1', '2:1', '20:1'}
DEV_CONDITIONS = {
    'compatible_nominal', 'conflict_handle_dz_+0.025', 'conflict_cup_radius_0.082', 'conflict_low_handle_high_cup',
}


def jobs(split):
    found = []
    for path in sorted(SAMPLES.glob('*.npz')):
        parts = path.stem.split('__')
        if len(parts) != 4:
            continue
        condition, mode, ratio, seed = parts
        cup, handle = ratio[1:].split('h')
        ratio_text = f'{int(cup)}:{int(handle)}'
        if ratio_text not in RATIOS or int(seed[1:]) not in (0, 1):
            continue
        if split == 'dev' and condition not in DEV_CONDITIONS:
            continue
        if split == 'dev' and mode not in ('duplicate', 'resample', 'skew'):
            continue
        for cost in MODES:
            found.append((cost, path.stem))
    return found


def worker(gpu_index, task_list, physical_ids):
    os.environ['CUDA_VISIBLE_DEVICES'] = physical_ids[gpu_index]
    os.environ['OMP_NUM_THREADS'] = '1'
    import torch
    torch.set_num_threads(1)
    from psw_density_alignment import upstream_final_alignment
    import numpy as np
    for cost, sample_id in task_list:
        target = OUT / f'{cost}__{sample_id}.json'
        if target.exists():
            continue
        blob = np.load(SAMPLES / f'{sample_id}.npz')
        started = time.time()
        result = upstream_final_alignment(
            blob['cup'], blob['handle'], blob['t_hp'], blob['t_cp'], device='cuda', cost_mode=cost,
        )
        result.update(cost_mode=cost, sample_id=sample_id, seconds=time.time() - started, gpu=gpu_index)
        target.write_text(json.dumps(result))
        print(f'gpu {gpu_index} {cost} {sample_id} {result["seconds"]:.1f}s', flush=True)


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else 'dev'
    OUT.mkdir(parents=True, exist_ok=True)
    pending = [job for job in jobs(split) if not (OUT / f'{job[0]}__{job[1]}.json').exists()]
    print(f'{split}: {len(pending)} pending', flush=True)
    physical = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1,2').split(',')
    chunks = [pending[i::3] for i in range(3)]
    import multiprocessing as mp
    procs = [mp.Process(target=worker, args=(i, chunks[i], physical)) for i in range(3)]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    failed = [proc.exitcode for proc in procs if proc.exitcode]
    if failed:
        raise SystemExit(f'workers failed: {failed}')


if __name__ == '__main__':
    main()
