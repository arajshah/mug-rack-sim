#!/usr/bin/env python3
"""Run the upstream PSW final-alignment objective on prepared density samples.

Runs in .venv-psw (PyTorch). Upstream code is imported from the read-only
clone at .upstream/shape_warping (commit a3c67e124a5f) and is not modified.
The call wiring copies examples/identify_relevant_parts.py:test_heuristic,
with oracle part clouds and oracle per-relationship transforms in place of
learned warp reconstructions and infer_relpose.

Input:  results/chamfer_density_v1/samples/*.npz   (written by run_chamfer_density.py prepare)
Output: results/chamfer_density_v1/psw_predictions.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / '.upstream' / 'shape_warping' / 'src'
OUT = ROOT / 'results' / 'chamfer_density_v1'

# Upstream utils imports cycpd at module level for warp-model learning only.
try:
    import cycpd  # noqa: F401
except ImportError:
    stub = types.ModuleType('cycpd')
    stub.deformable_registration = None
    sys.modules['cycpd'] = stub
    CYCPD_STUBBED = True
else:
    CYCPD_STUBBED = False

sys.path.insert(0, str(UPSTREAM))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from shape_warping import utils  # noqa: E402
from shape_warping.shape_reconstruction import (  # noqa: E402
    ObjectSE3Batch,
    mask_and_cost_batch_pt,
    warp_to_pcd_se3,
)
from shape_warping.skill_transfer import ALIGNMENT_ONLY_INFERENCE_KWARGS  # noqa: E402

# Upstream test_heuristic settings.
LR = 1e-2
N_STEPS = 100
N_ANGLES = 15
N_BATCHES = 12
OPT_SEED = 1234


def upstream_final_alignment(cup, handle, t_hp, t_cp, *, train_scales=True, opt_seed=OPT_SEED, device='cuda', cost_mode='original'):
    """test_heuristic for relevant_parts = [(handle, branch), (cup, branch)] with oracle inputs."""
    relevant_parts = [('handle', 'branch'), ('cup', 'branch')]
    segmented = {'handle': handle, 'cup': cup}
    transforms = {('handle', 'branch'): t_hp, ('cup', 'branch'): t_cp}

    # get_relational_labels(..., include_z=False) -> utils.get_part_labels on the (cup, handle) pair.
    labels = utils.get_part_labels([{'cup': cup, 'handle': handle}], include_z=False)
    # Oracle: the constraint uses the same points as the observation, so canon labels equal observed labels.
    source_labels = np.concatenate([labels[part][0] for part, _ in relevant_parts])
    canon_labels = source_labels.copy()

    constraint_components = {pair: segmented[pair[0]] for pair in relevant_parts}
    constraint_shape = utils.ConstraintShape.from_part_reconstructions(constraint_components, transforms)
    constraint_shape.canon_labels = canon_labels

    alignment_obs = np.concatenate([segmented[part] for part, _ in relevant_parts])
    part_obs = np.concatenate([np.full(len(segmented[part]), index) for index, (part, _) in enumerate(relevant_parts)])
    if cost_mode == 'original':
        def cost_function(source, target, canon_part_labels):
            return mask_and_cost_batch_pt(source, canon_part_labels, target, [source_labels], switch_sides=True)
    else:
        import importlib.util
        spec = importlib.util.spec_from_file_location('chamfer_costs', ROOT / 'mugrack' / 'chamfer_costs.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cost_function = module.make_cost(cost_mode, source_labels, part_obs, part_obs.copy())
    np.random.seed(opt_seed)
    torch.manual_seed(opt_seed)
    warp = ObjectSE3Batch(
        constraint_shape,
        alignment_obs,
        canon_labels=[constraint_shape.canon_labels],
        cost_function=cost_function,
        device=device,
        lr=LR,
        n_steps=N_STEPS,
    )
    kwargs = dict(ALIGNMENT_ONLY_INFERENCE_KWARGS)
    kwargs['train_scales'] = train_scales
    _pcd, cost, params = warp_to_pcd_se3(warp, n_angles=N_ANGLES, n_batches=N_BATCHES, inference_kwargs=kwargs)
    final = constraint_shape.center_transform @ np.linalg.inv(
        utils.pos_quat_to_transform(params.position, params.quat)
    )
    label_counts = {
        part: {str(int(v)): int(np.sum(labels[part][0] == v)) for v in np.unique(labels[part][0])}
        for part in ('cup', 'handle')
    }
    return {
        'transform': final.tolist(),
        'final_cost': float(cost),
        'scale': [float(v) for v in np.asarray(params.scale).ravel()],
        'label_counts': label_counts,
    }


def _job(args):
    path, train_scales, device = args
    torch.set_num_threads(1)
    blob = np.load(path)
    start = time.time()
    result = upstream_final_alignment(
        blob['cup'], blob['handle'], blob['t_hp'], blob['t_cp'], train_scales=train_scales, device=device,
    )
    result['seconds'] = time.time() - start
    result['sample_id'] = Path(path).stem
    result['train_scales'] = train_scales
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--fixed-scale', action='store_true', help='diagnostic: train_scales=False')
    parser.add_argument('--match', action='append', default=[], help='only sample ids containing every given string')
    parser.add_argument('--seeds', default='0,1,2', help='comma-separated sampling seeds to run')
    args = parser.parse_args()
    seeds = {f's{s.strip()}' for s in args.seeds.split(',')}
    files = sorted((OUT / 'samples').glob('*.npz'))
    files = [
        f for f in files
        if all(text in f.stem for text in args.match) and f.stem.rsplit('__', 1)[-1] in seeds
    ]
    # Largest point sets first so the slow jobs do not trail at the end.
    files.sort(key=lambda f: -f.stat().st_size)
    if args.limit:
        files = files[:args.limit]
    train_scales = not args.fixed_scale
    name = 'psw_predictions_fixed_scale.json' if args.fixed_scale else 'psw_predictions.json'
    target = OUT / name
    done = {}
    if target.exists():
        done = {row['sample_id']: row for row in json.loads(target.read_text())}
    todo = [(str(f), train_scales, args.device) for f in files if f.stem not in done]
    print(f'{len(todo)} to run, {len(done)} cached, cycpd stubbed={CYCPD_STUBBED}', flush=True)
    results = list(done.values())
    with get_context('spawn').Pool(args.workers) as pool:
        for index, row in enumerate(pool.imap_unordered(_job, todo), 1):
            results.append(row)
            if index % 10 == 0 or index == len(todo):
                target.write_text(json.dumps(results))
                print(f'{index}/{len(todo)} last {row["sample_id"]} {row["seconds"]:.1f}s', flush=True)
    target.write_text(json.dumps(results))


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    main()
