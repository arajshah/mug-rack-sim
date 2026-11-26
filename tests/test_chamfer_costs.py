"""Chamfer alternatives. Requires the upstream clone and PyTorch."""
from __future__ import annotations

import unittest

import numpy as np
import torch

try:
    import importlib.util
    from pathlib import Path
    _spec = importlib.util.spec_from_file_location(
        'chamfer_costs', Path(__file__).resolve().parents[1] / 'mugrack' / 'chamfer_costs.py')
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    part_cost = _module.part_cost
except Exception as exc:  # pragma: no cover
    part_cost = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def _cloud(n, shift, rng):
    return rng.normal(size=(n, 3)) * 0.01 + shift


@unittest.skipIf(part_cost is None, f'chamfer costs unavailable: {_IMPORT_ERROR}')
class PartCostTests(unittest.TestCase):
    def test_duplicating_one_part_does_not_change_the_part_normalized_cost(self):
        rng = np.random.default_rng(0)
        cup = _cloud(10, np.array([0.0, 0.0, 0.1]), rng)
        handle = _cloud(10, np.array([0.0, 0.1, 0.1]), rng)
        obs = np.vstack([cup, handle])
        labels = np.zeros(len(obs))
        parts = np.array([0] * len(cup) + [1] * len(handle))
        duplicated = np.vstack([np.tile(cup, (5, 1)), handle])
        dup_labels = np.zeros(len(duplicated))
        dup_parts = np.array([0] * (5 * len(cup)) + [1] * len(handle))
        constraint = torch.tensor(obs + np.array([0.01, 0, 0]), dtype=torch.float32)
        first = part_cost(torch.tensor(obs, dtype=torch.float32), constraint, labels, labels, parts, parts)
        second = part_cost(torch.tensor(duplicated, dtype=torch.float32), constraint, dup_labels, labels, dup_parts, parts)
        self.assertAlmostEqual(float(first), float(second), places=4)

    def test_empty_label_is_skipped(self):
        obs = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32)
        labels = np.array([0.0, 1.0])
        parts = np.array([0, 0])
        # Constraint has only label 0. Label 1 is skipped; the cost is finite.
        constraint = torch.tensor([[0.0, 0.0, 0.2]], dtype=torch.float32)
        con_labels = np.array([0.0])
        value = part_cost(obs, constraint, labels, con_labels, parts, np.array([0]))
        self.assertTrue(torch.isfinite(value))

    def test_vectorized_cost_matches_the_reference_loop(self):
        rng = np.random.default_rng(2)
        labels = np.array([0.0] * 12 + [1.0] * 12)
        parts = np.array([0] * 12 + [1] * 12)
        obs = torch.tensor(rng.normal(size=(1, 24, 3)), dtype=torch.float32)
        warped = torch.tensor(rng.normal(size=(4, 24, 3)), dtype=torch.float32, requires_grad=True)
        reference = torch.stack([
            part_cost(obs[0], warped[row], labels, labels, parts, parts, density=True)
            for row in range(4)
        ])
        reference.sum().backward()
        reference_grad = warped.grad.detach().clone()
        warped.grad = None
        batched = _module.make_cost('combined', labels, parts, parts)
        values = batched(obs, warped, [labels])
        values.sum().backward()
        self.assertLess(float((values - reference).abs().max()), 1e-5)
        self.assertLess(float((warped.grad - reference_grad).abs().max()), 1e-5)

    def test_permutation_does_not_change_the_cost(self):
        rng = np.random.default_rng(1)
        obs = rng.normal(size=(12, 3))
        order = rng.permutation(12)
        labels = np.array([0] * 6 + [1] * 6)
        parts = np.array([0] * 6 + [1] * 6)
        constraint = torch.tensor(obs + 0.02, dtype=torch.float32)
        obs_t = torch.tensor(obs, dtype=torch.float32)
        first = part_cost(obs_t, constraint, labels.astype(float), labels.astype(float), parts, parts)
        second = part_cost(obs_t[order], constraint, labels[order].astype(float), labels.astype(float), parts[order], parts)
        self.assertAlmostEqual(float(first), float(second), places=5)


if __name__ == '__main__':
    unittest.main()
