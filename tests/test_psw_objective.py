"""Upstream mask_and_cost_batch_pt weighting and the oracle final-alignment wiring.

Run with .venv-psw (needs PyTorch and the upstream clone).
"""
from __future__ import annotations

import unittest

import numpy as np
import torch

import psw_density_alignment as psw
from psw_density_alignment import mask_and_cost_batch_pt, upstream_final_alignment


def _cost(obs, obs_labels, constraint, constraint_labels):
    """Same argument order as identify_relevant_parts.construct_heuristic."""
    return float(mask_and_cost_batch_pt(
        torch.tensor(obs[None], dtype=torch.float32), [constraint_labels],
        torch.tensor(constraint[None], dtype=torch.float32), [obs_labels], switch_sides=True,
    )[0])


class MaskedCostTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.constraint = rng.normal(size=(30, 3))
        self.labels = np.array([0.0] * 15 + [1.0] * 15)
        self.obs = self.constraint + 0.01 * rng.normal(size=(30, 3))
        self.obs[:5] += 0.2

    def test_cost_is_one_sided_unsquared_mean(self):
        constraint = np.zeros((1, 3))
        obs = np.array([[1.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
        cost = _cost(obs, np.zeros(2), constraint, np.zeros(1))
        self.assertAlmostEqual(cost, 2.0, places=6)

    def test_duplicating_a_whole_label_pool_does_not_change_its_weight(self):
        base = _cost(self.obs, self.labels, self.constraint, self.labels)
        pool = self.labels == 0
        obs = np.vstack([self.obs, self.obs[pool], self.obs[pool]])
        labels = np.concatenate([self.labels, self.labels[pool], self.labels[pool]])
        self.assertAlmostEqual(_cost(obs, labels, self.constraint, self.labels), base, places=5)

    def test_duplicating_part_of_a_pool_changes_the_cost(self):
        base = _cost(self.obs, self.labels, self.constraint, self.labels)
        heavy = np.arange(5)
        obs = np.vstack([self.obs] + [self.obs[heavy]] * 5)
        labels = np.concatenate([self.labels] + [self.labels[heavy]] * 5)
        self.assertGreater(_cost(obs, labels, self.constraint, self.labels), base + 0.05)


class FinalAlignmentTests(unittest.TestCase):
    def test_compatible_oracle_targets_are_recovered(self):
        rng = np.random.default_rng(2)
        theta = rng.uniform(0, 2 * np.pi, 40)
        z_value = rng.uniform(0.01, 0.2, 40)
        cup = np.column_stack([0.076 * np.cos(theta), 0.076 * np.sin(theta), z_value])
        along = rng.uniform(0, 1, 40)
        handle = np.column_stack([np.zeros(40), 0.08 + 0.05 * along, 0.07 + 0.09 * along])
        target = np.eye(4)
        target[:3, 3] = [0.115, -0.102, 0.128]
        result = upstream_final_alignment(cup, handle, target, target, device='cpu')
        transform = np.asarray(result['transform'])
        self.assertLess(np.linalg.norm(transform[:3, 3] - target[:3, 3]), 0.01)

    def test_upstream_settings_match_test_heuristic(self):
        self.assertEqual((psw.LR, psw.N_STEPS, psw.N_ANGLES, psw.N_BATCHES), (1e-2, 100, 15, 12))


if __name__ == '__main__':
    unittest.main()
