"""Part-normalized Kabsch and the one-dimensional L1/L2 model."""
from __future__ import annotations

import unittest

import numpy as np

from mugrack.alignment_objectives import (
    kabsch_equal_points,
    kabsch_part_normalized,
    kabsch_unique,
    one_sided_chamfer,
)
from mugrack.density import sample_parts
from mugrack.mug_geom import nominal_mug
from mugrack.part_relevance import pose_error
from run_chamfer_mechanism import l1_optima, l2_optimum


def shift(vector):
    transform = np.eye(4)
    transform[:3, 3] = vector
    return transform


class ModelTests(unittest.TestCase):
    def test_l2_is_the_weighted_average_and_l1_is_the_heavier_target(self):
        self.assertAlmostEqual(l2_optimum(0.0, 1.0, 1, 1), 0.5)
        self.assertAlmostEqual(l2_optimum(0.0, 1.0, 1, 4), 0.8)
        self.assertEqual(l1_optima(0.0, 1.0, 4, 1), (0.0, 0.0))
        self.assertEqual(l1_optima(0.0, 1.0, 1, 4), (1.0, 1.0))
        self.assertEqual(l1_optima(0.0, 1.0, 1, 1), (0.0, 1.0))


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        geom = nominal_mug()
        self.base = sample_parts(geom, 'duplicate', (1, 1), 0)
        self.dense = sample_parts(geom, 'duplicate', (20, 1), 0)
        self.t_hp = np.eye(4)
        self.t_cp = shift([0.0, 0.0, 0.025])

    def test_duplicating_a_part_does_not_move_the_part_normalized_pose(self):
        first = kabsch_part_normalized(self.base['cup'], self.base['handle'], self.t_cp, self.t_hp)
        second = kabsch_part_normalized(self.dense['cup'], self.dense['handle'], self.t_cp, self.t_hp)
        delta = pose_error(first, second)
        self.assertLess(delta['translation_m'], 1e-9)
        self.assertLess(delta['rotation_deg'], 1e-4)

    def test_equal_points_does_move_when_the_cup_is_duplicated(self):
        first = kabsch_equal_points(self.base['cup'], self.base['handle'], self.t_cp, self.t_hp)
        second = kabsch_equal_points(self.dense['cup'], self.dense['handle'], self.t_cp, self.t_hp)
        self.assertGreater(pose_error(first, second)['translation_m'], 0.005)

    def test_unique_weighting_matches_the_base_sample(self):
        first = kabsch_unique(self.base['cup'], self.base['handle'], self.t_cp, self.t_hp)
        second = kabsch_unique(self.dense['cup'], self.dense['handle'], self.t_cp, self.t_hp)
        self.assertLess(pose_error(first, second)['translation_m'], 1e-9)

    def test_compatible_targets_agree_across_objectives(self):
        for fn in (kabsch_equal_points, kabsch_part_normalized, kabsch_unique):
            pose = fn(self.dense['cup'], self.dense['handle'], self.t_hp, self.t_hp)
            self.assertLess(pose_error(pose, self.t_hp)['translation_m'], 1e-9)

    def test_part_restricted_chamfer_ignores_the_other_part(self):
        source = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
        target = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        ids = np.array([0, 1])
        pooled = one_sided_chamfer(source, target)
        restricted = one_sided_chamfer(source, target, part_ids_source=ids, part_ids_target=ids)
        self.assertAlmostEqual(pooled, 0.05, places=8)
        self.assertAlmostEqual(restricted, 0.55, places=8)


if __name__ == '__main__':
    unittest.main()
