"""Sampling and Kabsch weighting for the density experiment. No rollouts."""
from __future__ import annotations

import unittest

import numpy as np

from mugrack.density import (
    BASE_POINTS,
    RATIOS,
    SKEW_POINTS,
    conditions,
    evaluation_sets,
    kabsch_whole,
    pose_metrics,
    relationship_targets,
    sample_cup,
    sample_handle,
    sample_parts,
)
from mugrack.mug_geom import nominal_mug, pose_delta
from mugrack.part_relevance import _capsule_frame
from mugrack.spatial import dist_point_segment
from run_chamfer_density import parse_id, sample_id


def translation(vector):
    transform = np.eye(4)
    transform[:3, 3] = vector
    return transform


class SamplingTests(unittest.TestCase):
    def test_cup_points_lie_on_the_lateral_surface(self):
        geom = nominal_mug()
        points = sample_cup(geom, 500, np.random.default_rng(0))
        radial = np.hypot(points[:, 0] - geom.cup_center[0], points[:, 1] - geom.cup_center[1])
        np.testing.assert_allclose(radial, geom.cup_radius, atol=1e-12)
        self.assertTrue(np.all(np.abs(points[:, 2] - geom.cup_center[2]) <= geom.cup_half))

    def test_handle_points_lie_on_a_capsule_surface(self):
        geom = nominal_mug()
        points = sample_handle(geom, 500, np.random.default_rng(1))
        for point in points:
            gaps = [abs(dist_point_segment(point, a, b)[0] - geom.handle_radius) for a, b in geom.capsules]
            self.assertLess(min(gaps), 1e-9)

    def test_duplicate_mode_tiles_one_base_sample(self):
        geom = nominal_mug()
        parts = sample_parts(geom, 'duplicate', (5, 1), 3)
        self.assertEqual(len(parts['cup']), 5 * BASE_POINTS)
        self.assertEqual(len(parts['handle']), BASE_POINTS)
        self.assertEqual(len(np.unique(parts['cup'], axis=0)), BASE_POINTS)
        np.testing.assert_array_equal(parts['cup'][:BASE_POINTS], parts['cup'][BASE_POINTS:2 * BASE_POINTS])

    def test_resample_mode_draws_distinct_points(self):
        parts = sample_parts(nominal_mug(), 'resample', (1, 10), 0)
        self.assertEqual(len(parts['handle']), 10 * BASE_POINTS)
        self.assertEqual(len(np.unique(parts['handle'], axis=0)), 10 * BASE_POINTS)

    def test_skew_mode_keeps_counts_and_moves_density(self):
        geom = nominal_mug()
        parts = sample_parts(geom, 'skew', (10, 1), 0)
        self.assertEqual(len(parts['cup']), SKEW_POINTS)
        self.assertEqual(len(parts['handle']), SKEW_POINTS)
        near = np.mean(parts['cup'][:, 1] > geom.cup_center[1])
        self.assertGreater(near, 0.8)

    def test_sampling_is_reproducible(self):
        first = sample_parts(nominal_mug(), 'resample', (2, 1), 4)
        second = sample_parts(nominal_mug(), 'resample', (2, 1), 4)
        np.testing.assert_array_equal(first['cup'], second['cup'])

    def test_sample_id_round_trip(self):
        meta = parse_id(sample_id('conflict_cup_radius_0.082', 'skew', (1, 20), 2))
        self.assertEqual(meta, {'condition': 'conflict_cup_radius_0.082', 'mode': 'skew', 'cup_k': 1, 'handle_k': 20, 'seed': 2})


class KabschWeightingTests(unittest.TestCase):
    def test_compatible_targets_are_invariant_to_density(self):
        condition = next(c for c in conditions() if c['name'] == 'compatible_raised_peg')
        targets = relationship_targets(condition)
        for ratio in RATIOS:
            parts = sample_parts(targets['geom'], 'resample', ratio, 0)
            fit = kabsch_whole(parts['cup'], parts['handle'], targets['CP'], targets['HP'])
            delta = pose_delta(fit['transform'], targets['HP'])
            self.assertLess(delta['translation_m'], 1e-9)
            self.assertLess(delta['rotation_deg'], 1e-5)

    def test_translation_conflict_without_torque_is_count_weighted(self):
        rng = np.random.default_rng(0)
        cloud = rng.normal(size=(40, 3))
        shift = np.array([0.0, 0.0, 0.03])
        for cup_k, handle_k in ((1, 1), (5, 1), (1, 5), (20, 1)):
            cup = np.tile(cloud, (cup_k, 1))
            handle = np.tile(cloud, (handle_k, 1))
            fit = kabsch_whole(cup, handle, translation(shift), np.eye(4))
            expected = cup_k / (cup_k + handle_k)
            np.testing.assert_allclose(fit['transform'][:3, 3], expected * shift, atol=1e-12)
            np.testing.assert_allclose(fit['transform'][:3, :3], np.eye(3), atol=1e-12)

    def test_conflicting_condition_moves_toward_the_denser_part(self):
        condition = next(c for c in conditions() if c['name'] == 'conflict_handle_dz_+0.025')
        targets = relationship_targets(condition)
        evals = evaluation_sets(targets['geom'])
        fractions = []
        for ratio in ((1, 20), (1, 1), (20, 1)):
            parts = sample_parts(targets['geom'], 'duplicate', ratio, 0)
            fit = kabsch_whole(parts['cup'], parts['handle'], targets['CP'], targets['HP'])
            fractions.append(pose_metrics(fit['transform'], targets['HP'], targets['CP'], None, evals)['toward_cp_fraction'])
        self.assertLess(fractions[0], fractions[1])
        self.assertLess(fractions[1], fractions[2])


class MetricTests(unittest.TestCase):
    def test_fraction_is_zero_at_hp_and_one_at_cp(self):
        geom = nominal_mug()
        evals = evaluation_sets(geom)
        t_hp = np.eye(4)
        t_cp = translation([0.0, 0.01, 0.02])
        at_hp = pose_metrics(t_hp, t_hp, t_cp, None, evals)
        at_cp = pose_metrics(t_cp, t_hp, t_cp, None, evals)
        self.assertAlmostEqual(at_hp['toward_cp_fraction'], 0.0, places=12)
        self.assertAlmostEqual(at_cp['toward_cp_fraction'], 1.0, places=12)
        self.assertAlmostEqual(at_hp['hp_residual_m'], 0.0, places=12)
        self.assertAlmostEqual(at_cp['cp_residual_m'], 0.0, places=12)

    def test_fraction_is_undefined_for_compatible_targets(self):
        evals = evaluation_sets(nominal_mug())
        row = pose_metrics(np.eye(4), np.eye(4), np.eye(4), np.eye(4), evals)
        self.assertIsNone(row['toward_cp_fraction'])
        self.assertEqual(row['vs_balanced_translation_m'], 0.0)

    def test_evaluation_set_does_not_depend_on_sampling(self):
        geom = nominal_mug()
        first = evaluation_sets(geom)
        sample_parts(geom, 'resample', (20, 1), 0)
        second = evaluation_sets(geom)
        np.testing.assert_array_equal(first['cup'], second['cup'])
        self.assertEqual(len(first['cup']), 288)
        self.assertEqual(len(first['handle']), 192)


if __name__ == '__main__':
    unittest.main()
