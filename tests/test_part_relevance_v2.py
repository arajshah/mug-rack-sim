"""Cross-demonstration scoring rules. No held-out physics."""
import unittest

import numpy as np

from mugrack.part_relevance import (
    DEMO_POS,
    DEMO_QUAT,
    extract_interactions,
    nominal_spec,
    sample_child_parts,
    sample_parent_parts,
    transform_from_pose,
)
from mugrack.part_relevance_multi import aggregate_pairs, heldout_catalog, pair_alignment, rank_scores


class CrossDemoTests(unittest.TestCase):
    def test_mean_score_rejects_a_failed_pair(self):
        summary = aggregate_pairs([
            {'status': 'ok', 'translation_m': 0.01, 'rotation_deg': 1.0, 'official_pose_distance': 0.02},
            {'status': 'no_interaction_points', 'translation_m': None, 'rotation_deg': None, 'official_pose_distance': None},
        ])
        self.assertEqual(summary['status'], 'incomplete')
        ranked = rank_scores([
            {'subset': 'good', 'status': 'ok', 'mean_translation_m': 0.002, 'mean_rotation_deg': 1.0, 'mean_official_pose_distance': 0.01},
            {'subset': 'bad', 'status': 'incomplete'},
        ])
        self.assertTrue(next(row['selected'] for row in ranked if row['subset'] == 'good'))
        self.assertFalse(next(row['tied_with_best'] for row in ranked if row['subset'] == 'bad'))

    def test_tie_uses_the_experiment_1_tolerances(self):
        ranked = rank_scores([
            {'subset': 'b', 'status': 'ok', 'mean_translation_m': 0.00, 'mean_rotation_deg': 0.0, 'mean_official_pose_distance': 0.0},
            {'subset': 'a', 'status': 'ok', 'mean_translation_m': 0.004, 'mean_rotation_deg': 4.0, 'mean_official_pose_distance': 0.02},
            {'subset': 'c', 'status': 'ok', 'mean_translation_m': 0.02, 'mean_rotation_deg': 1.0, 'mean_official_pose_distance': 0.03},
        ])
        tied = {row['subset'] for row in ranked if row['tied_with_best']}
        self.assertEqual(tied, {'a', 'b'})
        self.assertEqual(next(row['subset'] for row in ranked if row['selected']), 'b')

    def test_identical_rack_predicts_the_source_pose_for_every_relation(self):
        child = sample_child_parts()
        spec = nominal_spec()
        parent = sample_parent_parts(spec)
        source_pose = transform_from_pose(DEMO_POS, DEMO_QUAT)
        other = transform_from_pose(DEMO_POS + np.array([0.0, 0.0, 0.02]), DEMO_QUAT)
        interactions = extract_interactions(child, parent, source_pose)
        source = {'name': 'A', 'child': child, 'interactions': interactions, 'spec': spec, 'transform': source_pose}
        target = {'name': 'B', 'spec': spec, 'transform': other}
        handle = pair_alignment(source, target, (('handle', 'peg'),))
        trunk = pair_alignment(source, target, (('cup', 'trunk'),))
        self.assertEqual(handle['status'], 'ok')
        self.assertEqual(trunk['status'], 'ok')
        self.assertAlmostEqual(handle['translation_m'], 0.02, places=4)
        self.assertAlmostEqual(trunk['translation_m'], 0.02, places=4)
        same = pair_alignment(source, {**target, 'transform': source_pose}, (('handle', 'peg'),))
        self.assertLess(same['translation_m'], 1e-6)

    def test_heldout_catalog_does_not_repeat_the_demonstrations(self):
        names = {spec['name'] for spec in heldout_catalog()}
        self.assertGreaterEqual(len(names), 25)
        self.assertLessEqual(len(names), 40)
        for banned in ('D0', 'Dsame', 'D1', 'D2', 'D3', 'nominal'):
            self.assertNotIn(banned, names)
        heights = [spec.get('peg_dz', 0.0) for spec in heldout_catalog()]
        self.assertNotIn(0.025, heights)
        self.assertNotIn(-0.018, heights)


if __name__ == '__main__':
    unittest.main()
