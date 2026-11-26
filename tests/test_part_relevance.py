"""Oracle part-relationship rules. No physics and no transfer outcomes."""
import unittest

import numpy as np

from mugrack.part_relevance import (
    TIE_ROTATION_DEG,
    TIE_TRANSLATION_M,
    kabsch,
    mat_to_quat,
    pose_error,
    rank_reconstructions,
    realize_parent_point,
    rotation_angle_rad,
    subset_name,
    subsets,
    transform_from_pose,
)


class PartRelevanceTests(unittest.TestCase):
    def test_fifteen_nonempty_subsets(self):
        found = subsets()
        self.assertEqual(len(found), 15)
        self.assertEqual(len(set(map(subset_name, found))), 15)
        self.assertIn((('handle', 'peg'),), found)

    def test_kabsch_recovers_a_rigid_motion(self):
        source = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.3]])
        yaw = np.deg2rad(35.0)
        rotation = np.array([
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ])
        translation = np.array([0.2, -0.1, 0.05])
        target = source @ rotation.T + translation
        estimated = kabsch(source, target)
        self.assertLess(np.linalg.norm(estimated[:3, :3] - rotation), 1e-8)
        self.assertLess(np.linalg.norm(estimated[:3, 3] - translation), 1e-8)

    def test_rotation_distance_is_the_so3_angle(self):
        yaw = np.deg2rad(90.0)
        rotation = np.array([
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ])
        self.assertAlmostEqual(np.degrees(rotation_angle_rad(rotation)), 90.0, places=5)
        identity = np.eye(4)
        moved = np.eye(4)
        moved[:3, :3] = rotation
        moved[:3, 3] = [0.01, 0.0, 0.0]
        error = pose_error(moved, identity)
        self.assertAlmostEqual(error['translation_m'], 0.01, places=8)
        self.assertAlmostEqual(error['rotation_deg'], 90.0, places=5)
        self.assertAlmostEqual(error['official_pose_distance'], 0.01 + np.pi / 2, places=6)

    def test_shortened_peg_drops_the_point_instead_of_inventing_one(self):
        spec = {'peg_length_scale': 0.5, 'peg_angle_deg': 0.0, 'peg_dz': 0.0, 'pole_radius': 0.0375}
        self.assertIsNone(realize_parent_point('peg', (0.20, 0.0), spec))
        kept = realize_parent_point('peg', (0.02, 0.0), spec)
        self.assertIsNotNone(kept)

    def test_tie_rule_is_the_predeclared_tolerance(self):
        self.assertEqual(TIE_TRANSLATION_M, 0.005)
        self.assertEqual(TIE_ROTATION_DEG, 5.0)
        rows = [
            {'subset': 'b', 'status': 'ok', 'translation_m': 0.0, 'rotation_deg': 0.0, 'official_pose_distance': 0.0},
            {'subset': 'a', 'status': 'ok', 'translation_m': 0.004, 'rotation_deg': 4.0, 'official_pose_distance': 0.01},
            {'subset': 'c', 'status': 'ok', 'translation_m': 0.02, 'rotation_deg': 1.0, 'official_pose_distance': 0.03},
            {'subset': 'd', 'status': 'no_interaction_points', 'official_pose_distance': 0.0},
        ]
        ranked = rank_reconstructions(rows)
        tied = {row['subset'] for row in ranked if row['tied_with_best']}
        self.assertEqual(tied, {'a', 'b'})
        selected = next(row['subset'] for row in ranked if row['selected'])
        self.assertEqual(selected, 'b')
        self.assertFalse(next(row['tied_with_best'] for row in ranked if row['subset'] == 'd'))

    def test_demo_pose_convention(self):
        transform = transform_from_pose([0.115, -0.102, 0.128], [1, 0, 0, 0])
        self.assertTrue(np.allclose(transform[:3, 3], [0.115, -0.102, 0.128]))
        quat = mat_to_quat(np.eye(3))
        self.assertTrue(np.allclose(quat, [1, 0, 0, 0]))


if __name__ == '__main__':
    unittest.main()
