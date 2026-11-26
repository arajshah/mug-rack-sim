"""Checks that do not depend on the visual labels."""
import json
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from mugrack.detector import (
    OUTCOMES,
    classify,
    classify_hanging,
    classify_settled,
    outcome_category,
    run,
    simulate,
)
from mugrack.v2_eval import support_mode
from mugrack.metrics import score_predictions
from mugrack.scene import build_scene_xml
from mugrack.spatial import (
    NOMINAL_PEG_FROMTO,
    analyze_pose,
    euler_quat,
    identity_quat,
    quat_to_mat,
)
from mugrack.trials import N_TRIALS, generate_trials

ROOT = Path(__file__).resolve().parents[1]


class DetectorTests(unittest.TestCase):
    def test_classify_uses_strict_original_inequalities(self):
        self.assertTrue(classify(0.12, 0.01, 0.02, 0.5, 0.0)[0])
        self.assertFalse(classify(0.05, 0.01, 0.02, 0.5, 0.0)[0])
        self.assertFalse(classify(0.12, 0.05, 0.02, 0.5, 0.0)[0])
        self.assertFalse(classify(0.12, 0.01, 0.1, 0.5, 0.0)[0])
        self.assertFalse(classify(0.12, 0.01, 0.02, 0.20, 0.0)[0])
        self.assertFalse(classify(0.12, 0.01, 0.02, 0.5, 0.05)[0])

    def test_four_outcome_categories(self):
        hanging, _ = classify_hanging(0.12, 0.5, 0.0)
        settled, _ = classify_settled(0.01, 0.02)
        self.assertTrue(hanging and settled)
        self.assertEqual(outcome_category(hanging, settled), 'hanging_and_settled')
        self.assertTrue(classify(0.12, 0.01, 0.02, 0.5, 0.0)[0])

        hanging, _ = classify_hanging(0.09, 1.0, 0.0)
        settled, failed = classify_settled(0.03, 0.223)
        self.assertTrue(hanging)
        self.assertFalse(settled)
        self.assertEqual(failed, ['angular_speed'])
        self.assertEqual(outcome_category(hanging, settled), 'hanging_not_settled')
        self.assertFalse(classify(0.09, 0.03, 0.223, 1.0, 0.0)[0])

        hanging, _ = classify_hanging(-0.002, 0.0, 1.0)
        settled, _ = classify_settled(0.0, 0.0)
        self.assertFalse(hanging)
        self.assertTrue(settled)
        self.assertEqual(outcome_category(hanging, settled), 'not_hanging_settled')
        self.assertFalse(classify(-0.002, 0.0, 0.0, 0.0, 1.0)[0])

        hanging, _ = classify_hanging(0.02, 0.0, 0.0)
        settled, _ = classify_settled(1.2, 2.0)
        self.assertFalse(hanging)
        self.assertFalse(settled)
        self.assertEqual(outcome_category(hanging, settled), 'not_hanging_not_settled')
        self.assertFalse(classify(0.02, 1.2, 2.0, 0.0, 0.0)[0])
        self.assertEqual(set(OUTCOMES), {
            'hanging_and_settled',
            'hanging_not_settled',
            'not_hanging_settled',
            'not_hanging_not_settled',
        })

    def test_velocity_does_not_decide_hanging_and_pole_contact_is_not_enough(self):
        self.assertTrue(classify_hanging(0.12, 1.0, 0.0)[0])
        self.assertFalse(classify_settled(0.2, 0.4)[0])
        # Elevated, off the floor, and not touching the handle to a peg.
        self.assertFalse(classify_hanging(0.09, 0.0, 0.0)[0])
        self.assertEqual(support_mode(0.0, 0.0, 1.0, 0.09), 'pole_without_handle')
        self.assertEqual(support_mode(1.0, 0.0, 1.0, 0.12), 'handle_peg')
        self.assertEqual(support_mode(0.0, 1.0, 0.0, 0.0), 'floor')

    def test_original_detector_is_the_conjunction(self):
        heights = (0.0, 0.05, 0.12)
        speeds = (0.0, 0.05, 0.2)
        angles = (0.0, 0.1, 0.3)
        pegs = (0.0, 0.20, 0.5)
        floors = (0.0, 0.05, 1.0)
        for height in heights:
            for linear in speeds:
                for angular in angles:
                    for peg in pegs:
                        for floor in floors:
                            original, _ = classify(height, linear, angular, peg, floor)
                            hanging, _ = classify_hanging(height, peg, floor)
                            settled, _ = classify_settled(linear, angular)
                            self.assertEqual(original, hanging and settled)

    def test_yaw_matrix(self):
        rotation = quat_to_mat(euler_quat(90, 0, 0))
        self.assertTrue(np.allclose(rotation[:, 0], [0, 1, 0], atol=1e-8))
        self.assertTrue(np.allclose(rotation[:, 1], [-1, 0, 0], atol=1e-8))

    def test_baseline_poses_have_the_expected_hook_relation(self):
        hung = analyze_pose((0.115, -0.102, 0.128), identity_quat())
        self.assertTrue(hung['threaded'])
        self.assertGreater(hung['clearance_m'], 0.0)
        self.assertLess(hung['handle_hook_distance_m'], 0.02)
        miss = analyze_pose((0.42, -0.102, 0.128), identity_quat())
        self.assertFalse(miss['threaded'])
        self.assertGreater(miss['handle_hook_distance_m'], 0.15)
        # Crossing the handle plane far from the opening is not a thread.
        far = analyze_pose((0.02, -0.50, 0.19), identity_quat())
        self.assertFalse(far['threaded'])
        self.assertGreater(far['handle_hook_distance_m'], 0.2)

    def test_nominal_xml_matches_baseline_peg_strings(self):
        xml = build_scene_xml((0.115, -0.102, 0.128), None)
        for name, fromto in NOMINAL_PEG_FROMTO.items():
            self.assertIn(f'name="{name}" type="capsule" fromto="{fromto}"', xml)
        self.assertIn('pos="0.115 -0.102 0.128"', xml)
        self.assertNotIn('quat=', xml)

    def test_importing_build_scene_does_not_rewrite_baselines(self):
        before = (ROOT / 'mug_on_rack.xml').read_bytes()
        import build_scene  # noqa: F401
        after = (ROOT / 'mug_on_rack.xml').read_bytes()
        self.assertEqual(before, after)
        self.assertIn(b'pos="0.115 -0.102 0.128"', before)
        miss = (ROOT / 'mug_miss.xml').read_bytes()
        self.assertIn(b'pos="0.42 -0.102 0.128"', miss)

    def test_generated_capsule_matches_baseline_model(self):
        xml = build_scene_xml((0.115, -0.102, 0.128), None)
        generated = mujoco.MjModel.from_xml_string(xml)
        original = mujoco.MjModel.from_xml_path(str(ROOT / 'mug_on_rack.xml'))
        self.assertEqual(generated.ngeom, original.ngeom)
        self.assertTrue(np.allclose(generated.geom_size, original.geom_size))
        self.assertTrue(np.allclose(generated.geom_pos, original.geom_pos, atol=1e-8))
        self.assertTrue(np.allclose(generated.body_pos, original.body_pos, atol=1e-8))

    def test_fifteen_second_baselines(self):
        hung = simulate(ROOT / 'mug_on_rack.xml', 15.0)
        miss = simulate(ROOT / 'mug_miss.xml', 15.0)
        self.assertTrue(hung['likely_hanging'])
        self.assertEqual(hung['outcome'], 'hanging_and_settled')
        self.assertTrue(hung['hanging_success'] and hung['settled'])
        self.assertGreater(hung['mean_height'], 0.08)
        self.assertGreater(hung['peg_frac'], 0.9)
        self.assertEqual(hung['floor_frac'], 0.0)
        self.assertFalse(miss['likely_hanging'])
        self.assertEqual(miss['outcome'], 'not_hanging_settled')
        self.assertFalse(miss['hanging_success'])
        self.assertTrue(miss['settled'])
        self.assertLess(miss['mean_height'], 0.02)
        self.assertGreater(miss['floor_frac'], 0.9)
        printed = run(ROOT / 'mug_on_rack.xml', 15.0)
        self.assertTrue(printed['likely_hanging'])
        self.assertAlmostEqual(printed['mean_height'], hung['mean_height'], places=6)
        self.assertAlmostEqual(printed['peg_frac'], hung['peg_frac'], places=6)

    def test_metrics_ignore_unlabeled_and_ambiguous(self):
        rows = [
            {'trial_id': 'a', 'prediction': 'PASS'},
            {'trial_id': 'b', 'prediction': 'FAIL'},
            {'trial_id': 'c', 'prediction': 'PASS'},
            {'trial_id': 'd', 'prediction': 'FAIL'},
            {'trial_id': 'e', 'prediction': 'PASS'},
        ]
        labels = {
            'a': {'label': 'SUCCESS', 'notes': '', 'evidence': ''},
            'b': {'label': 'FAILURE', 'notes': '', 'evidence': ''},
            'c': {'label': 'FAILURE', 'notes': '', 'evidence': ''},
            'd': {'label': 'SUCCESS', 'notes': '', 'evidence': ''},
            'e': {'label': 'AMBIGUOUS', 'notes': 'unclear', 'evidence': ''},
        }
        report = score_predictions(rows, labels)
        self.assertEqual(report['n_scored'], 4)
        self.assertEqual(report['n_ambiguous'], 1)
        self.assertEqual(report['counts'], {'TP': 1, 'FP': 1, 'FN': 1, 'TN': 1})
        self.assertEqual(report['accuracy'], 0.5)
        self.assertEqual(report['false_positives'], 1)
        self.assertEqual(report['false_negatives'], 1)
        empty = score_predictions(rows, {})
        self.assertEqual(empty['n_scored'], 0)
        self.assertFalse(empty['accuracy_reported'])
        self.assertIsNone(empty['accuracy'])

    def test_trial_generator_is_reproducible_and_stratified(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = generate_trials(Path(tmp) / 'a', seed=20261117)
            second = generate_trials(Path(tmp) / 'b', seed=20261117)
        self.assertEqual(len(first['trials']), N_TRIALS)
        poses = [(t['mug_pos'], t['mug_quat'], t['category']) for t in first['trials']]
        again = [(t['mug_pos'], t['mug_quat'], t['category']) for t in second['trials']]
        self.assertEqual(poses, again)
        counts = {}
        for trial in first['trials']:
            counts[trial['category']] = counts.get(trial['category'], 0) + 1
            if trial['category'] == 'obvious_miss':
                self.assertFalse(trial['analysis']['threaded'])
                self.assertGreater(trial['analysis']['handle_hook_distance_m'], 0.05)
            if trial['category'] == 'clear_success':
                self.assertTrue(trial['analysis']['threaded'])
                self.assertGreaterEqual(trial['analysis']['clearance_m'], 0.0015)
            dist = trial['initial_min_dist_m']
            if trial['category'] != 'baseline_success' and dist is not None:
                self.assertGreaterEqual(dist, -0.004)
        self.assertEqual(counts['baseline_success'], 1)
        self.assertEqual(counts['baseline_miss'], 1)
        self.assertEqual(counts['clear_success'], 11)
        self.assertEqual(counts['obvious_miss'], 13)
        self.assertEqual(counts['borderline'], 14)
        self.assertEqual(first['seed'], 20261117)
        json.dumps(first)


if __name__ == '__main__':
    unittest.main()
