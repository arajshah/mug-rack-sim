"""Support measurement: force sign, gravity balance, replay fidelity, and the frozen rule."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mugrack.detector import simulate
from mugrack.support import _component, measure
from run_support_detector import (
    OUT,
    reference_label,
    split,
    cases,
    support_detector,
)

ROOT = Path(__file__).resolve().parents[1]
HANG = ROOT / 'mug_on_rack.xml'
FLOOR = ROOT / 'mug_miss.xml'


class ForceAccountingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hang = measure(HANG, 15.0)
        cls.floor = measure(FLOOR, 15.0)

    def test_support_balances_gravity_at_rest(self):
        for result in (self.hang, self.floor):
            self.assertAlmostEqual(result['total_support_share'], result['expected_total_share'], places=3)
            self.assertAlmostEqual(result['total_support_share'], 1.0, places=2)

    def test_sign_is_force_on_the_mug(self):
        self.assertGreater(self.floor['share_floor'], 0.99)
        self.assertGreater(self.hang['share_handle_peg'], 0.9)

    def test_friction_contributes_to_vertical_support(self):
        self.assertGreater(self.hang['share_handle_peg'] - self.hang['normal_share_handle_peg'], 0.01)

    def test_counterfactual_peg_removal_drops_a_hanging_mug(self):
        self.assertGreater(self.hang['cf_no_pegs_drop_m'], 0.02)
        self.assertLess(self.floor['cf_no_pegs_drop_m'], 0.001)

    def test_second_pass_reproduces_the_original_rollout(self):
        original = simulate(HANG, 15.0)
        np.testing.assert_allclose(self.hang['final_pos'], original['final_pos'], atol=1e-12)

    def test_component_mapping(self):
        self.assertEqual(_component('mug_handle_upper', 'rack_peg_x_pos'), 'handle_peg')
        self.assertEqual(_component('mug_cup', 'rack_peg_y_neg'), 'cup_peg')
        self.assertEqual(_component('mug_cup', 'rack_base'), 'base')
        self.assertEqual(_component('mug_cup', 'rack_pole'), 'pole')
        self.assertEqual(_component('mug_cup', 'floor'), 'floor')


class RuleTests(unittest.TestCase):
    def _m(self, **kwargs):
        base = {
            'share_handle_peg': 0.95, 'peg_frac': 1.0, 'floor_frac': 0.0, 'mean_height': 0.12,
            'cf_no_pegs_drop_m': 0.06, 'touch_frac_base': 0.0, 'touch_frac_floor': 0.0,
        }
        base.update(kwargs)
        return base

    def test_base_loaded_mug_is_rejected_without_a_height_test(self):
        self.assertFalse(support_detector(self._m(share_handle_peg=0.11, mean_height=0.07), 0.6))
        self.assertTrue(support_detector(self._m(mean_height=0.03), 0.6))
        self.assertFalse(support_detector(self._m(mean_height=0.03), 0.6, use_height=True))

    def test_reference_rule(self):
        self.assertEqual(reference_label('hang', self._m())[0], 'hang')
        self.assertEqual(reference_label('hang', self._m(touch_frac_base=0.5))[0], 'ambiguous')
        self.assertEqual(reference_label('rest', self._m(cf_no_pegs_drop_m=0.0))[0], 'not_hang')
        self.assertEqual(reference_label('mixed', self._m())[0], 'ambiguous')

    def test_split_is_stratified_and_fixed(self):
        case_list = cases()
        first = split(case_list)
        self.assertEqual(first, split(case_list))
        for intent in {c['intent'] for c in case_list}:
            ids = [c['case_id'] for c in case_list if c['intent'] == intent]
            dev = sum(1 for cid in ids if first[cid] == 'dev')
            self.assertLessEqual(abs(dev - (len(ids) - dev)), 1)

    def test_frozen_threshold_was_chosen_on_dev(self):
        frozen = json.loads((OUT / 'frozen_detector.json').read_text())
        self.assertTrue(frozen['frozen_before_heldout'])
        self.assertIn(frozen['tau'], frozen['dev_tied_taus'])


if __name__ == '__main__':
    unittest.main()
