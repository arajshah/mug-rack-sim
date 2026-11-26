"""Geometry retargeting. No rollouts."""
from __future__ import annotations

import unittest

import numpy as np

from mugrack.mug_geom import (
    DEMO_MUGS,
    HELDOUT_MUGS,
    align_mug,
    attachment_report,
    geometry_catalog,
    nominal_mug,
    opening_report,
    pilot_geometries,
    pose_delta,
)
from mugrack.part_relevance import (
    DEMO_POS,
    DEMO_QUAT,
    align_subset,
    extract_interactions,
    nominal_spec,
    sample_child_parts,
    sample_parent_parts,
    subset_name,
    subsets,
    transform_from_pose,
)
from mugrack.scene import build_scene_xml


class MugGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.child = sample_child_parts()
        cls.parent = sample_parent_parts(nominal_spec())
        cls.demo = transform_from_pose(DEMO_POS, DEMO_QUAT)
        cls.interactions = extract_interactions(cls.child, cls.parent, cls.demo)
        cls.nominal = nominal_mug()

    def test_nominal_scene_xml_has_no_mug_override_path(self):
        xml = build_scene_xml(DEMO_POS, DEMO_QUAT)
        self.assertIn('mug_upright.obj', xml)
        self.assertIn('rgba="0 0 0 0"', xml)
        self.assertNotIn('primitive', xml)

    def test_nominal_retarget_matches_experiment1(self):
        for subset in subsets():
            base = align_subset(self.child, self.interactions, subset, nominal_spec(), self.demo)
            alt = align_mug(self.nominal, self.nominal, self.interactions, subset, nominal_spec(), self.demo)
            self.assertEqual(base['status'], alt['status'])
            if base['transform'] is None:
                continue
            delta = pose_delta(base['transform'], alt['transform'])
            self.assertLess(delta['translation_m'], 1e-8)
            self.assertLess(delta['rotation_deg'], 1e-4)

    def test_pilots_split_handle_peg_and_cup_peg(self):
        handle = next(subset for subset in subsets() if subset_name(subset) == 'handle-peg')
        cup = next(subset for subset in subsets() if subset_name(subset) == 'cup-peg')
        for geom in pilot_geometries():
            self.assertTrue(attachment_report(geom)['attached'])
            self.assertTrue(opening_report(geom)['opening_valid'])
            first = align_mug(self.nominal, geom, self.interactions, handle, nominal_spec())
            second = align_mug(self.nominal, geom, self.interactions, cup, nominal_spec())
            delta = pose_delta(first['transform'], second['transform'])
            self.assertGreater(delta['translation_m'], 0.005)

    def test_heldout_does_not_include_demonstrations(self):
        self.assertTrue(set(DEMO_MUGS).isdisjoint(HELDOUT_MUGS))
        names = {geom.name for geom in geometry_catalog()}
        self.assertTrue(set(DEMO_MUGS).issubset(names))
        self.assertTrue(set(HELDOUT_MUGS).issubset(names))

    def test_large_cup_is_in_the_catalog_and_closes_the_opening(self):
        geom = next(item for item in geometry_catalog() if item.name == 'cup_radius_0.092')
        self.assertTrue(attachment_report(geom)['attached'])
        self.assertFalse(opening_report(geom)['opening_valid'])
        self.assertTrue(np.isfinite(geom.mass))


if __name__ == '__main__':
    unittest.main()
