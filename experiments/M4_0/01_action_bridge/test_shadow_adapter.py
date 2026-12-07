#!/usr/bin/env python3
"""Unit tests for the A4 shadow candidate adapter (no belief model required)."""
from __future__ import annotations

import unittest

import numpy as np

from shadow_adapter import BeliefResidualAdapter


class TestShadowAdapter(unittest.TestCase):
    def test_zero_when_inside_believed_clearance(self):
        a = BeliefResidualAdapter()
        c = a.candidate([0.01, 0.0, 0.0], {"mu_um": 500.0, "sigma_um": 10.0})
        self.assertEqual(c.candidate_delta, [0.0] * 6)
        self.assertEqual(c.candidate_step_um, 0.0)
        self.assertIn("INSIDE", c.reason)

    def test_direction_opposes_lateral_offset(self):
        a = BeliefResidualAdapter()
        c = a.candidate([10.0, 0.0, 0.0], {"mu_um": 50.0, "sigma_um": 10.0})
        self.assertLess(c.candidate_delta[0], 0.0)
        self.assertEqual(c.candidate_delta[1], 0.0)
        self.assertEqual(c.candidate_delta[2], 0.0)
        self.assertEqual(c.candidate_delta[3:], [0.0, 0.0, 0.0])
        self.assertGreater(c.candidate_step_um, 0.0)

    def test_confidence_reduces_step(self):
        a = BeliefResidualAdapter()
        hi = a.candidate([10.0, 0.0, 0.0], {"mu_um": 50.0, "sigma_um": 1.0})
        lo = a.candidate([10.0, 0.0, 0.0], {"mu_um": 50.0, "sigma_um": 200.0})
        self.assertGreater(hi.candidate_step_um, lo.candidate_step_um)

    def test_no_belief_is_safe_zero(self):
        a = BeliefResidualAdapter()
        c = a.candidate([10.0, 0.0, 0.0], None)
        self.assertEqual(c.candidate_delta, [0.0] * 6)
        self.assertEqual(c.reason, "NO_BELIEF")

    def test_nan_belief_is_safe_zero(self):
        a = BeliefResidualAdapter()
        c = a.candidate([10.0, 0.0, 0.0], {"mu_um": float("nan"), "sigma_um": 10.0})
        self.assertEqual(c.candidate_delta, [0.0] * 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
