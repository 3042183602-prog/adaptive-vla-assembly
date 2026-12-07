#!/usr/bin/env python3
"""Unit tests for the G11 rotation math and condition grid."""
from __future__ import annotations

import math
import unittest

import numpy as np

from run_g11 import conditions, quat_to_matrix, rot_log


def quat_axis_angle(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    s = math.sin(angle / 2.0)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle / 2.0)])


class RotMathTests(unittest.TestCase):
    def test_identity(self):
        np.testing.assert_allclose(quat_to_matrix([0, 0, 0, 1]), np.eye(3), atol=1e-12)
        np.testing.assert_allclose(rot_log(np.eye(3)), np.zeros(3), atol=1e-12)

    def test_roll_pi(self):
        R = quat_to_matrix([1, 0, 0, 0])
        np.testing.assert_allclose(R, np.diag([1.0, -1.0, -1.0]), atol=1e-12)

    def test_log_exact_axis(self):
        R = quat_to_matrix(quat_axis_angle([0, 0, 1], 0.3))
        np.testing.assert_allclose(rot_log(R), [0, 0, 0.3], atol=1e-12)

    def test_ref_transpose_log(self):
        R0 = quat_to_matrix(quat_axis_angle([0, 0, 1], 0.2))
        R1 = quat_to_matrix(quat_axis_angle([0, 0, 1], 0.5))
        np.testing.assert_allclose(rot_log(R0.T @ R1), [0, 0, 0.3], atol=1e-12)

    def test_condition_count(self):
        c = conditions()
        self.assertEqual(len(c), 1 + 6 * 2 * 2)
        self.assertEqual(c[0]["condition_id"], "baseline")


if __name__ == "__main__":
    unittest.main()
