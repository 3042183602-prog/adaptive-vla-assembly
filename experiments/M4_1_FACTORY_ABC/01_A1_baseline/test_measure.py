#!/usr/bin/env python3
"""Pure-python tests for the corrected measurement and the five-stage rule."""
from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import numpy as np

from measure import euler_xyz_from_quat, measure, quat_angle_deg, quat_from_euler_xyz
from stage import episode_summary


class Raw:
    fixed_pos = np.array([[0.6, 0.0, 0.06105]])
    fixed_quat = np.array([[0.0, 0.0, 0.0, 1.0]])
    held_pos = np.array([[0.6, 0.0, 0.08605]])
    held_quat = np.array([[0.0, 0.0, 0.0, 1.0]])
    fingertip_midpoint_pos = np.array([[0.6, 0.0, 0.11835]])
    fingertip_midpoint_quat = np.array([[1.0, 0.0, 0.0, 0.0]])
    joint_pos = np.zeros((1, 9))
    joint_vel = np.zeros((1, 9))
    actions = np.zeros((1, 6))
    cfg_task = SimpleNamespace(fixed_asset_cfg=SimpleNamespace(height=0.025),
                               success_threshold=0.04)

    class _Robot:
        data = SimpleNamespace(joint_pos_limits=np.array([[[-2.0, 2.0]] * 7]))

    _robot = _Robot()


class MeasureTests(unittest.TestCase):
    def test_quat_roundtrip_xyzw(self):
        q = quat_from_euler_xyz(0.1, -0.2, 0.3)
        self.assertAlmostEqual(q[0], 0.06407, places=4)  # qx
        r, p, y = euler_xyz_from_quat(q)
        self.assertAlmostEqual(r, 0.1, places=6)
        self.assertAlmostEqual(p, -0.2, places=6)
        self.assertAlmostEqual(y, 0.3, places=6)

    def test_roll_pi_is_not_identity(self):
        q = quat_from_euler_xyz(math.pi, 0.0, 0.0)
        self.assertAlmostEqual(quat_angle_deg(q, [0.0, 0.0, 0.0, 1.0]), 180.0, places=4)

    def test_depth_is_held_pos_not_fingertip(self):
        m = measure(Raw())
        self.assertAlmostEqual(m["depth_mm"], 0.0, places=3)
        self.assertAlmostEqual(m["depth_fingertip_mm_legacy"], -32.30, places=2)
        self.assertAlmostEqual(m["lateral_mm"], 0.0, places=6)

    def test_official_success_recompute(self):
        r = Raw()
        r2 = Raw()
        r2.held_pos = np.array([[0.6, 0.0, 0.06155]])  # 0.5 mm above the floor target
        m = measure(r2)
        self.assertTrue(m["success_recomputed"])
        r3 = Raw()
        r3.held_pos = np.array([[0.6010, 0.0, 0.06155]])  # 1 mm lateral: still xy<2.5 mm
        self.assertTrue(measure(r3)["success_recomputed"])
        r4 = Raw()
        r4.held_pos = np.array([[0.6030, 0.0, 0.06155]])  # 3 mm lateral: fail
        self.assertFalse(measure(r4)["success_recomputed"])


def state(depth, lateral, force=0.0):
    return {"depth_mm": depth, "lateral_mm": lateral, "tilt_deg": 0.2,
            "contact_force_n": force, "in_contact": force > 0.2,
            "success_recomputed": False, "joint_limit_margin_rad": 0.5,
            "fingertip_pos": [0.0, 0.0, 0.0], "fingertip_quat": [0, 0, 0, 1]}


def row(k, before, after, success=False):
    return {"k": k, "state_before": before, "state_after": after, "reward": 0.0,
            "success_before": success, "success_after": success,
            "tracking": {"e_x_mm": 1.0, "e_R_deg": 0.1, "tracking_ratio": 0.5,
                         "yaw_error_deg": 0.1},
            "target": {"env_pos_clip_count": 0},
            "action": {"ema_lag_norm": 0.1, "base_exceeds_unit_box": False,
                       "bridge_would_clamp": False, "final_equals_base": True}}


class StageTests(unittest.TestCase):
    def summary(self, rows, success=False):
        return episode_summary({"rows": rows, "success": success, "episode_id": 0,
                                "seed": 1, "max_steps": len(rows), "wall_seconds": 1.0},
                               1.0 / 15.0)

    def test_approach(self):
        s = self.summary([row(0, state(-20, 15), state(-18, 15))])
        self.assertEqual(s["failure_stage"], "Approach")

    def test_alignment(self):
        s = self.summary([row(0, state(-12, 18), state(20, 18, 3.0)),
                          row(1, state(20, 18, 3.0), state(25, 18, 3.0))])
        self.assertEqual(s["failure_stage"], "Alignment")

    def test_first_contact_mouth(self):
        s = self.summary([row(0, state(-5, 1.9), state(0.1, 1.9, 3.0)),
                          row(1, state(0.1, 1.9, 3.0), state(0.0, 7.0, 0.0))])
        self.assertEqual(s["failure_stage"], "First Contact")

    def test_insertion(self):
        s = self.summary([row(0, state(-5, 0.5), state(0.5, 0.5, 1.0)),
                          row(1, state(0.5, 0.5, 1.0), state(13.0, 0.5, 2.0))])
        self.assertEqual(s["failure_stage"], "Insertion")

    def test_success_overrides_stage(self):
        s = self.summary([row(0, state(-5, 0.5), state(0.5, 0.5, 1.0)),
                          row(1, state(0.5, 0.5, 1.0), state(24.5, 0.5, 2.0), success=True)],
                         success=True)
        self.assertIsNone(s["failure_stage"])
        self.assertTrue(s["success"])


if __name__ == "__main__":
    unittest.main()
