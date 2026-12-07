#!/usr/bin/env python3
"""Pure-numpy unit tests for the external ActionBridge (no Isaac, no JAX, no model).

Run:  python -m unittest -v test_action_bridge.py
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from action_bridge import ActionBridge, BridgeError, DEFAULT_LIMITS

ROOT = Path(__file__).resolve().parents[3]
REAL_STEPS = (ROOT / "results/m3_13_vla_closed_loop/pi05_inference/closed_loop/"
              "pi05_closed_loop_main_steps.jsonl")
REAL_INFER = (ROOT / "results/m3_13_vla_closed_loop/pi05_inference/pi05_inference.json")


def synthetic_stats(path: Path):
    block = {"q01": [-1.0] * 6, "q99": [1.0] * 6,
             "mean": [0.0] * 6, "std": [1.0] * 6}
    path.write_text(json.dumps({"norm_stats": {"actions": block, "state": block}}),
                    encoding="utf-8")
    return path


def real_stats(path: Path) -> Path | None:
    if not REAL_INFER.exists():
        return None
    d = json.loads(REAL_INFER.read_text(encoding="utf-8"))
    block = d["decode_proof"]["action_stats"]
    path.write_text(json.dumps({"norm_stats": {"actions": block}}), encoding="utf-8")
    return path


class TestActionBridgeUnit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.stats = synthetic_stats(Path(self.tmp.name) / "norm_stats.json")
        self.bridge = ActionBridge(self.stats)

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_limits_are_workspace_units(self):
        self.assertTrue(np.array_equal(self.bridge.limits[0], -DEFAULT_LIMITS))
        self.assertTrue(np.array_equal(self.bridge.limits[1], DEFAULT_LIMITS))
        self.assertTrue(np.array_equal(self.bridge.limits, DEFAULT_LIMITS[None, :] * np.array([[-1.0], [1.0]])))
        self.assertEqual(self.bridge.limits.shape, (2, 6))

    def test_quantile_decode_formula_and_padding(self):
        raw = np.zeros((1, 15, 32), dtype=np.float32)
        raw[..., 6:] = 12345.0
        out = self.bridge.decode_model_output(raw)
        self.assertEqual(out.shape, (1, 15, 6))
        # y=0, q01=-1, q99=1 -> a = 0.5*(2+1e-6)-1 = 5e-7
        self.assertTrue(np.allclose(out, 5e-7, atol=1e-12))
        self.assertTrue(np.array_equal(raw[..., 6:], np.full((1, 15, 26), 12345.0)))

    def test_chunk_decode_does_not_mutate_input(self):
        raw = np.random.default_rng(0).normal(size=(1, 15, 32)).astype(np.float32)
        before = raw.copy()
        step = self.bridge.step_from_model(raw, row=0)
        self.assertEqual(len(step.base_action), 6)
        self.assertTrue(np.array_equal(raw, before))
        self.assertFalse(np.shares_memory(np.asarray(step.base_action), raw))

    def test_decoded_single_step_shapes(self):
        a = np.array([[0.1, -0.2, -0.9, 0.3, 0.4, -0.5]], dtype=np.float32)
        s1 = self.bridge.step_from_decoded(a)
        s2 = self.bridge.step_from_decoded(a[0])
        self.assertEqual(s1.final_action, s2.final_action)
        self.assertTrue(np.array_equal(np.asarray(s1.final_action, np.float32), a[0]))

    def test_delta_zero_is_bitwise_identical(self):
        base = np.array([1.33, -1.33, -0.99, 0.88, -0.39, 1.25], dtype=np.float32)
        s0 = self.bridge.step_from_decoded(base, delta=None)
        sz = self.bridge.step_from_decoded(base, delta=np.zeros(6))
        self.assertTrue(np.array_equal(np.asarray(s0.final_action, np.float32), base))
        self.assertTrue(np.array_equal(np.asarray(sz.final_action, np.float32), base))
        self.assertEqual(s0.clamp_count, 0)
        self.assertTrue(s0.base_inside_limits)

    def test_residual_injection_and_clamp_hits(self):
        base = np.array([0.5, -0.5, -0.9, 0.0, 0.0, 0.0], dtype=np.float32)
        delta = np.array([3.0, -3.0, 0.1, 0.2, 0.0, 0.0], dtype=np.float64)
        s = self.bridge.step_from_decoded(base, delta=delta)
        self.assertTrue(np.array_equal(np.asarray(s.pre_clamp_action),
                                       base.astype(np.float64) + delta))
        self.assertEqual(s.clamp_count, 2)
        self.assertEqual(s.clamp_hits, [True, True, False, False, False, False])
        self.assertEqual(s.final_action[0], 2.5)
        self.assertEqual(s.final_action[1], -2.5)
        self.assertAlmostEqual(s.final_action[2], -0.8, places=6)

    def test_residual_can_be_disabled_for_a_group(self):
        base = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
        delta = np.ones(6)
        on = self.bridge.step_from_decoded(base, delta=delta, residual_enabled=True)
        off = self.bridge.step_from_decoded(base, delta=delta, residual_enabled=False)
        self.assertFalse(np.array_equal(on.final_action, off.final_action))
        self.assertTrue(np.array_equal(np.asarray(off.final_action, np.float32), base))
        self.assertTrue(np.allclose(off.delta, 0.0))

    def test_process_chunk_shared_limits(self):
        raw = np.zeros((1, 15, 32), dtype=np.float32)
        delta = np.zeros((1, 15, 6), dtype=np.float32)
        delta[0, 3, 0] = 10.0
        out = self.bridge.process_chunk(raw, delta=delta)
        self.assertEqual(out["base_actions"].shape, (1, 15, 6))
        self.assertEqual(out["final_actions"].shape, (1, 15, 6))
        self.assertEqual(out["clamp_count"], 1)
        self.assertEqual(out["clamp_hits"][0, 3].tolist(),
                         [True, False, False, False, False, False])

    def test_bad_shapes_rejected(self):
        with self.assertRaises(BridgeError):
            self.bridge.step_from_decoded(np.zeros(5))
        with self.assertRaises(BridgeError):
            self.bridge.decode_model_output(np.zeros((1, 15, 31)))
        with self.assertRaises(BridgeError):
            self.bridge.step_from_decoded(np.zeros(6), delta=np.zeros(5))

    def test_group_a_b_share_bridge_but_only_b_injects(self):
        base = np.array([0.1, -0.2, -0.9, 0.3, 0.4, -0.5], dtype=np.float32)
        delta = np.array([0.25, 0.0, 0.0, 0.0, 0.0, 0.0])
        a = self.bridge.step_for_group("A", base, delta=delta)
        b = self.bridge.step_for_group("B", base, delta=delta)
        c = self.bridge.step_for_group("C", base, delta=delta)
        self.assertTrue(np.array_equal(np.asarray(a.final_action, np.float32), base))
        self.assertTrue(np.allclose(b.final_action, np.asarray(base, np.float64) + delta))
        self.assertTrue(np.array_equal(np.asarray(b.final_action), np.asarray(c.final_action)))
        self.assertEqual(a.limits, b.limits)
        self.assertEqual(b.limits, c.limits)

    def test_bridge_does_not_apply_ema(self):
        base = np.array([1.0, -1.0, -1.0, 0.0, 1.0, -1.0], dtype=np.float32)
        s = self.bridge.step_from_decoded(base)
        self.assertTrue(np.array_equal(np.asarray(s.final_action, np.float32), base))
        self.assertNotAlmostEqual(s.final_action[0], 0.2 * 1.0 + 0.8 * 0.0)


class TestActionBridgeOnRealA1Replay(unittest.TestCase):
    def test_real_32d_rows_decode_to_recorded_env_actions(self):
        if not REAL_STEPS.exists() or not REAL_INFER.exists():
            self.skipTest("M3.13 real replay not present")
        with tempfile.TemporaryDirectory() as td:
            stats = real_stats(Path(td) / "norm_stats.json")
            bridge = ActionBridge(stats)
            rows = [json.loads(x) for x in REAL_STEPS.read_text(encoding="utf-8").splitlines()
                    if x.strip()]
            diffs = []
            for r in rows:
                raw = np.asarray(r["model_action_first_32"], dtype=np.float32)[None, None, :]
                s = bridge.step_from_model(raw, row=0)
                diffs.append(float(np.max(np.abs(
                    np.asarray(s.base_action, np.float32)
                    - np.asarray(r["env_action_units_6"], np.float32)))))
            self.assertGreater(len(diffs), 0)
            self.assertLess(max(diffs), 1e-5, f"max abs diff {max(diffs)}")
            self.assertLess(max(max(abs(x) for x in r["env_action_units_6"]) for r in rows),
                            float(DEFAULT_LIMITS[0]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
