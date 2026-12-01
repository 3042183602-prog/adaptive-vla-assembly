#!/usr/bin/env python3
"""M3.12.1 - active-probe primitives: PRBS, EMA pre-compensation, deployable trigger, safety.

Control chain facts this module is built on (see docs/M3.12.1_ENGINEERING_AUDIT.md):
  * control rate 15 Hz, physics 120 Hz, decimation 8;
  * the environment low-passes the action with an EMA of alpha = 0.2 once per control step;
  * the action is a POSITION-TARGET increment (0.02 m/unit), never a force;
  * roll and pitch are overwritten every step, so only action[0..2] and yaw action[5] act.

Probe channel: action[0] only.  It is the single channel with real headroom (5% saturation against
64% on action[1] and 82.6% on action[2]) and real actuation.
"""
from __future__ import annotations

import numpy as np

EMA_ALPHA = 0.2
POS_THRESHOLD_M = 0.02
PROBE_CHANNEL = 0


def prbs(bits: int, seed: int) -> np.ndarray:
    """Maximal-length LFSR sequence as +-1, deterministic and reproducible."""
    state = seed if seed != 0 else 1
    mask = (1 << bits) - 1
    tap = {5: (5, 3), 6: (6, 5), 7: (7, 6), 8: (8, 6, 5, 4)}[bits]
    out = []
    for _ in range(mask):
        bit = 0
        for t in tap:
            bit ^= (state >> (t - 1)) & 1
        state = ((state << 1) | bit) & mask
        out.append(1.0 if (state & 1) else -1.0)
    return np.asarray(out[:mask], float)


class ProbeSequencer:
    """Deterministic PRBS probe on one action channel with EMA pre-compensation.

    The environment applies a_t = 0.2*(u_t + p_t) + 0.8*a_{t-1}.  Linearity gives the difference
    between the probe and the no-probe run as da_t = 0.2*p_t + 0.8*da_{t-1}.  To make the APPLIED
    residual equal a desired p_des we send p_t = (p_des_t - 0.8*p_des_{t-1}) / 0.2.  The probe
    therefore passes through the real control interface unchanged, and its bandwidth is no longer
    limited by the EMA corner of ~0.53 Hz.
    """

    def __init__(self, amplitude=0.006, bit_clock=3, n_bits=24, bits=6, seed=17, start=0):
        self.amplitude = float(amplitude)
        self.bit_clock = int(bit_clock)
        self.n_bits = int(n_bits)
        self.seq = prbs(bits, seed)
        self.start = int(start)
        self.length = self.bit_clock * self.n_bits
        self._prev_des = 0.0

    def desired(self, t):
        """Desired APPLIED residual at control step t (EMA-action units)."""
        if t < self.start or t >= self.start + self.length:
            return 0.0
        k = (t - self.start) // self.bit_clock
        return self.amplitude * self.seq[k % len(self.seq)]

    def command(self, t):
        """Commanded residual to add to the policy action (pre-compensated)."""
        des = self.desired(t)
        p = (des - (1.0 - EMA_ALPHA) * self._prev_des) / EMA_ALPHA
        self._prev_des = des
        return float(p)

    def reference_trajectory(self):
        """Desired applied residual for the whole probe, for audit and for the analysis."""
        return np.asarray([self.desired(self.start + k) for k in range(self.length)])


class ContactTrigger:
    """Deployable probing-window detector.

    Uses only the observer insertion depth (geometry, no privileged hole pose) and the tracking
    ratio |dp_real| / (0.02 * |a_ema|), which collapses when the peg meets resistance.
    """

    def __init__(self, depth_lo_mm=0.5, depth_hi_mm=20.0, track_ratio_max=0.55,
                 consecutive=3, min_step=6):
        self.depth_lo = depth_lo_mm
        self.depth_hi = depth_hi_mm
        self.track_max = track_ratio_max
        self.consecutive = consecutive
        self.min_step = min_step
        self.hits = 0
        self.fired = False
        self.fired_at = -1
        self.log = []

    def update(self, step, depth_mm, track_ratio):
        in_window = (self.depth_lo <= depth_mm <= self.depth_hi)
        stalled = np.isfinite(track_ratio) and track_ratio < self.track_max
        ok = bool(in_window and stalled and step >= self.min_step)
        self.hits = self.hits + 1 if ok else 0
        self.log.append((int(step), float(depth_mm), float(track_ratio), bool(ok)))
        if not self.fired and self.hits >= self.consecutive:
            self.fired = True
            self.fired_at = int(step)
        return self.fired


class SafetyMonitor:
    """Abort conditions.  Any abort immediately removes the probe and lets the frozen PPO continue."""

    def __init__(self, max_cmd=0.25, max_lateral_mm=8.0, max_depth_mm=1e9,
                 max_step_disp_mm=20.0, max_track_err_mm=1e9):
        self.max_cmd = max_cmd
        self.max_lateral_mm = max_lateral_mm
        self.max_depth_mm = max_depth_mm
        self.max_step_disp_mm = max_step_disp_mm
        self.max_track_err_mm = max_track_err_mm
        self.reason = None

    def check(self, cmd, lateral_mm, depth_mm, step_disp_mm, track_err_mm, finite=True):
        if self.reason is not None:
            return self.reason
        if not finite:
            self.reason = "non_finite_state"
        elif abs(cmd) > self.max_cmd:
            self.reason = "probe_command_bound"
        elif lateral_mm > self.max_lateral_mm:
            self.reason = "lateral_deviation_bound"
        elif depth_mm > self.max_depth_mm:
            self.reason = "insertion_bottomed"
        elif step_disp_mm > self.max_step_disp_mm:
            self.reason = "single_step_displacement_bound"
        elif track_err_mm > self.max_track_err_mm:
            self.reason = "tracking_error_bound"
        return self.reason


def tracking_ratio(dp_real_m, a_ema):
    """|realised displacement| / |commanded displacement| in the position channels."""
    cmd = POS_THRESHOLD_M * float(np.linalg.norm(a_ema[0:3]))
    if cmd < 1e-9:
        return float("nan")
    return float(dp_real_m / cmd)
