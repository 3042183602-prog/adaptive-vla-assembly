#!/usr/bin/env python3
"""M3.12.2 - stepped-sine active probe and frequency-domain response estimation.

WHY THIS DESIGN (all numbers measured, see docs/M3.12.2_CONTROL_AUDIT.md and
data/m3_12_2/results/{control_audit,phase_structure}.json):

  * control rate 15 Hz -> the only exactly-integer-cycle frequencies in a 24-step segment are
    multiples of 15/24 = 0.625 Hz.  24-step segments at 1.875 / 2.5 / 3.75 / 5.0 Hz give 3 / 4 / 6 /
    8 cycles per segment, so a single-bin least-squares projection over the segment is unbiased and
    a smooth task drift and any constant offset are orthogonal to it (and are removed explicitly by
    two nuisance regressors).
  * the frozen PPO inserts the peg to 24.8 mm (the bore is 25 mm deep) and then holds it
    quasi-statically: measured |d tip| = 0.013 mm/step (p75 0.036) from step ~35 to the end, with
    "in contact AND slow" for a median of 119.5 steps (p10 102).  The probe therefore runs in the
    seated phase, which is the only regime in which the task itself is not sweeping the end
    effector through the observable.
  * a lateral probe EXCITES THE CONTACT, not the task: the radial clearance is 0.057 mm, so an
    applied amplitude of 0.006 EMA units = 0.12 mm of commanded target motion is already twice the
    clearance and the bore wall blocks it.  The blockage is what makes the response a measurement of
    the environment rather than of the free-space arm dynamics.
  * the arm's kinematic response is low pass (kp = 100 N/m against the arm inertia, ~1.4 Hz corner)
    whereas the controller's PD wrench responds up to the control rate.  Both are recorded, the
    wrench is the wideband observable.
  * the action reaching the environment is clamp(a_ppo + probe, -1, 1), so the realised input is
    estimated from the post-EMA applied action and never from the design; the input loss is reported.

The probe is a deterministic function of the step index only: it has no knowledge of the environment
and is bit-identical across episodes, which is what makes the matched baseline/probe pairs valid.
"""
from __future__ import annotations

import math

import numpy as np

EMA_ALPHA = 0.2
POS_THRESHOLD_M = 0.02
FS = 15.0
# (frequency_hz, steps) - 24 steps each, integer cycles, segment 1 and segment 5 at the same
# frequency on purpose: segment 1 spans the bore entry (the rim contact) and segment 5 the fully
# seated state, so the pair separates the task-driven response from the environment-driven one.
# The band is 2.5-5.0 Hz ON PURPOSE: measured on the 96 formal M3.12.1 episodes, the policy's own
# action in the seated phase has 34% of its energy at 0.31 Hz, 13.6% at 0.63, 10.7% at 0.94, 13.2% at
# 1.25, 10.5% at 1.56, 4.3% at 1.88 and then falls to 1.5% at 2.5 Hz and 0.4% at 5.0 Hz
# (data/m3_12_2/results/channel_headroom.json).  Probing below 2.2 Hz would put the probe inside the
# policy's own limit cycle.  Every frequency is 15*m/24 so a 24-step segment holds exactly m cycles.
SEGMENTS = ((2.5, 24), (3.125, 24), (3.75, 24), (5.0, 24), (2.5, 24))
PROBE_START = 14          # fixed; step 14 is inside the measured bore-entry window (median 23,
                          # p10 17.5 for the first contact-and-slow step, entry at ~10-15)
AMPLITUDE = 0.010         # applied EMA units -> 0.20 mm of commanded target motion.  Measured: the
                          # fraction of steps whose clamp bites is 14.2% and is INDEPENDENT of the
                          # amplitude in 0.002-0.02 (the clamp bites only where |a_ppo| >= 0.98), so
                          # amplitude buys response without costing input fidelity.
PROBE_CHANNEL = 0         # world x, the channel with the smallest measured clip loss
PROBE_LEN = int(sum(n for _f, n in SEGMENTS))


class SteppedSine:
    """Deterministic stepped-sine with EMA pre-compensation on one action channel.

    The environment applies a_t = 0.2*(u_t + p_t) + 0.8*a_{t-1} per control step, so linearity gives
    the probe-vs-baseline difference da_t = 0.2*p_t + 0.8*da_{t-1}.  Sending
    p_t = (p_des_t - 0.8*p_des_{t-1}) / 0.2 makes the APPLIED residual equal p_des exactly, which is
    what lets the probe keep its designed spectral content instead of being low-passed by the EMA.
    """

    def __init__(self, amplitude=AMPLITUDE, start=PROBE_START, channel=PROBE_CHANNEL,
                 segments=SEGMENTS, fs=FS, ema_alpha=EMA_ALPHA):
        self.amplitude = float(amplitude)
        self.start = int(start)
        self.channel = int(channel)
        self.segments = tuple(segments)
        self.fs = float(fs)
        self.alpha = float(ema_alpha)
        self.length = int(sum(n for _f, n in self.segments))
        self._prev_des = 0.0

    def segment_of(self, t):
        """(index, frequency, offset within segment, length) for control step t, or None."""
        if t < self.start or t >= self.start + self.length:
            return None
        k = t - self.start
        acc = 0
        for i, (f, n) in enumerate(self.segments):
            if k < acc + n:
                return i, float(f), int(k - acc), int(n)
            acc += n
        return None

    def desired(self, t):
        """Desired APPLIED residual (EMA units) at control step t."""
        s = self.segment_of(t)
        if s is None:
            return 0.0
        _i, f, off, _n = s
        return self.amplitude * math.sin(2.0 * math.pi * f * off / self.fs)

    def command(self, t):
        """Commanded residual to add to the policy action (EMA pre-compensated)."""
        des = self.desired(t)
        p = (des - (1.0 - self.alpha) * self._prev_des) / self.alpha
        self._prev_des = des
        return float(p)

    def reset(self):
        self._prev_des = 0.0

    def reference(self):
        """Desired applied residual over the whole probe, for the audit."""
        return np.asarray([self.desired(self.start + k) for k in range(self.length)])

    def design_table(self):
        return [{"segment": i, "f_hz": float(f), "steps": int(n),
                 "cycles": float(f * n / self.fs)} for i, (f, n) in enumerate(self.segments)]


# --------------------------------------------------------------------- estimation
def _basis(n, f, fs, drift=True):
    t = np.arange(n) / float(fs)
    cols = [np.sin(2.0 * math.pi * f * t), np.cos(2.0 * math.pi * f * t)]
    if drift:
        cols += [np.ones(n), t / max(1.0, t[-1] if n > 1 else 1.0)]
    return np.stack(cols, 1)


def harmonic(x, f, fs=FS, drift=True):
    """Complex amplitude (a - i b) of the first harmonic of x at f, with offset+drift nuisance."""
    x = np.asarray(x, float).reshape(-1)
    if len(x) < 6:
        return np.nan
    B = _basis(len(x), f, fs, drift)
    beta, *_ = np.linalg.lstsq(B, x, rcond=None)
    return complex(beta[0], -beta[1])


def cycle_harmonics(x, f, fs=FS, need=None):
    """Per-cycle harmonics (one value per full cycle), used for coherence and repeatability."""
    x = np.asarray(x, float).reshape(-1)
    spc = int(round(fs / float(f)))
    n = len(x) // spc
    if n < 2:
        return np.zeros(0, complex)
    t = np.arange(spc) / float(fs)
    B = np.stack([np.sin(2 * math.pi * f * t), np.cos(2 * math.pi * f * t)], 1)
    out = []
    for k in range(n):
        seg = x[k * spc:(k + 1) * spc]
        beta, *_ = np.linalg.lstsq(B, seg, rcond=None)
        out.append(complex(beta[0], -beta[1]))
    return np.asarray(out)


def coherence(u_c, y_c):
    """Magnitude-squared coherence from per-cycle complex amplitudes."""
    if len(u_c) < 2 or len(y_c) < 2:
        return float("nan")
    n = min(len(u_c), len(y_c))
    u, y = u_c[:n], y_c[:n]
    suu = float(np.mean(np.abs(u) ** 2))
    syy = float(np.mean(np.abs(y) ** 2))
    suy = float(np.mean(u * np.conj(y)))
    if suu <= 0 or syy <= 0:
        return float("nan")
    return float(np.abs(suy) ** 2 / (suu * syy))


def response(y, u, f, fs=FS, skip_first_cycle=True, drift=True):
    """Gain, phase, coherence and repeatability of y with respect to u at frequency f."""
    y = np.asarray(y, float)
    u = np.asarray(u, float)
    if y.ndim > 1:
        raise ValueError("pass one output channel at a time")
    spc = int(round(fs / float(f)))
    n_full = len(y) // spc
    # skip a cycle only when at least 4 cycles are available, so short segments keep their cycles
    sl = slice(spc, None) if (skip_first_cycle and n_full >= 4) else slice(None)
    Y = harmonic(y[sl], f, fs, drift)
    U = harmonic(u[sl], f, fs, drift)
    h_cycles = []
    uc = cycle_harmonics(u, f, fs)
    yc = cycle_harmonics(y, f, fs)
    if skip_first_cycle and len(uc) > 3:
        uc, yc = uc[1:], yc[1:]
    n = min(len(uc), len(yc))
    for k in range(n):
        if abs(uc[k]) > 1e-9:
            h_cycles.append(yc[k] / uc[k])
    H = Y / U if abs(U) > 1e-12 else complex(np.nan, np.nan)
    hc = np.asarray(h_cycles, complex)
    out = {"f_hz": float(f), "H_real": float(np.real(H)), "H_imag": float(np.imag(H)),
           "gain": float(np.abs(H)), "phase_deg": float(np.degrees(np.angle(H))),
           "coh": coherence(uc, yc), "n_cycles": int(n),
           "U_gain": float(np.abs(U)), "Y_gain": float(np.abs(Y))}
    if len(hc) >= 2:
        g = np.abs(hc)
        ph = np.angle(hc)
        out["cycle_gain_mean"] = float(g.mean())
        out["cycle_gain_cv"] = float(g.std() / (g.mean() + 1e-30))
        out["cycle_phase_std_deg"] = float(np.degrees(np.sqrt(-2.0 * np.log(
            np.abs(np.mean(np.exp(1j * ph))) + 1e-30))))
        out["cycle_phase_std_deg_direct"] = float(np.degrees(np.std(ph)))
    else:
        out["cycle_gain_mean"] = float("nan")
        out["cycle_gain_cv"] = float("nan")
        out["cycle_phase_std_deg"] = float("nan")
        out["cycle_phase_std_deg_direct"] = float("nan")
    return out


def spectrum_preserving_surrogate(x, rng):
    """Same power spectrum, randomised phases: keeps the spectral content, destroys the
    input-output correspondence.  This is the control the brief asks for explicitly."""
    x = np.asarray(x, float)
    n = len(x)
    X = np.fft.rfft(x - x.mean())
    ph = rng.uniform(0.0, 2.0 * math.pi, len(X))
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    Xs = np.abs(X) * np.exp(1j * ph)
    return np.fft.irfft(Xs, n=n) + x.mean()


def circular_shift(x, k):
    return np.roll(np.asarray(x, float), int(k))
