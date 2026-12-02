#!/usr/bin/env python3
"""M3.12.2 - figures, all generated from the measured result files (nothing is hand-drawn)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import freq_lib as FL  # noqa: E402

OUT = ROOT / "data" / "m3_12_2"
OUTS = ("disp_x", "disp_y", "disp_z", "wr_x", "wr_y", "wr_z", "yaw")
COL = {"disp_x": "C0", "disp_y": "C0", "disp_z": "C3", "wr_x": "C1", "wr_y": "C1",
       "wr_z": "C4", "yaw": "C2"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    a = ap.parse_args()
    plots = OUT / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    R = json.loads((OUT / "results" / ("freq_response_%s.json" % a.stage)).read_text())
    idx = json.loads((OUT / "results" / ("freq_dataset_index_%s.json" % a.stage)).read_text())
    # the power analysis is computed on the pilot (the formal run only consumes its answer)
    pw_path = OUT / "results" / ("power_analysis_%s.json" % a.stage)
    if not pw_path.is_file():
        pw_path = OUT / "results" / "power_analysis_pilot.json"
    P = json.loads(pw_path.read_text()) if pw_path.is_file() else None
    I = json.loads((OUT / "results" / ("identifiability_%s.json" % a.stage)).read_text()) \
        if (OUT / "results" / ("identifiability_%s.json" % a.stage)).is_file() else None
    man = json.loads((OUT / "raw" / ("manifest_%s.json" % a.stage)).read_text())
    segs = [tuple(s) for s in man["segments"]]
    start = int(man["probe_start"])

    # ---- fig1: the probe as designed and as applied -------------------------------------------
    Ap = np.load(OUT / "raw" / a.stage / man["pairs"][0]["probe"]["tag"] / "arrays.npz")
    Ab = np.load(OUT / "raw" / a.stage / man["pairs"][0]["baseline"]["tag"] / "arrays.npz")
    ch = int(man["probe_channel"])
    t = np.arange(start, start + sum(n for _f, n in segs))
    d = (Ap["action_ema"][:, ch].astype(np.float64) - Ab["action_ema"][:, ch].astype(np.float64))[t]
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax[0].plot(t, Ap["probe_desired"][t], "k--", lw=0.8, label="designed applied residual")
    ax[0].plot(t, d, "C0", lw=1.2, alpha=0.8, label="measured residual (probe - baseline)")
    s = start
    for i, (f, n) in enumerate(segs):
        ax[0].axvspan(s, s + n, color="C%d" % (i % 10), alpha=0.08)
        ax[0].text(s + n / 2, np.max(Ap["probe_desired"][t]) * 1.15, "%.3f Hz" % f,
                   ha="center", fontsize=8)
        s += n
    ax[0].set_ylabel("EMA action units")
    ax[0].set_title("M3.12.2 stepped-sine probe: design vs realised (first formal pair)")
    ax[0].legend(fontsize=8)
    from scipy.signal import welch
    for sig, lab, c in ((Ap["probe_desired"][t], "designed probe", "k"),
                        (Ab["ppo_action"][t, ch], "policy action (no probe)", "C3")):
        f_, p_ = welch(sig - np.mean(sig), fs=FL.FS, nperseg=48, detrend="constant")
        m = f_ > 0
        ax[1].semilogy(f_[m], p_[m] / p_[m].sum(), color=c, label=lab)
    for f, _n in segs:
        ax[1].axvline(f, color="C0", ls=":", lw=0.8)
    ax[1].set_xlabel("Hz"); ax[1].set_ylabel("normalised PSD")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(plots / "fig1_probe_design_vs_realised.png", dpi=130)
    plt.close(fig)

    # ---- fig2: gain vs frequency, probe vs noise floor ----------------------------------------
    for lab, outs in (("lateral_displacement", ("disp_x", "disp_y")),
                      ("pd_wrench", ("wr_x", "wr_y", "wr_z")),
                      ("all_outputs", OUTS)):
        fig, ax = plt.subplots(figsize=(8, 5))
        for k in outs:
            fs, gp, gb, lo, hi = [], [], [], [], []
            for i in range(len(segs)):
                e = R["per_segment"]["seg%d" % i]["outputs"][k]
                fs.append(R["segments"][i]["f_hz"])
                gp.append(e["gain_probe"]["median"])
                gb.append(e["gain_base"]["median"])
                lo.append(e["gain_probe"]["ci"][0])
                hi.append(e["gain_probe"]["ci"][1])
            o = np.argsort(fs)
            fs = np.array(fs)[o]
            gp = np.maximum(np.array(gp)[o], 1e-30)
            lo = np.maximum(np.minimum(np.array(lo)[o], gp), 1e-30)
            hi = np.maximum(np.array(hi)[o], gp)
            ax.plot(fs, gp, "o-", color=COL[k], label="%s probe" % k)
            ax.plot(fs, np.array(gb)[o], "s--", color=COL[k], alpha=0.45,
                    label="%s noise floor" % k)
            ax.errorbar(fs, gp, yerr=[gp - lo, hi - gp], fmt="none", color=COL[k], alpha=0.5)
        ax.set_yscale("log"); ax.set_xlabel("frequency [Hz]")
        ax.set_ylabel("|Y(f)| response amplitude (output units)")
        ax.set_title("M3.12.2 response amplitude vs the independent no-probe noise floor (%s)"
                     % lab)
        ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(plots / ("fig2_gain_%s.png" % lab), dpi=130)
        plt.close(fig)

    # ---- fig3: coherence and cycle-to-cycle repeatability ------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k in OUTS:
        fs, co, cv = [], [], []
        for i in range(len(segs)):
            e = R["per_segment"]["seg%d" % i]["outputs"][k]
            fs.append(R["segments"][i]["f_hz"]); co.append(e["coh_probe"]["median"])
            cv.append(e["cycle_gain_cv"]["median"])
        o = np.argsort(fs)
        ax[0].plot(np.array(fs)[o], np.array(co)[o], "o-", color=COL[k], label=k)
        ax[1].plot(np.array(fs)[o], np.array(cv)[o], "o-", color=COL[k], label=k)
    ax[0].axhline(0.5, color="k", ls=":", lw=0.8); ax[0].set_ylabel("coherence")
    ax[1].axhline(0.5, color="k", ls=":", lw=0.8); ax[1].set_ylabel("per-cycle gain CV")
    for x in ax:
        x.set_xlabel("frequency [Hz]"); x.legend(fontsize=6, ncol=2)
    fig.suptitle("M3.12.2 repeatability of the measured response")
    fig.tight_layout(); fig.savefig(plots / "fig3_coherence_repeatability.png", dpi=130)
    plt.close(fig)

    # ---- fig4: entry vs seated at the repeated frequency -------------------------------------
    key = [k for k in R if k.startswith("entry_vs_seated")][0]
    fig, ax = plt.subplots(figsize=(7, 4))
    ks = [k for k in OUTS if k in R[key]]
    x = np.arange(len(ks))
    a1 = [R[key][k]["gain_entry"]["median"] for k in ks]
    a2 = [R[key][k]["gain_seated"]["median"] for k in ks]
    ax.bar(x - 0.2, a1, 0.4, label="entry segment", color="C3")
    ax.bar(x + 0.2, a2, 0.4, label="seated segment", color="C0")
    ax.set_xticks(x); ax.set_xticklabels(ks, rotation=40, ha="right")
    ax.set_yscale("log"); ax.set_ylabel("differential |Y|")
    ax.set_title("M3.12.2 same frequency, bore entry vs seated (%s)" % key.replace("_", " "))
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(plots / "fig4_entry_vs_seated.png", dpi=130)
    plt.close(fig)

    if I:
        # ---- fig5: identifiability ladder ----------------------------------------------------
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        for j, direction in enumerate(("A_to_B", "B_to_A")):
            if direction not in I["methods"] or "skipped" in I["methods"][direction]:
                continue
            d = I["methods"][direction]
            names = [k for k in d if isinstance(d[k], dict) and "rmse2_deg" in d[k]]
            vals = [d[k]["rmse2_deg"] for k in names]
            cis = []
            for k in names:
                b = d[k].get("bootstrap")
                cis.append((vals[names.index(k)] - (b["mean_delta"] * -1 if b else 0),))
            o = np.argsort(vals)
            ax[j].barh(range(len(names)), [vals[i] for i in o],
                       color=["C3" if names[i] == "A_persist" else
                              ("C0" if names[i] == "BC_probe" else "C7") for i in o])
            ax[j].set_yticks(range(len(names)))
            ax[j].set_yticklabels([names[i] for i in o], fontsize=7)
            ax[j].set_xlabel("2-D RMSE of the bore angle [deg]")
            ax[j].set_title(direction)
        fig.suptitle("M3.12.2 identifiability ladder (lower is better)")
        fig.tight_layout(); fig.savefig(plots / "fig5_identifiability.png", dpi=130)
        plt.close(fig)
        # ---- fig6: shuffle-permutation null --------------------------------------------------
        fig, ax = plt.subplots(figsize=(8, 4))
        for j, direction in enumerate(("A_to_B", "B_to_A")):
            m = I["methods"].get(direction, {})
            if "BC_probe_shuffled" not in m:
                continue
            s = m["BC_probe_shuffled"]
            ax.bar(j, 100 * s["real_rel"], color="C0", label="real" if j == 0 else None)
            ax.plot([j, j], [100 * s["rel_mean"], 100 * s["rel_p95"]], "k-", lw=2,
                    label="shuffle mean..p95" if j == 0 else None)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["A_to_B", "B_to_A"])
        ax.set_ylabel("relative RMSE improvement [%]")
        ax.set_title("M3.12.2 real vs shuffled response features")
        ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(plots / "fig6_shuffle_control.png", dpi=130)
        plt.close(fig)

    # ---- fig7: response direction vs bore tilt azimuth ---------------------------------------
    rows = [r for r in idx["pairs"] if "theta_gt" in r]
    az = np.array([np.degrees(np.arctan2(r["theta_gt"][1], r["theta_gt"][0])) for r in rows])
    d0 = np.array([r.get("seg4_P_lat_dir", np.nan) for r in rows], float)
    d1 = np.array([r.get("seg0_P_lat_dir", np.nan) for r in rows], float)
    fy = np.array([r["seg4_f_hz"] for r in rows]) if rows else np.array([])
    fig = plt.figure(figsize=(9, 4))
    ax = fig.add_subplot(1, 2, 1, projection="polar")
    m = np.isfinite(d0)
    ax.scatter(np.radians(az[m]), d0[m], s=12, c="C0")
    ax.set_title("seated: response direction vs bore tilt azimuth", fontsize=8)
    ax = fig.add_subplot(1, 2, 2)
    ax.scatter(az, d1, s=12, c="C3")
    ax.set_xlabel("bore tilt azimuth [deg]"); ax.set_ylabel("response direction [deg mod 180]")
    ax.set_title("entry segment", fontsize=8)
    fig.suptitle("M3.12.2 lateral response direction against the environment (%s)" %
                 (("%g Hz" % fy[0]) if len(fy) else ""))
    fig.tight_layout(); fig.savefig(plots / "fig7_direction_vs_tilt.png", dpi=130)
    plt.close(fig)

    if P:
        fig, ax = plt.subplots(figsize=(8, 4))
        ks = [k for k in P["routes"]]
        ax.barh(range(len(ks)), [P["routes"][k]["n_required"] for k in ks], color="C0")
        ax.set_yticks(range(len(ks))); ax.set_yticklabels(ks, fontsize=8)
        ax.axvline(P["n_pilot_pairs"], color="C3", ls="--", label="pilot n=%d" % P["n_pilot_pairs"])
        if "feasible_pairs" in P:
            ax.axvline(P["feasible_pairs"], color="C2", ls="--",
                       label="feasible n=%d" % P["feasible_pairs"])
        ax.set_xscale("log"); ax.set_xlabel("pairs required for 80% power")
        ax.set_title("M3.12.2 power analysis (p=%d features)" % P["p_features"])
        ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(plots / "fig8_power.png", dpi=130)
        plt.close(fig)
    print("WROTE figures to", plots)


if __name__ == "__main__":
    main()
