#!/usr/bin/env python3
"""M3.12.0-F - all figures, drawn only from files the other scripts wrote."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freq_lib as F

OUT = F.OUT


def j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    pl = OUT / "plots"; pl.mkdir(parents=True, exist_ok=True)
    R = OUT / "results"
    eps = F.load_episodes()
    acf = j(R / "autocorrelation.json")
    psd = j(R / "psd.json")
    coh = j(R / "coherence.json")
    fr = j(R / "frequency_response.json")
    ident = j(R / "identifiability.json")
    q = j(OUT / "signal_quality.json")

    # 1 raw vs detrended vs diff
    fig, axes = plt.subplots(2, 2, figsize=(9, 5))
    e = eps[0]
    for ax, ch in zip(axes.ravel(), ("insertion_depth_mm", "axis_x_deg", "ee_z_mm", "lateral_x_mm")):
        x = F.channel(e, ch)[0]
        ax.plot(x, lw=1, label="raw")
        ax.plot(F.apply_repr(x, "detrend_linear"), lw=1, label="detrended")
        ax.set_title(ch, fontsize=8); ax.legend(fontsize=6)
        ax.set_xlabel("sample (15 Hz)", fontsize=7)
    fig.suptitle("raw vs detrended response (episode %d)" % e["episode_id"], fontsize=9)
    fig.tight_layout(); fig.savefig(pl / "fig1_raw_vs_detrended.png", dpi=140); plt.close(fig)

    # 2 autocorrelation curves
    fig, ax = plt.subplots(figsize=(7, 4))
    for ch in ("insertion_depth_mm", "axis_x_deg", "ee_z_mm"):
        ax.plot(acf["per_channel"][ch]["raw"]["acf_mean"], label="%s raw" % ch, lw=1.3)
        ax.plot(acf["per_channel"][ch]["diff1"]["acf_mean"], ls="--",
                label="%s diff" % ch, lw=1.1)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xlabel("lag (samples, 66.7 ms)"); ax.set_ylabel("autocorrelation")
    ax.set_title("autocorrelation: raw vs first difference (mean over 120 episodes)")
    ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(pl / "fig2_autocorrelation.png", dpi=140); plt.close(fig)

    # 3 PSD of the outputs and the inputs
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ch in F.OUTPUT_CHANNELS:
        d = psd["per_phase"]["insert"][ch]
        if d["f_hz"]:
            axes[0].semilogy(d["f_hz"][1:], np.maximum(d["mean"][1:], 1e-12), lw=1.2, label=ch)
    axes[0].set_xlabel("Hz"); axes[0].set_ylabel("PSD"); axes[0].legend(fontsize=5)
    axes[0].set_title("response PSD (insert phase)")
    for nm, v in psd["inputs"]["per_channel"].items():
        axes[1].semilogy(psd["inputs"]["f_hz"][1:], np.maximum(v["mean"][1:], 1e-12), lw=1.2,
                         label=nm)
    axes[1].set_xlabel("Hz"); axes[1].set_title("action PSD"); axes[1].legend(fontsize=6)
    for ax in axes:
        for lo, hi in F.BANDS:
            ax.axvspan(lo, hi, alpha=0.06, color="k" if lo == F.BANDS[0][0] else "r")
    fig.tight_layout(); fig.savefig(pl / "fig3_psd.png", dpi=140); plt.close(fig)

    # 4 PSD by tilt band (episode-level dispersion)
    fig, ax = plt.subplots(figsize=(7, 4))
    ch = "ee_z_mm"
    bands = sorted({r["band"] for r in j(OUT / "spectral_features" / "features.json")})
    P = np.load(R / "psd_per_episode.npz")
    for b in (0, 3, 6, 9, 11):
        rows = [P["%d|insert|%s|psd" % (e["episode_id"], ch)] for e in eps if e["band"] == b]
        if not rows:
            continue
        A = np.asarray(rows)
        ax.semilogy(P["%d|insert|%s|psd_f" % (eps[0]["episode_id"], ch)][1:],
                    np.maximum(A.mean(0)[1:], 1e-12), lw=1.3, label="band %d" % b)
    ax.set_xlabel("Hz"); ax.set_ylabel("PSD"); ax.set_title("response PSD by tilt band (%s)" % ch)
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(pl / "fig4_psd_by_band.png", dpi=140); plt.close(fig)

    # 5 cross spectrum
    fig, ax = plt.subplots(figsize=(7, 4))
    for k in ("pos_z->ee_z_mm", "pos_y->ee_y_mm", "pos_x->ee_x_mm"):
        if k in fr["pairs"]:
            pass
    cs = j(R / "cross_spectrum.json")
    for k, v in list(cs["pairs"].items()):
        if k in ("pos_z->ee_z_mm", "pos_y->ee_y_mm", "pos_x->ee_x_mm", "pos_z->insertion_depth_mm"):
            ax.plot(v["f_hz"][1:], v["log_mag_mean"][1:], lw=1.2, label=k)
    ax.set_xlabel("Hz"); ax.set_ylabel("log10 |S_uy|"); ax.set_title("cross power spectrum")
    ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(pl / "fig5_cross_spectrum.png", dpi=140); plt.close(fig)

    # 6 coherence with the null band
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, v in coh["pairs"].items():
        if k in ("pos_z->ee_z_mm", "pos_y->ee_y_mm", "pos_x->ee_x_mm"):
            ax.plot(v["f_hz"], v["mean_curve"], lw=1.3, label=k)
    ax.axhline(coh["null_mean"], color="k", ls=":", lw=1, label="null mean")
    ax.axhline(coh["null_p95"], color="r", ls="--", lw=1, label="null p95 (8 averages)")
    ax.set_xlabel("Hz"); ax.set_ylabel("coherence"); ax.set_ylim(0, 1)
    ax.set_title("action-response coherence"); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(pl / "fig6_coherence.png", dpi=140); plt.close(fig)

    # 7 frequency response magnitude and phase
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for k in ("pos_z->ee_z_mm", "pos_y->ee_y_mm"):
        if k not in fr["pairs"]:
            continue
        bandsd = fr["pairs"][k]["bands"]
        ks = sorted(bandsd, key=int)
        axes[0].plot([int(x) for x in ks], [bandsd[x]["gain_log_mean"] for x in ks], "o-", label=k)
        axes[1].plot([int(x) for x in ks],
                     [bandsd[x]["phase_deg_circular_mean"] for x in ks], "o-", label=k)
    axes[0].set_xlabel("band index"); axes[0].set_ylabel("log10 |H|")
    axes[0].set_title("closed-loop gain per band"); axes[0].legend(fontsize=6)
    axes[1].set_xlabel("band index"); axes[1].set_ylabel("phase (deg)")
    axes[1].set_title("closed-loop phase per band"); axes[1].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(pl / "fig7_frequency_response.png", dpi=140); plt.close(fig)

    # 8 spectral feature distribution by band
    rows = j(OUT / "spectral_features" / "features.json")
    fig, ax = plt.subplots(figsize=(7, 4))
    key = "psd_ee_z_mm_centroid_hz"
    for b in sorted({r["band"] for r in rows}):
        v = [r[key] for r in rows if r["band"] == b]
        ax.scatter([b] * len(v), v, s=8, alpha=0.7)
    ax.set_xlabel("tilt band"); ax.set_ylabel("spectral centroid (Hz) of ee_z")
    ax.set_title("episode-level spectral centroid by environment band")
    fig.tight_layout(); fig.savefig(pl / "fig8_feature_by_band.png", dpi=140); plt.close(fig)

    # 9 model comparison
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, direction in zip(axes, ("A_to_B", "B_to_A")):
        ms = ident["methods"][direction]
        names = ["A_static", "B_action", "C_time", "D_psd", "E_cross", "AB", "ABD", "ABE",
                 "ABDE", "F_full", "AB_pca8"]
        vals = [ms[n]["r2_joint"] for n in names if n in ms]
        names = [n for n in names if n in ms]
        ax.bar(range(len(names)), vals, color=["#55a868" if v > 0.5 else "#c44e52" for v in vals])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=60, ha="right", fontsize=6)
        ax.set_ylabel("test R2 (joint 2-D)"); ax.set_title(direction)
        ax.axhline(0, color="k", lw=0.7)
    fig.suptitle("environment identifiability: static geometry vs dynamic/spectral features",
                 fontsize=9)
    fig.tight_layout(); fig.savefig(pl / "fig9_model_comparison.png", dpi=140); plt.close(fig)

    # 10 cross-block replication
    fig, ax = plt.subplots(figsize=(5.5, 4))
    try:
        stats = j(R / "statistics.json")
        cb = stats.get("cross_block", {})
    except Exception:
        cb = {}
    names = [k for k in ("ABD", "ABE", "ABDE", "F_full", "AB_pca8") if k in cb]
    x = np.arange(len(names))
    ax.bar(x - 0.2, [cb[n]["delta_r2_A_to_B"] for n in names], 0.4, label="A->B")
    ax.bar(x + 0.2, [cb[n]["delta_r2_B_to_A"] for n in names], 0.4, label="B->A")
    ax.axhline(0, color="k", lw=0.8); ax.axhline(0.10, color="r", ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=40, ha="right", fontsize=7)
    ax.set_ylabel("Delta R2 from adding frequency features")
    ax.set_title("incremental value, both block directions"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(pl / "fig10_cross_block.png", dpi=140); plt.close(fig)
    print("WROTE 10 figures to", pl)


if __name__ == "__main__":
    main()
