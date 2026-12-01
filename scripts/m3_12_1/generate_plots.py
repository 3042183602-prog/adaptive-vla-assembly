#!/usr/bin/env python3
"""M3.12.1 - figures, drawn only from files the other scripts wrote."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = ROOT / "data" / "m3_12_1"


def j(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    a = ap.parse_args()
    pl = OUT / "plots"; pl.mkdir(parents=True, exist_ok=True)
    D = np.load(OUT / "results" / ("probe_dataset_%s.npz" % a.stage))
    idx = j(OUT / "results" / ("probe_dataset_index_%s.json" % a.stage))
    aud = j(OUT / "results" / "probe_audit.json")
    ident = j(OUT / "results" / "identifiability.json")
    phys = j(OUT / "results" / "physical_response.json")
    pairs = [r for r in idx["pairs"] if "probe" in r and "baseline" in r]

    # 1 probe command vs realized response, one pair
    r0 = pairs[0]; i = r0["pair_index"]
    act = D["%d|probe|probe_active" % i]
    des = D["%d|probe|probe_desired" % i]
    ee_p = D["%d|probe|ee" % i]; ee_b = D["%d|baseline|ee" % i]
    fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    ax[0].step(range(len(des)), des, where="post", lw=1.2)
    ax[0].plot(act * np.max(np.abs(des)) * 0.6, lw=0.8, alpha=0.6)
    ax[0].set_ylabel("applied probe\n(EMA-action units)")
    ax[0].set_title("M3.12.1 probe on action[0] and the realized lateral response (pair %d)" % i)
    ax[1].plot(ee_p[:, 0] - ee_p[0, 0], lw=1.2, label="probe arm")
    ax[1].plot(ee_b[:, 0] - ee_b[0, 0], lw=1.0, ls="--", label="baseline arm")
    ax[1].set_xlabel("control step (15 Hz)"); ax[1].set_ylabel("tip x displacement (mm)")
    ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(pl / "fig1_probe_and_response.png", dpi=140); plt.close(fig)

    # 2 probe spectrum vs the M3.12.0 passive action
    fig, ax = plt.subplots(figsize=(6, 3.6))
    if aud and "excitation" in aud:
        f = np.asarray(aud["excitation"]["f_hz"]); p = np.asarray(aud["excitation"]["psd"])
        ax.semilogy(f, np.maximum(p, 1e-6), "o-", ms=3, label="active probe")
    m120 = j(ROOT / "data" / "m3_12_0" / "signal_quality.json")
    if m120:
        bf = m120["excitation"]["input_band_energy_fraction"]
        ax.bar([0.75, 2.25, 3.75, 5.75], [bf[k] for k in ("0", "1", "2", "3")], width=1.2,
               alpha=0.35, label="M3.12.0 passive action (band energy)")
    ax.set_xlabel("Hz"); ax.set_ylabel("normalised energy")
    ax.set_title("excitation: active probe vs the passive PPO action"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(pl / "fig2_excitation.png", dpi=140); plt.close(fig)

    # 3 FIR response taps per axis
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for axn, c in (("x", "k"), ("y", "#4c72b0"), ("z", "#c44e52")):
        vals = [r.get("resp_gain_%s" % axn) for r in idx["pairs"] if "resp_gain_%s" % axn in r]
        ax.plot(np.arange(len(vals)), vals, "o", ms=3, color=c, label="gain %s" % axn)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xlabel("pair"); ax.set_ylabel("FIR gain (mm per unit probe)")
    ax.set_title("response gain per pair"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(pl / "fig3_response_gain.png", dpi=140); plt.close(fig)

    # 4 response vs environment tilt
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for axn, blk, c in (("x", "A", "k"), ("x", "B", "#4c72b0")):
        xs = [np.linalg.norm(np.asarray(r["probe"]["theta_gt"]))
              for r in idx["pairs"] if "probe" in r and r["block"] == blk and
              ("resp_absgain_%s" % axn) in r]
        ys = [r["resp_absgain_%s" % axn] for r in idx["pairs"] if "probe" in r and
              r["block"] == blk and ("resp_absgain_%s" % axn) in r]
        ax.scatter(xs, ys, s=14, color=c, label="block %s" % blk)
    ax.set_xlabel("environment tilt |theta| (deg)"); ax.set_ylabel("|FIR gain| x")
    ax.set_title("does the response depend on the environment?"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(pl / "fig4_response_vs_env.png", dpi=140); plt.close(fig)

    # 5 method comparison
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, dname in zip(axes, ("A_to_B", "B_to_A")):
        if not ident or dname not in ident["methods"]:
            continue
        ms = ident["methods"][dname]
        names = list(ms.keys())
        vals = [ms[n]["relative_improvement"] for n in names]
        rm = [ms[n]["rmse2_deg"] for n in names]
        ax.bar(range(len(names)), vals, color=["#c44e52" if n.startswith("BC_probe") else
                                                "#4c72b0" for n in names])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=50, ha="right", fontsize=6)
        ax.set_ylabel("relative error reduction vs visual prior")
        ax.axhline(0.10, color="r", ls="--", lw=1)
        ax.set_title(dname)
    fig.suptitle("incremental environment information over the deployable visual prior", fontsize=9)
    fig.tight_layout(); fig.savefig(pl / "fig5_identifiability.png", dpi=140); plt.close(fig)

    # 6 cross-block
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    if ident:
        names = list(ident["methods"]["A_to_B"].keys())
        x = np.arange(len(names))
        ax.bar(x - 0.2, [ident["methods"]["A_to_B"][n]["relative_improvement"] for n in names],
               0.4, label="A->B")
        ax.bar(x + 0.2, [ident["methods"].get("B_to_A", {}).get(n, {}).get(
            "relative_improvement", 0) for n in names], 0.4, label="B->A")
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=50, ha="right", fontsize=6)
        ax.axhline(0.10, color="r", ls="--", lw=1); ax.axhline(0, color="k", lw=0.7)
        ax.set_ylabel("relative error reduction"); ax.legend(fontsize=7)
    ax.set_title("cross-block replication")
    fig.tight_layout(); fig.savefig(pl / "fig6_cross_block.png", dpi=140); plt.close(fig)
    print("WROTE 6 figures to", pl)


if __name__ == "__main__":
    main()
