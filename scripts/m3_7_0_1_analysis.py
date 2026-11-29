#!/usr/bin/env python3
"""M3.7.0.1 - statistics for the constant-Z-bias null baseline.

Everything here is computed from the per-episode files written by
scripts/m3_7_0_1_constant_bias.py; the episode (matched block) is the unit of analysis, never the
control step. Implemented directly (Wilson 1956, Newcombe 1998 method 10 for paired proportions,
exact McNemar, paired percentile bootstrap) so the numbers in the report can be traced to code.

Usage
  python scripts/m3_7_0_1_analysis.py --tag-prefix m3701_formal
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "m3_7_0_1"
RES = OUT / "results"
PLOTS = OUT / "plots"
PREREG = ROOT / "configs" / "m3_7_0_1_prereg.json"

ap = argparse.ArgumentParser()
ap.add_argument("--tag-prefix", default="m3701_formal")
ap.add_argument("--gain", default="1.15")
ap.add_argument("--bootstrap", type=int, default=10000)
ap.add_argument("--bootstrap-seed", type=int, default=7)
ap.add_argument("--curve-from", type=int, default=-5)
ap.add_argument("--curve-to", type=int, default=20)
args = ap.parse_args()

Z = 1.959963984540054


def log(*xs):
    print(*xs, flush=True)


def wilson(k, n, z=Z):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def newcombe_paired(n11, n10, n01, n00, z=Z):
    """Newcombe (1998) method 10 interval for the difference of two PAIRED proportions.

    arm1 = (n11 + n10), arm2 = (n11 + n01); d = p2 - p1.
    """
    n = n11 + n10 + n01 + n00
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p1 = (n11 + n10) / n
    p2 = (n11 + n01) / n
    l1, u1 = wilson(n11 + n10, n, z)
    l2, u2 = wilson(n11 + n01, n, z)
    den = (n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)
    phi = 0.0 if den <= 0 else (n11 * n00 - n10 * n01) / math.sqrt(den)
    phi = max(-1.0, min(1.0, phi))
    a = (p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2
    b = (u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2
    d = p2 - p1
    return (d, d - math.sqrt(max(0.0, a)), d + math.sqrt(max(0.0, b)))


def mcnemar_exact(n10, n01):
    """Two-sided exact McNemar p-value (binomial, no continuity correction)."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return float(min(1.0, 2.0 * tail))


def paired_bootstrap(x, y, n_boot, seed):
    """Percentile CI for mean(y - x) over blocks."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = x.size
    if m == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    d = y - x
    idx = rng.integers(0, m, size=(n_boot, m))
    means = d[idx].mean(axis=1)
    return (float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


# ------------------------------------------------------------------ load episodes
prereg = json.loads(PREREG.read_text(encoding="utf-8"))
SCENES = [s["key"] for s in prereg["scenes"]]
SEEDS = sorted(prereg["seeds"]["formal"])
ROLES = ["A", "A2", "B", "C"]


def ep_dir(tag, scene, seed):
    return OUT / "raw" / tag / "bc" / scene / ("seed_%d_gain%s" % (seed, args.gain))


def load():
    blocks = {}
    for scene in SCENES:
        for seed in SEEDS:
            entry = {}
            for role in ROLES:
                d = ep_dir("%s_%s" % (args.tag_prefix, role), scene, seed)
                if not (d / "meta.json").exists():
                    raise SystemExit("missing %s" % d)
                meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
                with np.load(d / "arrays.npz") as z:
                    arr = {k: z[k] for k in z.files}
                entry[role] = {"meta": meta, "arr": arr}
            blocks[(scene, seed)] = entry
    return blocks


def window_metrics(ep):
    m, a = ep["meta"], ep["arr"]
    K = int(m["l1_ref_step"])
    rel = np.asarray(a["rel_xyz"], dtype=np.float64) * 1000.0
    tilt = np.asarray(a["tilt_err_deg"], dtype=np.float64)
    out = {"l1_fired": K >= 0, "l1_step": K, "success": bool(m["success"]),
           "steps": int(m["steps"]), "failure_type": m.get("failure_type"),
           "saturation": m.get("action_saturation_ratio"),
           "reward_sum": m.get("reward_sum")}
    if K < 0:
        out.update({"z_at_l1_mm": None, "dz_window_mm": None, "dxy_window_mm": None,
                    "dtilt_window_deg": None, "window_steps": 0})
        return out
    armed = int(np.asarray(a["in_window"]).astype(bool).sum())
    nominal = int(m.get("l1_takeover_steps") or 15)
    j = min(K + nominal, len(rel) - 1)
    out.update({"z_at_l1_mm": float(rel[K, 2]),
                "xy_at_l1_mm": float(np.linalg.norm(rel[K, :2])),
                "tilt_at_l1_deg": float(tilt[K]),
                "window_steps": int(j - K),
                "window_steps_armed": armed,
                "dz_window_mm": float(rel[K, 2] - rel[j, 2]),          # + = descended
                "dxy_window_mm": float(np.linalg.norm(rel[K, :2]) - np.linalg.norm(rel[j, :2])),
                "dtilt_window_deg": float(abs(tilt[j] - tilt[K]))})
    return out


def curves(blocks):
    rows = []
    for (scene, seed), entry in blocks.items():
        for role in ROLES:
            ep = entry[role]
            K = int(ep["meta"]["l1_ref_step"])
            if K < 0:
                continue
            rel = np.asarray(ep["arr"]["rel_xyz"], dtype=np.float64) * 1000.0
            tilt = np.asarray(ep["arr"]["tilt_err_deg"], dtype=np.float64)
            n = len(rel)
            for k in range(args.curve_from, args.curve_to + 1):
                i = K + k
                if i < 0 or i >= n:
                    continue
                rows.append({"scene": scene, "seed": seed, "role": role, "k": k,
                             "z_mm": float(rel[i, 2]),
                             "dz_from_l1_mm": float(rel[K, 2] - rel[i, 2]),
                             "xy_mm": float(np.linalg.norm(rel[i, :2])),
                             "dxy_from_l1_mm": float(np.linalg.norm(rel[K, :2])
                                                     - np.linalg.norm(rel[i, :2])),
                             "tilt_deg": float(tilt[i]),
                             "dtilt_from_l1_deg": float(abs(tilt[i] - tilt[K]))})
    return rows


def scene_stats(blocks, scene):
    seeds = [s for (sc, s) in blocks if sc == scene]
    seeds.sort()
    w = {role: [window_metrics(blocks[(scene, s)][role]) for s in seeds] for role in ROLES}
    fired = [(i, s) for i, s in enumerate(seeds) if w["A"][i]["l1_fired"]]
    res = {"scene": scene, "n_blocks": len(seeds), "seeds": seeds,
           "n_blocks_with_l1_in_A": len(fired), "notes": [], "arms": {}, "comparisons": {}}
    if len(fired) < len(seeds):
        res["notes"].append("%d block(s) had no L1 trigger in arm A: no intervention took place, "
                            "the episodes are retained" % (len(seeds) - len(fired)))
    for role in ROLES:
        k = sum(1 for x in w[role] if x["success"])
        n = len(w[role])
        lo, hi = wilson(k, n)
        sat = [x["saturation"] for x in w[role] if x["saturation"] is not None]
        res["arms"][role] = {"n": n, "success": k, "rate": (k / n if n else None),
                             "wilson_lo": lo, "wilson_hi": hi,
                             "saturation_mean": (float(np.mean(sat)) if sat else None),
                             "failure_types": {ft: sum(1 for x in w[role]
                                                       if x["failure_type"] == ft)
                                               for ft in sorted({x["failure_type"]
                                                                 for x in w[role]})}}
    pairs = [("A", "B"), ("A", "C"), ("B", "C")]
    for (r1, r2) in pairs:
        n11 = sum(1 for i, _s in enumerate(seeds) if w[r1][i]["success"] and w[r2][i]["success"])
        n10 = sum(1 for i, _s in enumerate(seeds) if w[r1][i]["success"] and not w[r2][i]["success"])
        n01 = sum(1 for i, _s in enumerate(seeds) if (not w[r1][i]["success"]) and w[r2][i]["success"])
        n00 = sum(1 for i, _s in enumerate(seeds) if (not w[r1][i]["success"]) and (not w[r2][i]["success"]))
        d, lo, hi = newcombe_paired(n11, n10, n01, n00)
        res["comparisons"]["%s_vs_%s" % (r2, r1)] = {
            "contrast": "%s - %s" % (r2, r1), "n11": n11, "n10": n10, "n01": n01, "n00": n00,
            "risk_difference": d, "newcombe_lo": lo, "newcombe_hi": hi,
            "mcnemar_exact_p": mcnemar_exact(n10, n01)}
    # continuous metrics over the blocks where the intervention actually ran in A
    idx = [i for (i, _s) in fired]
    for metric in ("dz_window_mm", "dxy_window_mm", "dtilt_window_deg"):
        for (r1, r2) in pairs:
            x = [w[r1][i][metric] for i in idx if w[r1][i][metric] is not None]
            y = [w[r2][i][metric] for i in idx if w[r1][i][metric] is not None]
            if not x:
                continue
            mean, lo, hi = paired_bootstrap(x, y, args.bootstrap, args.bootstrap_seed)
            res["comparisons"].setdefault("%s_vs_%s" % (r2, r1), {})[metric] = {
                "ref_mean": float(np.mean(x)), "mean": mean, "boot_lo": lo, "boot_hi": hi,
                "n_pairs": len(x)}
    res["window_table"] = {role: [{k: w[role][i][k] for k in
                                   ("l1_step", "success", "z_at_l1_mm", "dz_window_mm",
                                    "dxy_window_mm", "dtilt_window_deg", "window_steps")}
                                  for i, _s in fired] for role in ROLES}
    res["window_means"] = {}
    for role in ROLES:
        for metric in ("dz_window_mm", "dxy_window_mm", "dtilt_window_deg"):
            v = [w[role][i][metric] for i in idx if w[role][i][metric] is not None]
            res["window_means"].setdefault(role, {})[metric] = (
                {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                 "n": len(v)} if v else None)
    return res


def verdicts(stats):
    """Apply the pre-registered decision rules verbatim, per scene."""
    out = {}
    for scene, st in stats.items():
        arm = st["arms"]
        cmp_b = st["comparisons"]["B_vs_A"]
        cmp_c = st["comparisons"]["C_vs_A"]
        cmp_cb = st["comparisons"]["C_vs_B"]
        db = cmp_b["risk_difference"]
        dc = cmp_c["risk_difference"]
        dcb = cmp_cb["risk_difference"]
        pb = cmp_b["mcnemar_exact_p"]
        pcb = cmp_cb["mcnemar_exact_p"]
        dz_b = (st["window_means"].get("B", {}).get("dz_window_mm") or {}).get("mean")
        dz_a = (st["window_means"].get("A", {}).get("dz_window_mm") or {}).get("mean")
        v = {"B_minus_A_pp": (db * 100.0 if db is not None else None),
             "C_minus_A_pp": (dc * 100.0 if dc is not None else None),
             "C_minus_B_pp": (dcb * 100.0 if dcb is not None else None),
             "mcnemar_p_B_vs_A": pb, "mcnemar_p_C_vs_B": pcb,
             "dz_window_B_minus_A_mm": (dz_b - dz_a if (dz_b is not None and dz_a is not None)
                                        else None)}
        h1 = bool(db is not None and dcb is not None and db >= 0.30 and pb < 0.05
                  and abs(dcb) <= 0.20)
        h2 = bool(dcb is not None and dcb >= 0.30 and pcb < 0.05)
        h3 = bool(v["dz_window_B_minus_A_mm"] is not None
                  and v["dz_window_B_minus_A_mm"] >= 5.0
                  and db is not None and db < 0.20)
        v["H1_constant_bias_explains_teacher"] = h1
        v["H2_teacher_has_extra_state_conditioning"] = h2
        v["H3_bias_advances_z_but_does_not_fix_geometry"] = h3
        if not (h1 or h2 or h3):
            v["outcome"] = "undetermined by the pre-registered rules; report descriptively"
        else:
            v["outcome"] = ",".join([n for n, f in (("H1", h1), ("H2", h2), ("H3", h3)) if f])
        out[scene] = v
    return out


def plots(stats, curve_rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:            # pragma: no cover
        log("matplotlib unavailable (%s); skipping plots" % exc)
        return []
    PLOTS.mkdir(parents=True, exist_ok=True)
    made = []
    colors = {"A": "tab:gray", "A2": "tab:olive", "B": "tab:blue", "C": "tab:red"}
    # success rates
    fig, ax = plt.subplots(figsize=(6, 3.2))
    labels, vals, errs, cols = [], [], [], []
    for i, scene in enumerate(SCENES):
        for j, role in enumerate(["A", "B", "C"]):
            a = stats[scene]["arms"][role]
            labels.append("%s\n%s" % (scene.replace("xy", "").replace("mm_tilt", "/").replace("deg", ""),
                                      role))
            vals.append(a["rate"] * 100.0)
            errs.append([(a["rate"] - a["wilson_lo"]) * 100.0, (a["wilson_hi"] - a["rate"]) * 100.0])
            cols.append(colors[role])
    x = np.arange(len(labels))
    ax.bar(x, vals, yerr=np.array(errs).T, capsize=4, color=cols)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("success rate [%] (Wilson 95%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = PLOTS / "success_rates.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    made.append(str(p))
    # curves
    for metric, ylab, fname in (("dz_from_l1_mm", "Z progress from L1 [mm, + down]",
                                 "z_progress_curves.png"),
                                ("dxy_from_l1_mm", "XY progress from L1 [mm]", "xy_curves.png"),
                                ("dtilt_from_l1_deg", "|tilt change| from L1 [deg]",
                                 "tilt_curves.png")):
        fig, axes = plt.subplots(1, len(SCENES), figsize=(5 * len(SCENES), 3.2), squeeze=False)
        for si, scene in enumerate(SCENES):
            ax = axes[0][si]
            for role in ["A", "B", "C"]:
                ks, means, ses = [], [], []
                for k in range(args.curve_from, args.curve_to + 1):
                    v = [r[metric] for r in curve_rows
                         if r["scene"] == scene and r["role"] == role and r["k"] == k]
                    if len(v) < 2:
                        continue
                    ks.append(k)
                    means.append(float(np.mean(v)))
                    ses.append(float(np.std(v, ddof=1) / math.sqrt(len(v))))
                if not ks:
                    continue
                ax.plot(ks, means, label=role, color=colors[role])
                ax.fill_between(ks, np.array(means) - np.array(ses), np.array(means) + np.array(ses),
                                color=colors[role], alpha=0.18)
            ax.axvline(0, color="k", lw=0.6, ls=":")
            ax.axvspan(0, 15, color="k", alpha=0.05)
            ax.set_title(scene, fontsize=9)
            ax.set_xlabel("control steps from the L1 trigger")
            ax.set_ylabel(ylab)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        p = PLOTS / fname
        fig.savefig(p, dpi=140)
        plt.close(fig)
        made.append(str(p))
    return made


def main():
    RES.mkdir(parents=True, exist_ok=True)
    blocks = load()
    rows = []
    for (scene, seed), entry in blocks.items():
        for role in ROLES:
            r = {"scene": scene, "seed": seed, "role": role}
            r.update(window_metrics(entry[role]))
            r["gain"] = entry[role]["meta"].get("gain_xy")
            rows.append(r)
    with open(RES / "episodes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    log("WROTE %s (%d rows)" % (RES / "episodes.csv", len(rows)))

    stats = {scene: scene_stats(blocks, scene) for scene in SCENES}
    noise = {}
    for scene in SCENES:
        st = stats[scene]
        a = st["arms"]["A"]
        a2 = st["arms"]["A2"]
        noise[scene] = {"A": {"success": a["success"], "n": a["n"]},
                        "A2": {"success": a2["success"], "n": a2["n"]},
                        "success_disagreement": sum(
                            1 for (sc, s) in blocks if sc == scene
                            and bool(blocks[(sc, s)]["A"]["meta"]["success"])
                            != bool(blocks[(sc, s)]["A2"]["meta"]["success"]))}
    curve_rows = curves(blocks)
    with open(RES / "curves.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(curve_rows[0].keys()))
        w.writeheader()
        for r in curve_rows:
            w.writerow(r)
    v = verdicts(stats)
    payload = {"tag_prefix": args.tag_prefix, "scenes": SCENES, "seeds": SEEDS,
               "unit_of_analysis": "matched block (episode)",
               "bootstrap": {"n": args.bootstrap, "seed": args.bootstrap_seed},
               "statistics": stats, "noise_reference": noise, "verdicts": v,
               "paired_constraint": ("only blocks where the L1 trigger fired are used for the "
                                     "paired contrasts; the per-arm success rates use every block")}
    (RES / "statistics.json").write_text(json.dumps(payload, indent=1, default=str),
                                        encoding="utf-8")
    log("WROTE %s" % (RES / "statistics.json"))
    made = plots(stats, curve_rows)
    payload["plots"] = made
    (RES / "statistics.json").write_text(json.dumps(payload, indent=1, default=str),
                                        encoding="utf-8")
    for scene in SCENES:
        log("%s arms %s" % (scene, json.dumps({r: [stats[scene]["arms"][r]["success"],
                                                 stats[scene]["arms"][r]["n"]] for r in ROLES})))
        log("%s verdict %s" % (scene, json.dumps(v[scene])))
    log("ANALYSIS_DONE")


if __name__ == "__main__":
    main()
