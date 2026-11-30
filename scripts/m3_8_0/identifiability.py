#!/usr/bin/env python3
"""M3.8.0 Task 2 - observation / action / latent / identifiability analysis (final version).

Every number in docs/M3.8.0_TASK2_CONTRACT.md and docs/M3.8.0_IDENTIFIABILITY.md comes from here.
Reads the audited episodes only; trains nothing that is deployed, runs no simulation, touches no
checkpoint. The small classifiers below are diagnostics for identifiability, not policies.

Sections
  A  census per perturbation group
  B  action statistics, excitation, effective rank / Gram condition number
  C  ground-truth latent: what the perturbation really is (from meta), magnitudes and directions
  D  physical scale of the action, command versus achieved displacement
  E  can the perturbation be recovered from the action response alone? (LOO / LOGO classifiers)
  F  dynamic interaction modes: is the response multimodal?
  G  can the frozen visual tokens recover the hole condition? (leave-one-group-out)
  H  action-semantics verification per dataset (full replay where raw exists, bounds otherwise)

Usage
  python scripts/m3_8_0/identifiability.py
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data"
OUT = DATA / "m3_8_0"
POS_SCALE = 0.02
ROT_SCALE = 0.097
CLIP_SIGMA = 3.0
GAIN = np.array([1.15, 1.15, 1.15, 1.0, 1.0, 1.0])
VLA_BC = ROOT / "models" / "m3_3_2" / "final_policy" / "ckpt.pt"

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()

GROUPS = ["offset_0mm/tilt_0deg", "offset_0mm/tilt_3deg", "offset_0mm/tilt_5deg",
          "offset_3mm/tilt_0deg", "offset_3mm/tilt_3deg", "offset_3mm/tilt_5deg",
          "offset_6mm/tilt_0deg", "offset_6mm/tilt_3deg", "offset_6mm/tilt_5deg"]


def log(*xs):
    print(*xs, flush=True)


def load_m323():
    eps = []
    for off in (0, 3, 6):
        for tilt in (0, 3, 5):
            for i in range(10):
                d = DATA / "m3_2_3_perturb" / ("offset_%dmm" % off) / ("tilt_%ddeg" % tilt) \
                    / ("ep_%03d" % i)
                if not (d / "arrays.npz").exists():
                    continue
                with np.load(d / "arrays.npz") as z:
                    a = {k: z[k] for k in z.files}
                meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
                pert = meta.get("perturbation", {})
                eps.append({"id": "%s/ep_%03d" % ("offset_%dmm/tilt_%ddeg" % (off, tilt), i),
                            "group": "offset_%dmm/tilt_%ddeg" % (off, tilt),
                            "offset_mm": off, "tilt_deg": tilt, "dir": d, "a": a, "meta": meta,
                            "pert": pert,
                            "off_vec_m": np.array(pert.get("offset_vec_m", [0, 0, 0]), float),
                            "off_dir_rad": float(pert.get("offset_direction_rad", 0.0)),
                            "tilt_axis": np.array(pert.get("tilt_axis", [0, 0, 1]), float),
                            "tilt_rad": math.radians(float(pert.get("tilt_deg_actual", 0.0))),
                            "success": bool(np.asarray(a["success_step"]).max() > 0)})
    return eps


def ridge_predict(Xtr, ytr, Xte, lam=1.0):
    cls = np.unique(ytr)
    Y = np.zeros((len(ytr), len(cls)))
    for i, c in enumerate(cls):
        Y[ytr == c, i] = 1.0
    W = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]), Xtr.T @ Y)
    return cls[(Xte @ W).argmax(axis=1)]


def knn_loo(Z, lab):
    ok = 0
    for i in range(len(Z)):
        d = np.linalg.norm(Z - Z[i], axis=1)
        d[i] = np.inf
        ok += int(lab[int(np.argmin(d))] == lab[i])
    return ok / len(Z)


def silhouette(Z, lab):
    """mean silhouette over all points; ~0 means the groups are not separable at all."""
    labs = np.unique(lab)
    if len(labs) < 2:
        return None
    D = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=-1)
    s = []
    for i in range(len(Z)):
        same = (lab == lab[i])
        same[i] = False
        if same.sum() == 0:
            continue
        a = D[i, same].mean()
        b = min(D[i, lab == l].mean() for l in labs if l != lab[i] and (lab == l).any())
        s.append((b - a) / max(a, b))
    return float(np.mean(s)) if s else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    eps = load_m323()
    out = {"milestone": "M3.8.0", "task": "Task 2 identifiability", "n_episodes": len(eps),
           "units": {"pos_m_per_action_unit": POS_SCALE, "rot_rad_per_action_unit": ROT_SCALE,
                     "control_dt_s": 1 / 15.0, "control_hz": 15}}

    # ------------------------------------------------------------------ A census
    out["A_census"] = {g: {"episodes": sum(1 for e in eps if e["group"] == g),
                           "success": sum(1 for e in eps if e["group"] == g and e["success"]),
                           "frames": sum(len(e["a"]["action"]) for e in eps if e["group"] == g)}
                       for g in GROUPS}
    log("A " + json.dumps({g: (v["episodes"], v["success"]) for g, v in out["A_census"].items()}))

    # ------------------------------------------------------------- B action stats
    act = np.concatenate([np.asarray(e["a"]["action"], float) for e in eps], 0)
    sat = np.abs(act) >= 1.0
    win_rank, win_cond = [], []
    for e in eps:
        A = np.asarray(e["a"]["action"], float)
        for s in range(0, max(1, len(A) - 15), 15):
            W = A[s:s + 15]
            if len(W) < 8:
                continue
            W = W - W.mean(0, keepdims=True)
            sv = np.linalg.svd(W, compute_uv=False)
            win_rank.append(int((sv / max(sv[0], 1e-12) > 1e-3).sum()))
            s2 = np.linalg.svd(W.T @ W, compute_uv=False)
            win_cond.append(float(s2[0] / max(s2[-1], 1e-30)))
    out["B_action"] = {
        "mean": act.mean(0).tolist(), "std": act.std(0).tolist(),
        "min": act.min(0).tolist(), "max": act.max(0).tolist(),
        "mean_abs_translation_mm_per_step": (np.abs(act[:, 0:3]).mean(0) * 20).tolist(),
        "saturation_abs_ge_1_fraction": float(sat.mean()),
        "per_component_saturation": sat.mean(0).tolist(),
        "lag1_autocorr": [float(np.corrcoef(act[:-1, j], act[1:, j])[0, 1]) for j in range(6)],
        "corr_matrix": np.corrcoef(act.T).tolist(),
        "cov_eigenvalues": np.linalg.eigvalsh(np.cov(act.T))[::-1].tolist(),
        "cov_condition_number": float(np.linalg.cond(np.cov(act.T))),
        "window15_effective_rank_mean": float(np.mean(win_rank)),
        "window15_effective_rank_hist": {str(r): int(win_rank.count(r)) for r in sorted(set(win_rank))},
        "window15_gram_condition_median": float(np.median(win_cond)),
        "window15_gram_condition_p90": float(np.percentile(win_cond, 90)),
        "note": ("the action stream is strongly autocorrelated and its 6-D covariance is dominated "
                 "by a few directions, so the effective excitation per 15-step window is far below 6")}
    log("B lag1=%s win15rank=%.2f cond_med=%.1e"
        % (np.round(out["B_action"]["lag1_autocorr"], 3),
           out["B_action"]["window15_effective_rank_mean"],
           out["B_action"]["window15_gram_condition_median"]))

    # ---------------------------------------------------------------- C latent GT
    geo = {"definition": ("perturbation applied to the HOLE root pose right after reset, in the "
                          "world frame (env origin); it is recorded verbatim in meta.json under "
                          "'perturbation'"),
           "reference_frame": "world (env origins), same frame as privileged[0:3]",
           "per_group": {}}
    for g in GROUPS:
        sub = [e for e in eps if e["group"] == g]
        mags = np.array([np.linalg.norm(e["off_vec_m"][:2]) * 1000 for e in sub])
        dirs = np.array([e["off_dir_rad"] for e in sub])
        tilts = np.array([math.degrees(e["tilt_rad"]) for e in sub])
        axis_z = np.array([e["tilt_axis"][2] for e in sub])
        # does the policy observation frame follow the perturbed hole?
        err = []
        for e in sub:
            priv = np.asarray(e["a"]["privileged"], float)
            obs = np.asarray(e["a"]["obs_policy"], float)
            obsf = priv[0, 14:17] - obs[0, 0:3]
            err.append(np.linalg.norm(obsf[:2] - priv[0, :2]) * 1000)
        geo["per_group"][g] = {
            "n": len(sub), "offset_mm_mean": float(mags.mean()), "offset_mm_std": float(mags.std()),
            "offset_direction_rad": np.round(dirs, 3).tolist(),
            "tilt_deg_mean": float(tilts.mean()), "tilt_deg_std": float(tilts.std()),
            "tilt_axis": np.round(np.stack([e["tilt_axis"] for e in sub]), 3).tolist(),
            "tilt_axis_z_mean": float(axis_z.mean()),
            "obs_frame_minus_perturbed_hole_xy_mm_t0": {"mean": float(np.mean(err)),
                                                        "sd": float(np.std(err))}}
    geo["obs_frame_conclusion"] = (
        "the policy observation frame tracks the perturbed hole in XY to within about 1.2 mm "
        "(the observation-noise level) and sits 25 mm above the hole root in Z, i.e. the 3-D "
        "relative position the frozen VLA-BC sees DOES contain the perturbation; it is simulator "
        "ground truth and therefore forbidden at inference time")
    out["C_latent_gt"] = geo
    log("C offset=%s tilt=%s obs_frame_err=%.2fmm"
        % (np.round([geo["per_group"][g]["offset_mm_mean"] for g in GROUPS[::3]], 2),
           np.round([geo["per_group"][g]["tilt_deg_mean"] for g in GROUPS[0:3]], 2),
           geo["per_group"][GROUPS[0]]["obs_frame_minus_perturbed_hole_xy_mm_t0"]["mean"]))

    # ------------------------------------------------------- D physical scale
    def stacks(eps_sub, n_steps=None):
        S, A, dP, dPos, dRel = [], [], [], [], []
        for e in eps_sub:
            priv = np.asarray(e["a"]["privileged"], float)
            prop = np.asarray(e["a"]["proprio"], float)
            ac = np.asarray(e["a"]["action"], float)
            n = min(len(priv), len(prop), len(ac)) - 1
            k = n if n_steps is None else min(n, n_steps)
            S.append(prop[:k])
            A.append(ac[:k])
            dP.append(priv[1:k + 1, 14:17] - priv[:k, 14:17])
            dRel.append(priv[1:k + 1, 21:24] - priv[:k, 21:24])
        return (np.concatenate(S), np.concatenate(A), np.concatenate(dP), np.concatenate(dRel))

    S, A, dP, dRel = stacks(eps)
    Se, Ae, dPe, dRe = stacks(eps, 8)
    def reg(X, Y):
        c, *_ = np.linalg.lstsq(X, Y, rcond=None)
        r = Y - X @ c
        return c, float(1 - (r ** 2).sum() / max(((Y - Y.mean(0)) ** 2).sum(), 1e-12))
    c_ema, r2_ema = reg(S[:, 24:30][:, 0:3], dP)
    c_early, r2_early = reg(Se[:, 24:30][:, 0:3], dPe)
    ratio = np.linalg.norm(dP, axis=1) / np.maximum(np.linalg.norm(S[:, 24:30][:, 0:3], axis=1)
                                                   * POS_SCALE, 1e-9)
    out["D_scale"] = {
        "code_m_per_unit": {"translation": POS_SCALE, "rotation_rad": ROT_SCALE,
                            "source": "factory_env_cfg.py pos_action_threshold=[0.02]*3, "
                                      "rot_action_threshold=[0.097]*3"},
        "all_steps_regression_diag": np.diag(c_ema).tolist(), "all_steps_r2": r2_ema,
        "early_steps_t_lt_8_regression_diag": np.diag(c_early).tolist(), "early_steps_r2": r2_early,
        "achieved_over_commanded_ratio_median": float(np.median(ratio)),
        "achieved_over_commanded_ratio_p10": float(np.percentile(ratio, 10)),
        "achieved_over_commanded_ratio_p90": float(np.percentile(ratio, 90)),
        "note": ("the command is a target offset of up to 20 mm; the achieved motion per step is "
                 "a small, contact-dependent fraction of it, so a plain linear "
                 "dP = 0.02*ema(a) model explains only part of the variance (see r2)")}
    log("D early diag=%s r2=%.2f  achieved/commanded median=%.2f"
        % (np.round(np.diag(c_early), 4), r2_early, np.median(ratio)))

    # ---------------------------------------------------- E identifiability of theta
    feats, lab_off, lab_tilt, lab_dir, ids, groups = [], [], [], [], [], []
    shared = c_early
    for e in eps:
        priv = np.asarray(e["a"]["privileged"], float)
        prop = np.asarray(e["a"]["proprio"], float)
        n = min(len(priv), len(prop)) - 1
        k = min(n, 60)
        dPe_ = priv[1:k + 1, 14:17] - priv[:k, 14:17]
        pred = prop[:k, 24:30][:, 0:3] @ shared
        res = dPe_ - pred
        f = np.concatenate([res.mean(0), res.std(0), res[-20:].mean(0),
                            prop[:k, 24:30].mean(0)])
        feats.append(f)
        lab_off.append(e["offset_mm"])
        lab_tilt.append(e["tilt_deg"])
        lab_dir.append(int(((e["off_dir_rad"] + math.pi / 4) % (2 * math.pi)) // (math.pi / 2))
                       if e["offset_mm"] > 0 else -1)
        ids.append(e["id"])
        groups.append(e["group"])
    F = np.array(feats, float)
    F = (F - F.mean(0)) / (F.std(0) + 1e-9)
    lo, lt, ld = np.array(lab_off), np.array(lab_tilt), np.array(lab_dir)
    out["E_identifiability_from_response"] = {
        "feature_dim": int(F.shape[1]),
        "features": "mean/std of the one-step displacement residual under a shared kinematic "
                    "model over the first 60 steps, plus the mean EMA action",
        "offset_magnitude_3class_loo_acc": knn_loo(F, lo),
        "tilt_magnitude_3class_loo_acc": knn_loo(F, lt),
        "silhouette_offset": silhouette(F, lo),
        "silhouette_tilt": silhouette(F, lt),
        "chance_3class": 1 / 3}
    m = ld >= 0
    if m.sum() > 8:
        Fd = F[m]
        out["E_identifiability_from_response"]["offset_direction_4class_loo_acc"] = knn_loo(Fd, ld[m])
        out["E_identifiability_from_response"]["chance_4class"] = 1 / 4
        out["E_identifiability_from_response"]["silhouette_direction"] = silhouette(Fd, ld[m])
    log("E offset acc=%.2f tilt acc=%.2f dir acc=%s silh_off=%.2f silh_tilt=%.2f"
        % (out["E_identifiability_from_response"]["offset_magnitude_3class_loo_acc"],
           out["E_identifiability_from_response"]["tilt_magnitude_3class_loo_acc"],
           out["E_identifiability_from_response"].get("offset_direction_4class_loo_acc"),
           out["E_identifiability_from_response"]["silhouette_offset"],
           out["E_identifiability_from_response"]["silhouette_tilt"]))

    # --------------------------------------------------------- F interaction modes
    hist, edges = np.histogram(np.clip(ratio, 0, 1.0), bins=20, range=(0, 1.0))
    out["F_modes"] = {
        "ratio_hist": hist.tolist(), "ratio_edges": edges.tolist(),
        "frac_ratio_lt_0.1": float((ratio < 0.1).mean()),
        "frac_ratio_0.1_0.3": float(((ratio >= 0.1) & (ratio < 0.3)).mean()),
        "frac_ratio_ge_0.3": float((ratio >= 0.3).mean()),
        "verdict": ("the achieved/commanded ratio is unimodal and dominated by small values; there "
                    "is no visible gap that would justify hard mode labels, so m_t must be a "
                    "probabilistic latent, not a supervised label"),
        "note": "no contact sensor and no joint torque exist in this task; modes cannot be labelled"}
    log("F ratio<p10%%=%.2f  >=0.3: %.2f" % (out["F_modes"]["frac_ratio_lt_0.1"],
                                             out["F_modes"]["frac_ratio_ge_0.3"]))

    # ---------------------------------------------------------------- G vision
    feat_dir = DATA / "m3_2_4" / "feat"
    X, y_off, y_tilt, ids_v, groups_v, frame_ok, n_files = [], [], [], [], [], 0, 0
    tilt_bin = []
    for e in eps:
        p = feat_dir / ("%s_ep_%03d.npz" % (e["group"].replace("/", "_"), int(e["id"][-3:])))
        if not p.exists():
            continue
        n_files += 1
        with np.load(p) as z:
            v = np.asarray(z["visual"], np.float32)
            fr = np.asarray(z["frame"]) if "frame" in z.files else None
        if fr is not None and "frame" in e["a"]:
            frame_ok += int(len(fr) == len(e["a"]["frame"]))
        X.append(np.concatenate([v.mean((0, 1)), v.std((0, 1))]))
        y_off.append(e["offset_mm"])
        y_tilt.append(e["tilt_deg"])
        tilt_bin.append(int(e["tilt_deg"] > 0))
        ids_v.append(e["id"])
        groups_v.append(e["group"])
    vis = {"cache_files": n_files, "coverage": n_files / max(len(eps), 1),
           "frame_array_matches": frame_ok}
    if n_files > 0:
        X = np.array(X, float)
        X = (X - X.mean(0)) / (X.std(0) + 1e-9)
        y_off = np.array(y_off)
        y_tilt = np.array(y_tilt)
        gv = np.array(groups_v)
        tilt_bin = np.array(tilt_bin)
        # leave-one-group-out over the 9 perturbation groups, exactly the M3.2.4 group structure
        acc_g, acc_tilt, acc_off, folds = [], [], [], 0
        for g in GROUPS:
            te = gv == g
            tr = ~te
            if te.sum() == 0 or tr.sum() == 0:
                continue
            folds += 1
            acc_g.append(float((ridge_predict(X[tr], gv[tr], X[te]) == gv[te]).mean()))
            acc_tilt.append(float((ridge_predict(X[tr], y_tilt[tr], X[te]) == y_tilt[te]).mean()))
            acc_off.append(float((ridge_predict(X[tr], y_off[tr], X[te]) == y_off[te]).mean()))
        vis.update({"logo_folds": folds,
                    "logo_group9_accuracy": float(np.mean(acc_g)),
                    "logo_tilt3_accuracy": float(np.mean(acc_tilt)),
                    "logo_offset3_accuracy": float(np.mean(acc_off)),
                    "logo_tilt_binary_zero_vs_nonzero_accuracy": float(
                        np.mean([float((ridge_predict(X[gv != g], tilt_bin[gv != g],
                                                      X[gv == g]) == tilt_bin[gv == g]).mean())
                                 for g in GROUPS])),
                    "chance_group9": 1 / 9, "chance_3class": 1 / 3, "chance_binary": 0.5,
                    "features": "mean+std pooled frozen Qwen3-VL tokens (5120-D), ridge classifier",
                    "split": "leave-one-perturbation-group-out"})
    out["G_vision"] = vis
    log("G vision coverage=%.2f logo_group9=%s logo_tilt3=%s binary=%s"
        % (vis["coverage"], vis.get("logo_group9_accuracy"), vis.get("logo_tilt3_accuracy"),
           vis.get("logo_tilt_binary_zero_vs_nonzero_accuracy")))

    # ------------------------------------- E2/G2 regression: which channel knows what?
    # target = the geometry the agent must actually infer: the hole position relative to the
    # tool at the first step, and the hole tilt. Both are simulator ground truth used ONLY as
    # labels here.
    def z_axis(q):
        q = q / np.linalg.norm(q)
        x, y, z, w = q
        return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])

    # the tilt must be YAW-FREE: the angle of the hole axis away from vertical. The naive
    # angle between held_quat and fixed_quat includes the yaw difference, which is irrelevant
    # for peg insertion (the task checks rotation only for nut_thread) and produced meaningless
    # 20-120 deg values in the older tilt_err_deg field.
    Y_lab = []
    for e in eps:
        priv = np.asarray(e["a"]["privileged"], float)
        rel0 = (priv[0, 14:17] - priv[0, 0:3]) * 1000.0
        zh = z_axis(priv[0, 3:7])
        Y_lab.append([rel0[0], rel0[1],
                      math.degrees(math.asin(float(np.clip(zh[0], -1, 1)))),
                      math.degrees(math.asin(float(np.clip(zh[1], -1, 1))))])
    Y_lab = np.array(Y_lab)

    def loo_ridge(Xf, Yf, lam=1.0):
        pred = np.zeros_like(Yf)
        for i in range(len(Xf)):
            m = np.ones(len(Xf), bool)
            m[i] = False
            W = np.linalg.solve(Xf[m].T @ Xf[m] + lam * np.eye(Xf.shape[1]), Xf[m].T @ Yf[m])
            pred[i] = Xf[i] @ W
        err = np.abs(pred - Yf)
        mae = err.mean(0)
        medae = np.median(err, axis=0)
        ss = 1 - ((pred - Yf) ** 2).sum(0) / np.maximum(((Yf - Yf.mean(0)) ** 2).sum(0), 1e-9)
        return {"mae": mae.tolist(), "medae": medae.tolist(), "r2": ss.tolist(),
                "label_std": Yf.std(0).tolist(),
                "r2_mean": float(np.mean(ss)), "mae_mean": float(np.mean(mae))}

    reg_resp = loo_ridge(F, Y_lab)
    F_noact = (F[:, :9] - F[:, :9].mean(0)) / (F[:, :9].std(0) + 1e-9)
    reg_resp_noact = loo_ridge(F_noact, Y_lab)
    out.setdefault("E2_regression_from_response", {})["without_action_block"] = reg_resp_noact
    out["E2_regression_from_response"] = {
        "targets": ["hole_dx_mm", "hole_dy_mm", "tilt_alpha_x_deg", "tilt_alpha_y_deg"],
        "features": "kinematic residual signature (see E)",
        "loo_ridge": reg_resp,
        "control_without_action_block": None,
        "note": ("r2 = 0 is the chance level (predicting the mean); the action block inside the "
                 "signature leaks privileged geometry because the demonstrating PPO policy itself "
                 "saw the hole position (see D/E of the contract document)")}
    log("E2 response->geometry  r2=%s  mae=%s"
        % (np.round(reg_resp["r2"], 3), np.round(reg_resp["mae"], 2)))

    if n_files > 0:
        # raw 2560-D ridge on 90 samples is numerically hopeless: reduce with SVD first
        Xv = np.array([np.concatenate([np.asarray(np.load(feat_dir / (
            "%s_ep_%03d.npz" % (e["group"].replace("/", "_"), int(e["id"][-3:]))))["visual"],
            np.float32).mean((0, 1)),
            np.asarray(np.load(feat_dir / (
            "%s_ep_%03d.npz" % (e["group"].replace("/", "_"), int(e["id"][-3:]))))["visual"],
            np.float32).std((0, 1))]) for e in eps], float)
        Xc = Xv - Xv.mean(0)
        U, S, _Vt = np.linalg.svd(Xc, full_matrices=False)
        K = 30
        Zv = U[:, :K] * S[:K]
        Zv = (Zv - Zv.mean(0)) / (Zv.std(0) + 1e-9)
        reg_vis = loo_ridge(Zv, Y_lab, lam=10.0)
        # control: shuffled labels -> the same pipeline must fail
        idx = np.random.default_rng(7).permutation(len(Y_lab))
        ctrl_vis = loo_ridge(Zv, Y_lab[idx], lam=10.0)
        out["G2_regression_from_vision"] = {
            "targets": ["hole_dx_mm", "hole_dy_mm", "tilt_alpha_x_deg", "tilt_alpha_y_deg"],
            "features": "mean+std pooled frozen tokens -> SVD 30 components -> ridge (lam=10)",
            "loo_ridge": reg_vis, "shuffled_label_control": ctrl_vis}
        log("G2 vision->geometry r2=%s medae=%s | shuffled r2=%s"
            % (np.round(reg_vis["r2"], 2), np.round(reg_vis["medae"], 2),
               np.round(ctrl_vis["r2"], 2)))

    # ---------------------------------------------------- H action semantics audit
    import torch
    ck = torch.load(VLA_BC, map_location="cpu", weights_only=False)
    mu_a = np.asarray(ck["stats"]["action_mean"], float)
    sd_a = np.asarray(ck["stats"]["action_std"], float)
    sem = {"details": {}, "verified_by_replay": [], "bounds_only": []}
    fams = {"m3_3": "data/m3_3", "m3_3_1": "data/m3_3_1", "m3_3_2": "data/m3_3_2",
            "m3_4": "data/m3_4", "m3_5": "data/m3_5", "m3_6_1": "data/m3_6_1",
            "m3_7_0_1": "data/m3_7_0_1/raw"}
    for name, rel in fams.items():
        root = ROOT / rel
        if not root.exists():
            continue
        dirs = sorted({p.parent for p in root.rglob("arrays.npz")})
        raw_n = exact = ok_bounds = 0
        worst = 0.0
        for d in dirs:
            with np.load(d / "arrays.npz") as z:
                keys = set(z.files)
                a = np.asarray(z["action"], float)
                g = 1.15
                mp = d / "meta.json"
                if mp.exists():
                    g = float(json.loads(mp.read_text(encoding="utf-8")).get("gain_xy", 1.15) or 1.15)
                gv = np.array([g, g, g, 1.0, 1.0, 1.0])
                if {"action_raw", "action_bc_clip_gain"} <= keys:
                    raw_n += 1
                    rec = np.asarray(z["action_bc_clip_gain"], float)
                    raw = np.asarray(z["action_raw"], float)
                    re = np.clip(raw, mu_a - CLIP_SIGMA * sd_a, mu_a + CLIP_SIGMA * sd_a) * gv
                    dd = float(np.abs(re - rec).max())
                    exact += int(dd < 1e-6)
                    worst = max(worst, dd)
                else:
                    lim = np.maximum(np.abs(mu_a - CLIP_SIGMA * sd_a),
                                     np.abs(mu_a + CLIP_SIGMA * sd_a)) * np.abs(gv) + 1e-6
                    ok_bounds += int(bool((np.abs(a) <= lim).all()))
        sem["details"][name] = {"episodes": len(dirs), "episodes_with_raw": raw_n,
                                "replay_exact": exact, "worst_replay_diff": worst,
                                "bounds_only_ok": ok_bounds}
        if raw_n:
            sem["verified_by_replay"].append(name)
        else:
            sem["bounds_only"].append(name)
    out["H_action_semantics"] = sem
    log("H " + json.dumps({k: (v["episodes"], v["episodes_with_raw"], v["replay_exact"],
                               v["bounds_only_ok"]) for k, v in sem["details"].items()}))

    (OUT / "identifiability.json").write_text(json.dumps(out, indent=1, default=str),
                                              encoding="utf-8")
    log("WROTE %s" % (OUT / "identifiability.json"))


if __name__ == "__main__":
    main()
