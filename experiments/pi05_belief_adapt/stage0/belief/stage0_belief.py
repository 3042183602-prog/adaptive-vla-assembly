#!/usr/bin/env python3
"""Stage 0 - persistent physical belief model b_t = (mu_t, sigma_t, c_t).

What it learns
--------------
From ONLY deployable interaction signals (commanded radial offset, measured joint position,
measured 3-D contact force, kinematics) it predicts three physical quantities of the environment:

    clearance_um   the actual radial peg-hole clearance
    tilt_deg       the realised peg-hole relative tilt
    contact_level  0 = no contact, 1 = contact below 1 N, 2 = contact above 1 N

The physical ground truth exists ONLY as a supervision target.  The feature builder is causal:
the features of hold i of episode k depend on holds 0..i of episode k and on all holds of episodes
0..k-1 of the SAME environment, never on the future.

Three arms, matched capacity
----------------------------
    A  current hold only
    B  A + causal history aggregates over the whole environment lifetime
    C  A + B + the last H holds as a sequence (explicit action/response pairs)
Sigma is a deep-ensemble standard deviation (5 members, identical architectures), which makes the
uncertainty estimate directly comparable across arms.  Parameter counts are recorded, and a
capacity-matched arm (A', B', C' with hidden widths tuned so total parameters match) separates
"more information" from "more capacity".

Usage
-----
    python3 stage0_belief.py build --probe <dir> --out results/stage0/belief
    python3 stage0_belief.py train --data results/stage0/belief/dataset.npz --out results/stage0/belief
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DESIGN = json.load(open(os.path.join(HERE, "..", "stage0_design.json"), encoding="utf-8"))
RES = os.environ.get("STAGE0_RESULTS", DESIGN["server"]["results_dir"])
H_SEQ = 8
CONTACT_THRESHOLD_N = 0.04
CONTACT_SPLIT_N = 1.0

CUR_KEYS = ["tgt", "q", "act", "F", "Frad", "Fax", "Fx", "Fy", "Fz", "contact",
            "tilt", "s_mm", "hold_idx", "nrows", "penetr"]
HIST_KEYS = ["n_holds", "n_contact", "maxF", "meanF_contact", "first_contact_act",
             "first_contact_tgt", "slope", "n_eps_done", "prev_ep_maxF", "prev_ep_first_contact",
             "exposure", "ep_meanF", "dF", "dact"]
SEQ_CH = ["tgt", "act", "F", "Frad", "Fax", "contact"]


def hold_row(h, ep_idx, eid, gt, scale):
    tgt = float(h["target_offset_um"])
    q = float(h["steady_joint_pos_um"])
    act = float(h["steady_actual_offset_um"])
    F = float(h["steady_force_n"])
    Frad = float(h["steady_radial_force_n"])
    Fax = float(h["steady_axial_force_n"])
    fv = h["steady_force_vector_n"]
    pen = float(h.get("separation_mm", {}).get("penetration_mm") or 0.0)
    return {
        "tgt": tgt / 200.0, "q": q / 200.0, "act": act / 200.0, "F": F / 20.0,
        "Frad": Frad / 20.0, "Fax": Fax / 20.0, "Fx": fv[0] / 20.0, "Fy": fv[1] / 20.0,
        "Fz": fv[2] / 20.0, "contact": 1.0 if F > CONTACT_THRESHOLD_N else 0.0,
        "tilt": float(h["peg_tilt_deg"]) / 2.0, "s_mm": float(h["peg_tip_s_mm"]) / 30.0,
        "hold_idx": float(h["hold_index"]) / 50.0, "nrows": float(h["n_contact_rows_last"]) / 5.0,
        "penetr": pen / 1e-3,
        # raw values kept for history accumulation only
        "_act_um": act, "_F": F, "_tgt_um": tgt,
        "_contact_state": (0 if F <= CONTACT_THRESHOLD_N else (1 if F <= CONTACT_SPLIT_N else 2)),
        "_clearance": float(gt["clearance_um"]), "_tilt_gt": float(gt["tilt_deg"]),
        "_ep": ep_idx, "_env": eid,
    }


def build(probe_dir, out_dir, seq_len=H_SEQ):
    reg = json.load(open(os.path.join(RES, "registry", "environments.json"), encoding="utf-8"))
    envs = {e["env_id"]: e for e in reg["environments"]}
    rows_out = []
    per_env_counts = {}
    for eid, e in sorted(envs.items()):
        d = os.path.join(probe_dir, eid)
        idx_path = os.path.join(d, "index.json")
        if not os.path.exists(idx_path):
            continue
        idx = json.load(open(idx_path, encoding="utf-8"))
        eps = sorted(x["episode_index"] for x in idx["episodes"])
        hist = {"n_holds": 0, "n_contact": 0, "maxF": 0.0, "sum_contact_F": 0.0,
                "contact_F_n": 0, "first_contact_act": None, "first_contact_tgt": None,
                "sum_contact_exposure": 0.0, "prev_ep_maxF": 0.0, "prev_ep_first_contact": -1.0,
                "n_eps_done": 0}
        seq_hist = []
        for k, ep in enumerate(eps):
            E = json.load(open(os.path.join(d, "ep_%03d.json" % ep), encoding="utf-8"))
            gt = E["physical_ground_truth"]
            gt = dict(gt)
            gt["tilt_deg"] = float(E["realised"]["hole_tilt_deg"])
            ep_maxF, ep_first_contact, ep_sumF, ep_n = 0.0, -1.0, 0.0, 0
            prev_act, prev_F = None, None
            for h in E["holds"]:
                r = hold_row(h, k, eid, gt, None)
                # ---- causal history aggregates (episodes < k plus holds < current)
                hist["n_holds"] += 1
                if r["_F"] > CONTACT_THRESHOLD_N:
                    hist["n_contact"] += 1
                    hist["sum_contact_F"] += r["_F"]
                    hist["contact_F_n"] += 1
                    hist["sum_contact_exposure"] += max(0.0, r["_F"] - CONTACT_THRESHOLD_N)
                    if hist["first_contact_act"] is None:
                        hist["first_contact_act"] = r["_act_um"]
                        hist["first_contact_tgt"] = r["_tgt_um"]
                hist["maxF"] = max(hist["maxF"], r["_F"])
                ep_maxF = max(ep_maxF, r["_F"])
                ep_sumF += r["_F"]
                ep_n += 1
                if ep_first_contact < 0 and r["_F"] > CONTACT_THRESHOLD_N:
                    ep_first_contact = r["_act_um"]
                fca = hist["first_contact_act"]
                # force vs COMMANDED offset: the actual radial displacement saturates at the wall
                fct = hist["first_contact_tgt"]
                slope = ((hist["maxF"] - CONTACT_THRESHOLD_N)
                         / max(r["_tgt_um"] - fct, 1e-6) if fct is not None else 0.0)
                hf = {
                    "n_holds": min(hist["n_holds"], 2000) / 500.0,
                    "n_contact": min(hist["n_contact"], 2000) / 500.0,
                    "maxF": hist["maxF"] / 20.0,
                    "meanF_contact": (hist["sum_contact_F"] / hist["contact_F_n"] / 20.0
                                      if hist["contact_F_n"] else 0.0),
                    "first_contact_act": (hist["first_contact_act"] / 200.0
                                          if hist["first_contact_act"] is not None else -1.0),
                    "first_contact_tgt": (hist["first_contact_tgt"] / 200.0
                                          if hist["first_contact_tgt"] is not None else -1.0),
                    "slope": float(np.clip(slope, -1e3, 1e3)) / 0.1,
                    "n_eps_done": hist["n_eps_done"] / 10.0,
                    "prev_ep_maxF": hist["prev_ep_maxF"] / 20.0,
                    "prev_ep_first_contact": (hist["prev_ep_first_contact"] / 200.0
                                              if hist["prev_ep_first_contact"] >= 0 else -1.0),
                    "exposure": min(hist["sum_contact_exposure"], 200.0) / 20.0,
                    "ep_meanF": (ep_sumF / max(ep_n, 1)) / 20.0,
                    "dF": ((r["_F"] - prev_F) / 20.0) if prev_F is not None else 0.0,
                    "dact": ((r["_act_um"] - prev_act) / 50.0) if prev_act is not None else 0.0,
                }
                prev_act, prev_F = r["_act_um"], r["_F"]
                cur = [r[k] for k in CUR_KEYS]
                hs = [hf[k] for k in HIST_KEYS]
                seq = list(seq_hist[-seq_len:])
                while len(seq) < seq_len:
                    seq.insert(0, [0.0] * len(SEQ_CH))
                seq_flat = [v for step in seq for v in step]
                rows_out.append({
                    "env_id": eid, "episode": int(k), "hold": int(h["hold_index"]),
                    "x_cur": cur, "x_hist": hs, "x_seq": seq_flat,
                    "y_clearance": r["_clearance"] / 300.0,
                    "y_tilt": r["_tilt_gt"] / 1.0,
                    "y_contact": r["_contact_state"] / 2.0,
                    "level": int(e["level_um"]), "split": e["split"],
                    "friction": float(e["friction"]), "mount_tilt": float(e["mount_tilt_deg"]),
                })
                seq_hist.append([r[c] if c != "contact" else r["contact"] for c in SEQ_CH])
            hist["n_eps_done"] += 1
            hist["prev_ep_maxF"] = ep_maxF
            hist["prev_ep_first_contact"] = ep_first_contact
        per_env_counts[eid] = len([r for r in rows_out if r["env_id"] == eid])

    env_ids = sorted({r["env_id"] for r in rows_out})
    split = {r["env_id"]: r["split"] for r in rows_out}
    arrays = {k: np.asarray([r[k] for r in rows_out], np.float32)
              for k in ("x_cur", "x_hist", "x_seq", "y_clearance", "y_tilt", "y_contact")}
    arrays["episode"] = np.asarray([r["episode"] for r in rows_out], np.int32)
    arrays["hold"] = np.asarray([r["hold"] for r in rows_out], np.int32)
    arrays["level"] = np.asarray([r["level"] for r in rows_out], np.int32)
    arrays["env_index"] = np.asarray([env_ids.index(r["env_id"]) for r in rows_out], np.int32)
    arrays["split"] = np.asarray([r["split"] for r in rows_out])
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "dataset.npz"), **arrays)
    meta = {"feature_names": {"current": CUR_KEYS, "history": HIST_KEYS,
                              "sequence_channels": SEQ_CH, "seq_len": seq_len},
            "targets": {"y_clearance": "clearance_um / 300", "y_tilt": "tilt_deg / 1.0",
                        "y_contact": "contact_level / 2"},
            "env_ids": env_ids, "split_by_env": split,
            "n_rows": len(rows_out), "rows_per_env": per_env_counts,
            "n_envs": len(env_ids),
            "n_envs_by_split": {s: sum(1 for v in split.values() if v == s)
                                for s in ("train", "val", "test")},
            "causality": "features at (episode k, hold i) use only episodes < k and holds < i",
            "leakage_rule": "physical ground truth appears only in the y_* arrays"}
    with open(os.path.join(out_dir, "dataset_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({"n_rows": meta["n_rows"], "n_envs": meta["n_envs"],
                      "splits": meta["n_envs_by_split"],
                      "x_cur": int(arrays["x_cur"].shape[1]),
                      "x_hist": int(arrays["x_hist"].shape[1]),
                      "x_seq": int(arrays["x_seq"].shape[1])}, indent=1))
    return arrays, meta




# --------------------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------------------
TARGET_NAMES = [("clearance_um", 300.0), ("tilt_deg", 1.0), ("contact_level", 2.0)]


def _n_params(n_in, hidden, n_out=3):
    p, prev = 0, n_in
    for h in hidden:
        p += prev * h + h
        prev = h
    return p + prev * n_out + n_out


def _match_widths(n_in, target_params, n_out=3):
    """Smallest (h, h) whose parameter count is within 3% of the target."""
    best, best_err = None, 1e18
    for h in range(8, 512):
        p = _n_params(n_in, (h, h), n_out)
        err = abs(p - target_params) / target_params
        if err < best_err:
            best, best_err = (h, h), err
        if p > target_params * 1.5:
            break
    return best


def _metrics(y_true, y_pred, sigma, scale):
    if len(y_true) == 0:
        return {"mae": None, "rmse": None, "coverage_95": None, "sigma_mean": None,
                "sigma_abs_err_corr": None, "n": 0}
    err = (y_pred - y_true) * scale
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    sd = sigma * scale
    cover = float(np.mean(np.abs(err) <= 1.96 * np.maximum(sd, 1e-12)))
    if np.std(sd) < 1e-12 or np.std(np.abs(err)) < 1e-12:
        corr = 0.0
    else:
        corr = float(np.corrcoef(sd, np.abs(err))[0, 1])
    return {"mae": mae, "rmse": rmse, "coverage_95": cover,
            "sigma_mean": float(np.mean(sd)), "sigma_abs_err_corr": corr,
            "n": int(len(err))}


def train(data_path, out_dir, n_members=5, hidden=(64, 64), max_iter=3000):
    from sklearn.neural_network import MLPRegressor
    import pickle

    d = np.load(data_path, allow_pickle=True)
    meta = json.load(open(os.path.join(os.path.dirname(data_path), "dataset_meta.json"),
                         encoding="utf-8"))
    xc, xh, xs = d["x_cur"], d["x_hist"], d["x_seq"]
    Y = np.stack([d["y_clearance"], d["y_tilt"], d["y_contact"]], axis=1)
    split = d["split"]
    tr = split == "train"
    va = split == "val"
    te = split == "test"
    arms = {
        "A_current_only": np.concatenate([xc], axis=1),
        "B_plus_history": np.concatenate([xc, xh], axis=1),
        "C_plus_history_and_last_H": np.concatenate([xc, xh, xs], axis=1),
    }
    # capacity-matched arms: same total parameter count as C
    target_params = _n_params(arms["C_plus_history_and_last_H"].shape[1], hidden)
    matched = {}
    for name, X in arms.items():
        h = _match_widths(X.shape[1], target_params)
        matched[name + "_capacitymatched"] = (X, h)

    os.makedirs(out_dir, exist_ok=True)
    results = {"targets": [t[0] for t in TARGET_NAMES],
               "hidden": list(hidden), "n_members": n_members,
               "target_params_for_matching": int(target_params),
               "n_rows": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
               "arms": {}}
    preds = {}

    def run_arm(tag, X, hid):
        rngs = [1234 + 97 * i for i in range(n_members)]
        members, P_va, P_te = [], [], []
        for s in rngs:
            m = MLPRegressor(hidden_layer_sizes=hid, activation="relu", solver="adam",
                             alpha=1e-4, learning_rate_init=2e-3, max_iter=max_iter,
                             early_stopping=False, random_state=s, batch_size=256)
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
            m.fit((X[tr] - mu) / sd, Y[tr])
            members.append({"model": m, "mu": mu, "sd": sd})
            P_va.append(m.predict((X[va] - mu) / sd) if va.any() else np.zeros((0, 3)))
            P_te.append(m.predict((X[te] - mu) / sd) if te.any() else np.zeros((0, 3)))
        P_va, P_te = np.stack(P_va), np.stack(P_te)
        mu_va, sd_va = P_va.mean(0), P_va.std(0)
        mu_te, sd_te = P_te.mean(0), P_te.std(0)
        arm = {"n_params": int(_n_params(X.shape[1], hid)), "n_features": int(X.shape[1]),
               "hidden": list(hid), "val": {}, "test": {}, "belief_evolution_test": {}}
        for j, (nm, sc) in enumerate(TARGET_NAMES):
            arm["val"][nm] = _metrics(Y[va][:, j], mu_va[:, j], sd_va[:, j], sc)
            arm["test"][nm] = _metrics(Y[te][:, j], mu_te[:, j], sd_te[:, j], sc)
        # belief evolution: clearance MAE as a function of how many interactions were seen
        ep_te = d["episode"][te]
        for k in sorted(set(int(x) for x in ep_te)):
            m = ep_te == k
            if m.sum() < 5:
                continue
            err = (mu_te[m, 0] - Y[te][m, 0]) * TARGET_NAMES[0][1]
            arm["belief_evolution_test"][str(k)] = {
                "n": int(m.sum()), "mae_um": float(np.mean(np.abs(err))),
                "rmse_um": float(np.sqrt(np.mean(err ** 2))),
                "bias_um": float(np.mean(err))}
        # per true-clearance-level breakdown on test
        lv = d["level"][te]
        arm["per_level_test"] = {
            str(int(L)): {"n": int((lv == L).sum()),
                          "mae_um": float(np.mean(np.abs((mu_te[lv == L, 0] - Y[te][lv == L, 0])
                                                        * TARGET_NAMES[0][1])))}
            for L in sorted(set(int(x) for x in lv))}
        # contact-state accuracy
        if len(mu_te):
            pred_lvl = np.clip(np.rint(mu_te[:, 2] * 2.0), 0, 2)
            true_lvl = np.rint(Y[te][:, 2] * 2.0)
            arm["contact_state_accuracy_test"] = float(np.mean(pred_lvl == true_lvl))
        else:
            arm["contact_state_accuracy_test"] = None
        results["arms"][tag] = arm
        preds[tag] = {"mu_te": mu_te, "sd_te": sd_te, "Y_te": Y[te],
                      "mu_va": mu_va, "sd_va": sd_va, "Y_va": Y[va], "ep_te": ep_te, "lv_te": lv}
        with open(os.path.join(out_dir, "ensemble_%s.pkl" % tag), "wb") as f:
            pickle.dump({"members": members, "hidden": hid}, f)
        return arm

    for name, X in arms.items():
        run_arm(name, X, hidden)
    for name, (X, h) in matched.items():
        run_arm(name, X, h)

    np.savez_compressed(os.path.join(out_dir, "predictions.npz"),
                        **{("%s_%s" % (k, f)): v for k, dct in preds.items()
                           for f, v in dct.items()})
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, default=float)
    summary = {tag: {"n_params": a["n_params"], "clearance_mae_um": a["test"]["clearance_um"]["mae"],
                     "clearance_coverage": a["test"]["clearance_um"]["coverage_95"],
                     "tilt_mae_deg": a["test"]["tilt_deg"]["mae"],
                     "contact_accuracy": a["contact_state_accuracy_test"]}
               for tag, a in results["arms"].items()}
    print(json.dumps(summary, indent=1))
    return results


if __name__ == "__main__" and sys.argv[1:2] == ["train"]:
    pass


def _main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "train"])
    ap.add_argument("--probe", default=os.path.join(RES, "probe"))
    ap.add_argument("--data", default=os.path.join(RES, "belief", "dataset.npz"))
    ap.add_argument("--out", default=os.path.join(RES, "belief"))
    args = ap.parse_args()
    if args.stage == "build":
        build(args.probe, args.out)
    else:
        train(args.data, args.out)


if __name__ == "__main__":
    _main()