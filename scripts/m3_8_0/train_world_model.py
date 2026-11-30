#!/usr/bin/env python3
"""M3.8.0 Task 3.1 - train the probabilistic world model and its controls.

Variants (all identical architecture and budget unless stated):
  main         o_t + a_t + theta      the proposed action-conditioned world model
  shuffled     o_t + a_shuffled + theta   action-outcome correspondence destroyed
  state_only   o_t only               ablation: no action, no theta
  action_only  a_t + theta            ablation: no robot state
  theta_free   o_t + a_t              ablation: no candidate environment parameter

Everything is trained on the frozen episode-level train split (70 episodes), early-stopped on the
held-out val group (0mm/5deg, 10 episodes), and never touches the test group (3mm/5deg).

Usage
  python scripts/m3_8_0/train_world_model.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "m3_8_0"))
sys.path.insert(0, str(ROOT / "models" / "m3_8_0" / "world_model"))

from world_model_dataset import build  # noqa: E402
from ensemble import TrainConfig, train_ensemble, save_ensemble, gaussian_nll  # noqa: E402

OUT = ROOT / "models" / "m3_8_0" / "world_model"
RES = ROOT / "data" / "m3_8_0" / "results" / "task3_1"

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--members", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

STATE = slice(0, 30)
ACTION = slice(30, 36)
THETA = slice(36, 38)
VIEWS = {
    "main": (STATE.start, THETA.stop, False),
    "shuffled": (STATE.start, THETA.stop, True),
    "state_only": (0, 30, False),
    "action_only": (30, 38, False),
    "theta_free": (0, 36, False),
}


def log(*xs):
    print(*xs, flush=True)


def main():
    t0 = time.time()
    data = build()
    tr, va, te = data["train"], data["val"], data["test"]
    log("DATA train=%d val=%d test=%d transitions" % (len(tr["X"]), len(va["X"]), len(te["X"])))
    RES.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"variants": {}, "cfg": {}, "dataset": {
        "train_episodes": len(tr["ids"]), "val_episodes": len(va["ids"]),
        "test_episodes": len(te["ids"]), "train_rows": int(len(tr["X"])),
        "val_rows": int(len(va["X"])), "test_rows": int(len(te["X"]))}}
    cfg = TrainConfig(epochs=args.epochs, n_members=args.members, seed=args.seed)
    manifest["cfg"] = cfg.__dict__

    rng = np.random.default_rng(12345)
    for name, (i0, i1, shuffle_action) in VIEWS.items():
        log("== training variant %s (input dim %d, action shuffled=%s)" % (name, i1 - i0,
                                                                          shuffle_action))
        Xtr = tr["X"][:, i0:i1].copy()
        Xva = va["X"][:, i0:i1].copy()
        Xte = te["X"][:, i0:i1].copy()
        Ytr, Yva, Yte = tr["Y"].copy(), va["Y"].copy(), te["Y"].copy()
        if shuffle_action:
            # destroy the correspondence between the action and the consequence it caused, while
            # keeping the marginal action distribution identical
            a0, a1 = ACTION.start - i0, ACTION.stop - i0
            for arr in (Xtr, Xva, Xte):
                perm = rng.permutation(len(arr))
                arr[:, a0:a1] = arr[perm, a0:a1]
        # normalisation from the TRAIN split only
        x_mean, x_std = Xtr.mean(0), Xtr.std(0) + 1e-8
        y_mean, y_std = Ytr.mean(0), Ytr.std(0) + 1e-8
        nz = {"x_mean": x_mean.tolist(), "x_std": x_std.tolist(),
              "y_mean": y_mean.tolist(), "y_std": y_std.tolist(),
              "input_slice": [i0, i1], "action_shuffled": bool(shuffle_action)}
        Xtr_n, Xva_n, Xte_n = ((X - x_mean) / x_std for X in (Xtr, Xva, Xte))
        Ytr_n, Yva_n, Yte_n = ((Y - y_mean) / y_std for Y in (Ytr, Yva, Yte))
        ens = train_ensemble(Xtr_n, Ytr_n, tr["ep"], Xva_n, Yva_n, cfg, log)
        # quick loss table in physical units
        tab = {}
        for split, (Xn, Yn, Yraw) in (("train", (Xtr_n, Xtr_n, Ytr)),
                                      ("val", (Xva_n, Xva_n, Yva)),
                                      ("test", (Xte_n, Xte_n, Yte))):
            Xg = {"train": Xtr_n, "val": Xva_n, "test": Xte_n}[split]
            Yg = {"train": Ytr, "val": Yva, "test": Yte}[split]
            p = ens.predict(Xg)
            mu_phys = p["mu"] * y_std + y_mean
            var_phys = p["var_total"] * (y_std ** 2)
            mu_n = (mu_phys - y_mean) / y_std
            var_n = var_phys / (y_std ** 2)
            nll = float(gaussian_nll(torch.as_tensor(mu_n), torch.as_tensor(var_n),
                                     torch.as_tensor((Yg - y_mean) / y_std)).mean())
            rmse = float(np.sqrt(((mu_phys - Yg) ** 2).mean()))
            tab[split] = {"nll_normalised": nll, "rmse_physical_mean_over_components": rmse}
        save_ensemble(ens, OUT / name, nz, {"loss_table": tab,
                                           "dataset": manifest["dataset"]})
        sha = hashlib.sha256((OUT / name / "members.pt").read_bytes()).hexdigest()
        manifest["variants"][name] = {"input_dim": i1 - i0, "loss_table": tab,
                                      "members_pt_sha256": sha,
                                      "dir": str((OUT / name).relative_to(ROOT))}
        log("   %-12s train_nll=%.4f val_nll=%.4f test_nll=%.4f | rmse train/val/test = "
            "%.3f / %.3f / %.3f"
            % (name, tab["train"]["nll_normalised"], tab["val"]["nll_normalised"],
               tab["test"]["nll_normalised"],
               tab["train"]["rmse_physical_mean_over_components"],
               tab["val"]["rmse_physical_mean_over_components"],
               tab["test"]["rmse_physical_mean_over_components"]))

    (RES / "train_manifest.json").write_text(json.dumps(manifest, indent=1, default=str),
                                            encoding="utf-8")
    log("WROTE %s (%.1f s)" % (RES / "train_manifest.json", time.time() - t0))


if __name__ == "__main__":
    main()
