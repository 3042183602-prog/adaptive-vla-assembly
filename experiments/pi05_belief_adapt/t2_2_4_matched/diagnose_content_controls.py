#!/usr/bin/env python3
"""T2.2.4 diagnostic: does the trained history model actually use history?

This uses the VALIDATION fold only (never test) and changes only the token
content at inference time.  Four combinations are scored for each seed:

  A weights + repeat-current content  (the trained A condition)
  A weights + real-history content    (out-of-distribution for A)
  B weights + repeat-current content  (B weights forced onto A's content)
  B weights + real-history content    (the trained B condition)

If B weights + history beats B weights + repeat-current, the trained B model is
demonstrably using the history content; it is not ignoring the GRU input.
This diagnostic is not used for model selection.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from t2_2_4_common import (MODEL_A, MODEL_B, MODEL_NAMES, eval_loss, fold_from_npz,
                           make_model)

T22 = os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_2_pretrain")
OUTDIR = os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_4_matched")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(T22, "dataset.npz"))
    ap.add_argument("--out-dir", default=OUTDIR)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()
    torch.set_num_threads(8)
    z = np.load(args.data)
    val = fold_from_npz(z, "val")
    rows = []
    for seed in args.seeds:
        for name in MODEL_NAMES:
            ckpt = os.path.join(args.out_dir, "checkpoints", "%s_seed%d.pt" % (name, seed))
            model = make_model(name)
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
            for use_history in (False, True):
                model.use_history = bool(use_history)
                loss = eval_loss(model, val, batch_size=512, device="cpu")
                rows.append({
                    "seed": int(seed), "weights": name,
                    "content": "history" if use_history else "repeat_current",
                    "val_mse_normalized": float(loss),
                })
            del model
    out = {"stage": "T2.2.4_history_content_control", "fold": "validation",
           "test_used": False, "rows": rows}
    for seed in args.seeds:
        rr = {r["content"]: r["val_mse_normalized"] for r in rows
              if r["seed"] == seed and r["weights"] == MODEL_B}
        out.setdefault("b_weights_delta_history_minus_repeat_current", {})[str(seed)] = (
            rr["history"] - rr["repeat_current"]
        )
    out["interpretation"] = ("Negative B delta means B weights do better with real history than with "
                             "current-token repetition on validation; this confirms the history path is "
                             "used even though test gains are not significant.")
    path = os.path.join(args.out_dir, "history_content_controls.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print("[write] %s" % path)


if __name__ == "__main__":
    main()
