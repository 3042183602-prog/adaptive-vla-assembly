#!/usr/bin/env python3
"""M3.5: offline GRU hidden-state verification between a probe and a takeover run.

The hidden state of the frozen VLA-BC evolves purely from the observation stream:

    x_t = [ vis_enc(v_t) , proprio_enc(p_t) ]      h_t = GRU(x_t, h_{t-1}),  h_{-1} = 0

so it can be reconstructed exactly **if** the per-step visual tokens were dumped
(--dump-visual) together with the proprio vector that is already recorded. This script

  1. rebuilds h_t for the probe run and for the takeover run of the same seed,
  2. reports the max |h| difference at every step up to the takeover step,
  3. reports the resulting action difference a(h_probe) - a(h_takeover) at the trigger,
  4. and says explicitly when the visual stream is missing (then the check is impossible).

Usage:
  python scripts/m3_5_hidden_state_check.py --probe data/m3_5/raw/m35v2p/bc/... --takeover ...
  python scripts/m3_5_hidden_state_check.py --root data/m3_5/raw --probe-tag m35h_probe --takeover-tag m35h_takeover
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))
from m3_3_policy import PolicyConfig, build_policy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(ROOT / "data" / "m3_5" / "raw"))
ap.add_argument("--probe-tag", default="m35h_probe")
ap.add_argument("--takeover-tag", default="m35h_takeover")
ap.add_argument("--base-ckpt", default=str(ROOT / "models" / "m3_3_2" / "final_policy" / "ckpt.pt"))
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--out", default=str(ROOT / "data" / "m3_5" / "results" / "hidden_state_check.json"))
a = ap.parse_args()

ck = torch.load(a.base_ckpt, map_location="cpu", weights_only=False)
model = build_policy(PolicyConfig(**ck["config"]))
model.load_state_dict(ck["state_dict"])
model.eval().to(a.device)
ext = ck.get("proprio_ext", "none")


def load(tag):
    out = {}
    for d in sorted(glob.glob("%s/%s/bc/*/seed_*" % (a.root, tag))):
        d = Path(d)
        meta = json.loads((d / "meta.json").read_text())
        with np.load(d / "arrays.npz") as z:
            proprio = np.asarray(z["proprio"], dtype=np.float32)
            priv = np.asarray(z["privileged"], dtype=np.float32)
            online_h = np.asarray(z["hidden"], dtype=np.float32) if "hidden" in z else None
        vis_path = d / "visual.npz"
        vis = None
        if vis_path.is_file():
            with np.load(vis_path) as zv:
                vis = np.asarray(zv["visual"], dtype=np.float16)
        prop33 = np.concatenate([proprio, priv[:, 21:24]], axis=1).astype(np.float32) if ext == "rel_pos" else proprio
        out[(int(meta["xy_mm"]), int(meta["tilt_deg"]), int(meta["seed"]))] = {
            "dir": str(d), "meta": meta, "proprio33": prop33, "vis": vis,
            "takeover_step": int(meta.get("takeover_step", -1))}
    return out


@torch.no_grad()
def hidden_states(ep):
    """Return (T, H) hidden states, or None when the visual stream was not dumped."""
    if ep["vis"] is None:
        return None
    vis = torch.tensor(ep["vis"][None].float(), device=a.device)
    prop = torch.tensor(ep["proprio33"][None], device=a.device)
    h = torch.zeros(1, model.cfg.gru_hidden, device=a.device)
    hs = []
    for t in range(prop.shape[1]):
        x = model.encode_step(vis[:, t], prop[:, t])
        h = model.gru(x, h)
        hs.append(h[0].clone())
    return torch.stack(hs, 0)


probe, take = load(a.probe_tag), load(a.takeover_tag)
rows = []
for key in sorted(set(probe) & set(take)):
    p, t = probe[key], take[key]
    hp, ht = hidden_states(p), hidden_states(t)
    row = {"group": "xy%02dmm_tilt%02ddeg" % (key[0], key[1]), "seed": key[2],
           "takeover_step": t["takeover_step"],
           "visual_dumped_probe": p["vis"] is not None,
           "visual_dumped_takeover": t["vis"] is not None}
    if hp is None or ht is None:
        row["hidden_check"] = "IMPOSSIBLE: per-step visual tokens were not dumped"
        rows.append(row)
        continue
    n = min(len(hp), len(ht), (t["takeover_step"] + 1) if t["takeover_step"] >= 0 else len(hp))
    diff = (hp[:n] - ht[:n]).abs()
    row["steps_compared"] = int(n)
    row["hidden_max_abs_diff"] = float(diff.max())
    row["hidden_max_rel_diff"] = float((diff.max() / hp[:n].abs().max().clamp_min(1e-9)).item())
    if t["takeover_step"] >= 0:
        k = t["takeover_step"]
        with torch.no_grad():
            xp = model.encode_step(torch.tensor(p["vis"][k][None].float(), device=a.device),
                                   torch.tensor(p["proprio33"][k][None], device=a.device))
            xt = model.encode_step(torch.tensor(t["vis"][k][None].float(), device=a.device),
                                   torch.tensor(t["proprio33"][k][None], device=a.device))
            ap_ = model.denormalize_action(model.actor(torch.cat([hp[k][None], xp], -1)))[0]
            at_ = model.denormalize_action(model.actor(torch.cat([ht[k][None], xt], -1)))[0]
        row["action_diff_at_trigger"] = float((ap_ - at_).abs().max())
    row["hidden_check"] = "verified" if row["hidden_max_abs_diff"] < 1e-6 else "MISMATCH"
    rows.append(row)

ok = all(r.get("hidden_check") == "verified" for r in rows) if rows else False
res = {"probe_tag": a.probe_tag, "takeover_tag": a.takeover_tag, "pairs": len(rows),
       "hidden_states_identical": ok, "rows": rows}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps({k: res[k] for k in ("pairs", "hidden_states_identical")}))
for r in rows:
    print(r["group"], "seed", r["seed"], "->", r.get("hidden_check"),
          "maxabs=%.3e" % r.get("hidden_max_abs_diff", float("nan")),
          "act_diff=%.3e" % r.get("action_diff_at_trigger", float("nan")))
print("WROTE", a.out)
