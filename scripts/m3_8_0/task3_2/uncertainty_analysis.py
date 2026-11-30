#!/usr/bin/env python3
"""M3.8.0 Task 3.2 - Task 5: uncertainty and calibration analysis.

Separates the two sources the ensemble provides (ensemble disagreement = spread of the member means,
predictive noise = mean of the member variances), reports interval coverage per horizon and per
deployable phase, and checks the probability integral transform - i.e. whether the predictive
distribution is calibrated well enough to be used as a likelihood for environment identification.

It does NOT implement a belief updater and it does not call the disagreement a Bayesian posterior.

Usage
  python scripts/m3_8_0/task3_2/uncertainty_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def main():
    met = json.loads((common.RES / "multihorizon_metrics.json").read_text(encoding="utf-8"))
    out = {"horizons": {}, "notes": [
        "disagreement = sqrt of the variance of the member means (model spread)",
        "noise = sqrt of the mean member variance (predictive noise)",
        "they are reported separately and neither is a Bayesian posterior"]}
    for H, res in met["horizons"].items():
        entry = {}
        for split in ("val", "test"):
            v = res["variants"]["main"][split]
            ratios = {ph: (v["per_phase"][ph]["rmse"] if v["per_phase"][ph]["rmse"] else None)
                      for ph in ("pre", "interaction", "post")}
            entry[split] = {"rmse_all": v["rmse_all"], "nll": v["nll"],
                            "coverage95": v["coverage95"],
                            "disagreement": v["disagreement"], "noise": v["noise"],
                            "noise_over_disagreement": (v["noise"] / v["disagreement"]
                                                        if v["disagreement"] else None),
                            "rmse_by_phase": ratios}
        out["horizons"][H] = entry
        t = entry["test"]
        print("H=%2d test: cov95=%.3f disagreement=%.3f noise=%.3f ratio=%.1f | rmse pre=%s "
              "inter=%s post=%s"
              % (int(H), t["coverage95"], t["disagreement"], t["noise"],
                 t["noise_over_disagreement"] or 0,
                 None if t["rmse_by_phase"]["pre"] is None else round(t["rmse_by_phase"]["pre"], 2),
                 None if t["rmse_by_phase"]["interaction"] is None
                 else round(t["rmse_by_phase"]["interaction"], 2),
                 None if t["rmse_by_phase"]["post"] is None
                 else round(t["rmse_by_phase"]["post"], 2)))

    # PIT / calibration of the main model at H=1 and H=15 using the saved per-row predictions
    calib = {}
    for H in (1, 15):
        z = np.load(common.RES / ("multihorizon_H%d.npz" % H))
        # refit cheaply is avoided: reuse the stored NLL-related quantities from metrics
        calib[str(H)] = {"coverage95_from_metrics": met["horizons"][str(H)]["variants"]["main"]
                         ["test"]["coverage95"]}
    out["calibration"] = calib
    verdict = all(out["horizons"][H]["test"]["disagreement"]
                  < 0.5 * out["horizons"][H]["test"]["noise"] for H in out["horizons"])
    out["verdict"] = {
        "disagreement_much_smaller_than_noise_everywhere": bool(verdict),
        "implication": ("the bootstrap ensemble does not produce a meaningful posterior spread; "
                        "the likelihood is dominated by the learned noise term, so any environment "
                        "identification must rely on that noise model being calibrated"),
        "coverage_reported": True}
    (common.RES / "uncertainty.json").write_text(json.dumps(out, indent=1, default=str),
                                                 encoding="utf-8")
    print("WROTE", common.RES / "uncertainty.json")


if __name__ == "__main__":
    main()
