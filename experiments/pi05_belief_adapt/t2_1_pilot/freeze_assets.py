import hashlib, json, os
OUT = "/home/student4/results/t2_1_pilot"
A = "/home/student4/experiments/pi05_belief_adapt/t2_1_pilot/assets"
PEG_R = 0.007986/2
LV = {"tight": 20e-6, "nominal": 57e-6, "loose": 150e-6}
met = json.load(open(os.path.join(OUT, "final_metrology.json")))
rep = {"freeze_version": "t2_1_pilot/v1-frozen", "peg_radius_m": PEG_R, "assets": {}}
for lvl, cl in LV.items():
    p = os.path.join(A, "hole_pilot_%s.usd" % lvl)
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    rep["assets"][lvl] = {
        "path": p, "sha256": h, "bytes": os.path.getsize(p),
        "nominal_clearance_m": cl, "nominal_clearance_um": cl*1e6,
        "nominal_bore_radius_m": PEG_R + cl,
        "measured_min_passable_radius_m": met[lvl]["r_min_m"],
        "measured_clearance_from_r_min_um": met[lvl]["clearance_from_r_min_um"],
        "equivalent_nominal_clearance_um": met[lvl]["corrected_r_min_um"],
        "discretisation_factor_cos_pi_128": met[lvl]["facet_factor_cos_pi_128"],
        "error_um": met[lvl]["error_corrected_min_um"],
        "note": "measured_min_passable_radius is the INSCRIBED radius of the 128-gon bore; "
                "equivalent_nominal_clearance divides the facet factor out. These two are kept "
                "separate on purpose and must not be mixed."}
rep["usage"] = "read only from here on; any modification invalidates this freeze"
json.dump(rep, open(os.path.join(OUT, "asset_freeze.json"), "w"), indent=1)
for lvl, v in rep["assets"].items():
    print(lvl, v["sha256"][:16], v["bytes"], "nominal_um", v["nominal_clearance_um"],
          "measured_min_um", round(v["measured_clearance_from_r_min_um"],2),
          "equiv_nominal_um", round(v["equivalent_nominal_clearance_um"],2))

