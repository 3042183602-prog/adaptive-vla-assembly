# G11 - B/C residual control authority

Short real-env experiment, **not part of the 20-episode A1 baseline**.

- One physical environment: original factory_hole_8mm.usd, seed 20270601.
- 25 conditions: baseline + 6 dims x 2 amplitudes x 2 signs.
- 4 real env.step per condition: 100 steps total.
- base_action = 0; one single-dim residual; corrected action goes through the same ActionBridge as B/C.
- Records residual, corrected action, EMA, controller target TCP, actual TCP, joint pos/vel, clips.
- Computes e_x and e_R = Log(R_ref^T R_actual); 6x6 influence matrix.

Run remote:

    /home/student4/IsaacLab/env_isaaclab/bin/python run_g11.py       --out-dir /home/student4/adaptive_vla_assembly/results/M4_1/g11_control_authority       --seed 20270601 --steps 4

Result summary (2026-12-07):

- dim0 -> x (2.8504 mm/unit, z cross-coupling 0.9022)
- dim1 -> y (3.9985 mm/unit)
- dim2 -> z (2.6038 mm/unit, x cross-coupling 0.8346)
- dim3/4 -> effectively zero (<0.0013 mm, <0.0005 deg); **must be shielded**
- dim5 -> yaw (1.6454 deg/unit)
- initial states identical across all conditions (max diff 0.0)
- 1/100 steps had a single env position-clip component; EMA max error 0.0

**B/C cannot use residual dim3/4 to repair tilt.** The first unfixable mode is 25*tan(theta) >
radial clearance; theta_crit = 1.1605 deg at c=506.45 um. See docs/M4.1_G11_CONTROL_AUTHORITY.md.
