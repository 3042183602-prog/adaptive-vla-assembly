# M4.0 Track B - Policy-Distribution Dataset

Status: **PASS** (data: SELFTEST_ONLY)

This directory is produced by experiments/M4_0/03_belief_adaptation/b2_policy_distribution.py.
It converts Track A pi0.5 Shadow Mode trajectories into the exact Stage-0 77-D contract:

- current 15: tgt, q, act, F, Frad, Fax, Fx, Fy, Fz, contact, tilt, s_mm, hold_idx, nrows, penetr
- history 14: n_holds, n_contact, maxF, meanF_contact, first_contact_act, first_contact_tgt, slope, n_eps_done, prev_ep_maxF, prev_ep_first_contact, exposure, ep_meanF, dF, dact
- sequence 48: 8 x tgt, act, F, Frad, Fax, contact

Environment-level isolation is enforced from results/stage0/registry/environments.json.
Normalization statistics in train_feature_stats.json are fitted **only** on
split=train; the 6 test environments are rejected unless explicitly allowed.
Raw inputs are preserved byte-for-byte under raw/ and SHA256-listed in
manifest.json / SHA256SUMS.txt.

If data_status is NOT_RUN, the repository did not yet contain Track A Shadow
outputs at the requested path.  The pipeline itself was exercised end-to-end on a
clearly labelled SYNTHETIC_STAGE0_TRAIN_REPLAY_NOT_PI05_POLICY_DATA fixture under
_selftest_input/; that fixture is not scientific policy-distribution evidence.
