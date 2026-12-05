# Negative-results synthesis: M3.11.1, M3.12.0, M3.12.1, M3.12.2

Scope: simulation only. M3.11.1 and M3.12.0 re-analyse the M3.11.0 120-episode dataset; M3.12.1 and M3.12.2 collect new simulation episodes. PPO, VLA-BC and the arm-C predictor were frozen and hash-verified in every stage. Citations use report section numbers; CA = docs/M3.12.2_CONTROL_AUDIT.md; PR = the stage preregistration (M3.12.2 PR = configs/m3_12_2/preregistration.yaml).

## A. Inherited facts (established, with numbers)

### A1. M3.11.1 - innovation-driven belief updating over theta

Question (PR, configs/m3_11_1/preregistration.yaml): "Can the prediction innovation that M3.11.0 showed to be informative be turned into a calibrated, time-updating probability belief over the environment angle theta, using only deployable information?"

Protocol: no new simulation data; M3.11.0 formal set of 120 episodes, 149 samples per episode at 15 Hz (9.93 s), 145 valid steps per episode. Splits 60 train / 60 test, evaluated in both directions (A->B, B->A); 5-fold CV stratified by tilt band inside the training block only; 25 epochs, seeds 0,1,2; replay stride 2, 75 replay steps; 100 shuffled-innovation draws; episode-level paired bootstrap with 5000 resamples. Inputs: 2-D bore axis theta; 20-D online innovation (5 components x h in {1,4,8,15}); context = joint velocities, applied action, observer outcome; GRU hidden 16.

Headline results (final posterior, 60 held-out episodes per direction; M3.11.1 s3.1):
| method | A->B 2-D RMSE (deg) | relative | B->A 2-D RMSE (deg) | relative |
|---|---:|---:|---:|---:|
| B observer (geometric) | 0.429 | baseline | 0.467 | baseline |
| C history (context, no innovation) | 0.285 | +40.7% | 0.359 | +43.6% |
| D innovation (primary) | 0.279 | +41.8% | 0.348 | +47.1% |
| E zero innovation | 0.272 | +44.0% | 0.346 | +45.5% |
| F shuffled innovation (100 draws) | 0.272 | +42.5% | 0.360 | +38.1% |
| G full 20-D innovation | 0.271 | +43.2% | 0.336 | +46.2% |

Raw D/observer ratios: -34.9% (A->B), -25.4% (B->A). Direction error: 8.36 -> 4.47 deg (A->B), 8.73 -> 2.96 deg (B->A). Amplitude error: 0.243 -> 0.159 deg and 0.210 -> 0.128 deg. Statistical test: episode-level paired bootstrap 5000, 95% CI; D CIs [-0.197,-0.139] and [-0.205,-0.146] (relative-improvement scale). No p-values are reported for these endpoint comparisons; inference is the 95% CI. Gates: 0 BLOCKED, 1 PASS, 2 FAIL, 3 FAIL, 4 PASS, 5 BLOCKED. Final verdict PARTIAL (s3.6).

Controls and attribution: D vs E A->B = +0.0090 deg (D worse), CI [+0.0024,+0.0158]; D vs E B->A = -0.0058 deg, CI [-0.0148,+0.0027]. D vs F A->B = +0.0029 deg, CI [-0.0113,+0.0174]; D vs F B->A = -0.0336 deg, CI [-0.0452,-0.0217]. Every innovation subset, including the empty set, lands in a 39.8-47.1% band (s3.2). Privileged-outcome upper bound: +44.96% / +40.46%, versus deployable +41.79% / +47.10% (s2b; Q1 rounds these to +45.0% / +40.5%). The improvement is attributed to deployable context, not the innovation.

Evidence structure and calibration: within-episode lag-1/4/8 autocorrelation of insertion-depth innovation = 0.998 / 0.967 / 0.909; 1 contiguous evidence block per episode (median = min = max); 0/120 episodes have >=2 time-separated evidence blocks; 145 valid steps are one measurement, not 145 independent observations (s1). 90% coverage: observer 0.367 (A->B) / 0.550 (B->A); D 0.967 / 0.983. 50% coverage: D 0.800 / 0.900. Pre-registered targets: 0.85-0.95 and 0.40-0.60. Gate 2 FAIL. Posterior moved at 420 (A->B) and 437 (B->A) replay steps, i.e. 9.5% / 9.8%, and was frozen for 62-65 of 75 replay steps; Gate 5 BLOCKED.

### A2. M3.12.0 - frequency-response analysis

Question/hypothesis (s1; PR): the near-unit autocorrelation measured by M3.11.1 "may be a static offset hiding a dynamic response," and the action-to-outcome relation may expose environment information in the frequency domain that the time-domain residual did not carry. Primary testable question (s4.4): do spectral features add incremental R2 over static+action, with delta R2 >=0.10 in both directions?

Protocol: no new data. Same 120 episodes, 149 samples each, 15 Hz, 9.93 s; 6-D EMA action, 5 observer outcomes plus FK motion. Welch: nperseg 32 samples (2.13 s), 50% overlap, Hann, no zero padding; df = 0.469 Hz; 8 averages; Nyquist 7.5 Hz. Phase-segmented analysis only possible for insert (approach 9.1 samples, align 6.1, insert 133.8; 1/120 episodes has >=32 approach samples; 0/120 align). Analysis bands 0.5-1.5, 1.5-3.0, 3.0-4.5, 4.5-7.0 Hz. 48 (input, output) pairs. Ridge regression, train/test 60/60 in both directions, alpha by inner episode-level CV on the training block only. Statistics: episode bootstrap 5000, label permutation 1000, time-shift control 20 draws, Holm correction over four bands.

Headline numbers (s2-s4):
- Action energy share: band 0 24.7%; band 1 4.2%; band 2 0.84%; band 3 0.34%. Only one of four bands passes the pre-registered 5% excitation criterion. Saturation |a|>0.98: pos_z 82.6%, pos_y 64.0%, other four 5-12%.
- Estimator noise floor: with 8 averages, two independent signals give mean coherence 0.126 and p95 0.365; all coherences are judged against that null.
- Static variance fraction: axis_x 0.997, axis_y 0.996, ee_x 0.994, ee_z 0.889, lateral_x 0.835, insertion_depth 0.463. For the informative axis channels, 99.6-99.7% of variance is between-episode.
- Closed-loop coherence exists: all 48 pairs exceed the null in at least one band; largest pos_y->ee_y 0.783 and pos_z->ee_x 0.743. It is a controller property, not a plant transfer function; no band above 1.5 Hz is interpreted.
- Environment identifiability (held-out R2): static 2 features +0.978 (A->B) / +0.959 (B->A); PSD 80 features +0.073 / +0.031; cross-spectrum/coherence/H(f) 120 features -0.157 / +0.033; static+action 0.970 / 0.933; static+action+cross 0.337 / 0.634; full 266 features 0.351 / 0.464. Static+action+8 spectral PCs: 0.962 / 0.867, delta R2 -0.008 / -0.066.
- Incremental comparison: 0 of 12 cells pass; every 95% bootstrap CI lies on the worse side. Key cells: A->B AB->ABD delta R2 -0.141 (RMSE 0.493 -> 1.173 deg, CI [+0.357,+0.715]); A->B AB->ABE -0.633 (0.493 -> 2.313, CI [+1.222,+1.845]); B->A AB->ABD -0.174 (0.745 -> 1.413, CI [+0.575,+0.882]); B->A AB->ABE -0.299 (0.745 -> 1.742, CI [+0.766,+1.226]).
- Time-shift control (u circularly rolled against y, both spectra preserved; 20 draws): real AB+cross R2 0.337 / 0.634; shifted 0.666 (p95 0.730) / 0.616 (p95 0.708). Breaking the time correspondence improves A->B by 0.33 R2. Label-permutation null p95 delta R2 +0.173 / +0.245; observed delta R2 (-0.633, -0.299) is below the null; permutation p = 0.993 / 0.984. No spectrum-preserving surrogate was used in M3.12.0; that control appears in M3.12.2.

Verdict (s0/s6): "BLOCKED for the frequency-response characterisation, FAIL for the incremental-information question." Gate 1 PASS; Gate 2 FAIL/BLOCKED; Gates 3, 4, 5 FAIL. The negative effect replicates in sign, but the report states that Gate 5 required a positive >=0.10 effect in both directions; no cell satisfied it.

### A3. M3.12.1 - PRBS active probing

Question (s0; PR): "Does a deliberately applied, identical probe action produce a physical response that differs between unknown environments, and does that response carry environment information BEYOND the deployable visual prior the robot already has?"

Protocol: 48 matched pairs / 96 episodes (12 tilt bands x 2 seed blocks x 2 pairs per cell; 24 pairs per block per coordination/M3.12.1_STATUS.md), 149 control steps per episode at 15 Hz, 3624 s formal collection, 0 safety aborts. Output for identification: realized tip displacement via FK; 34 features in the probe model. Probe: deterministic two-level PRBS on action[0] only, amplitude 0.004 EMA units, bit clock 3 control steps, 36 steps, fixed seed 17, inverse-filtered through EMA alpha=0.2. The report's protocol section says "12 bits" and Q1 says "6-bit PRBS"; the prereg lists a 6-bit maximal-length LFSR seed 17 and bits: 12. Trigger: observer insertion depth >=0.5 mm; probe spans end of descent into seated contact because shallow-only probing was measured impossible (descent cap jammed at 5.7 mm). Controls: baseline arm, time-shift by 5 control steps, shuffled different PRBS seed. Statistics: episode-level paired bootstrap 5000, 95% CI.

Headline numbers (s3):
- Success identical: baseline 26/48, probe 26/48. Probe non-zero 1.000 of 36 steps, all 48 pairs; one distinct pattern; saturation 0.042 (probe) vs 0.068 (baseline); probe spectral centroid 2.37 Hz vs 0.58 Hz passive.
- Differential FIR response (probe minus baseline at same steps): x gain 16.9 mm/unit (sd 22.9, FIR R2 median 0.161); y 12.7 (sd 12.8, 0.123); z 164.3 (sd 135.1, 0.148).
- Visual prior error: 1.777 deg mean over 45 pairs with usable prior. Persistence 2-D RMSE: 2.261 deg (A->B) / 1.897 deg (B->A). BC+probe: 2.463 deg (-6.7%, CI [-0.26,+0.46]) / 2.391 deg (-31.7%, CI [+0.13,+0.95]). Time-shifted probe: 2.175 (-0.0%, CI [-0.42,+0.40]) / 2.464 (-27.4%, CI [-0.04,+0.97]). Shuffled probe: 2.446 (-11.1%, CI [-0.14,+0.51]) / 2.378 (-27.0%, CI [+0.03,+0.93]).
- No method reaches the pre-registered +10%. Gate 3 text: "residual R2 <= 0"; no numeric endpoint R2/dR2 (the visual-prior-residual model) is tabulated, so the numeric dR2 is UNKNOWN in this report. No p-values are reported for the endpoint comparisons (bootstrap 95% CIs only). Gate 4 FAIL. The probe model is worst in B->A, and the time-shift control is better in A->B.

Verdict (s3.5): "PARTIAL. The robot genuinely performed a controllable active probe for the first time in this project, the probe passed every execution and excitation check, and it produced a real, measurable physical response. That response did not carry environment information beyond the visual prior." Gates: 0 PASS, 1 PASS, 2 PASS, 3 FAIL, 4 FAIL, causality FAIL; Gate 5 is a "trivial pass" only because both directions are negative.

### A4. M3.12.2 - stepped-sine active probing plus control audit

Question (PR): "Can a deliberately designed, frequency-resolved active interaction make different unknown environments produce distinguishable physical responses, and can the robot recognise that difference from its own deployable observations - beyond the visual prior it already has?"

Protocol: 120 pairs / 240 episodes (12 tilt bands x 2 seed blocks x 5 pairs per cell), all 149 steps, 7707 s, 0 safety aborts. Outputs: disp_x/y/z, wr_x/y/z, yaw. Pairing fix: env.reset() had been unseeded; a smoke test measured a 61.6 mm pre-probe difference between arms. Seeding torch with the pair seed before env.reset() made 120/120 pairs bit-identical at step 0, with pre-probe difference median 0.0 m and max 1.11e-3 m. Probe: stepped sine on action[0] only; 5 segments x 24 steps = 120 steps; frequencies 2.5 / 3.125 / 3.75 / 5.0 / 2.5 Hz; integer cycles 4 / 5 / 6 / 8 / 4; start step 14; 15 post-probe steps; amplitude 0.010 EMA units = 0.20 mm commanded displacement, about 3.5x the 0.057 mm radial clearance; EMA inverse precompensation. Baseline = same-scene no-probe arm; 6 additional empty pairs (both arms no probe). The empty pairs exposed a differencing-noise floor larger than the probe effect at seg1 (19.24 vs 3.54; units not stated), so the main statistic is within-segment narrowband projection, not subtraction. Controls: zero (identical to BC_state_action), shift (circular 1/3 cycle, same frequency/amplitude, wrong phase), surrogate (output phase-randomised, power spectrum preserved exactly), shuffled (response vector permuted across episodes, 200 permutations). Main statistics: paired |Y(f)| comparison, episode bootstrap 5000, 95% CI; cycle coherence, per-cycle gain CV, Rayleigh phase test, variance-ratio test with Holm correction; ridge with GCV; planned p=23, amendment reduced primary to p=4 (p=11 and p=23 reported as secondary). Visual prior usable on 117/120 pairs; visual prior 2-D RMSE 2.349 deg (n=117).

Headline numbers (s8-s10):
- Execution: probe active 1.000 in every episode (120/120 steps); 1 waveform across 120 pairs; 120/120 pairs bit-identical at step 0; mean clamp bite 9.6%, worst episode 51.7%; success 0.592 baseline / 0.600 probe, 3 discordant pairs, McNemar exact p=1.000. Arrival/design 1.63x / 1.08x / 1.00x / 1.08x for segments 1-4 (seg0 7.58x, contaminated by policy energy at 2.5 Hz); input SNR 1.10 / 1.51 / 3.17 / 6.35 / 4.08.
- Measurable response only in PD-wrench x (wr_x): |Y|probe/|Y|base 1.35x at 3.125 Hz (CI [+0.11,+0.50], coherence 0.97, CV 0.13), 1.63x at 3.75 Hz (CI [+0.33,+0.66], coherence 0.73, CV 0.42), 1.92x at 5.0 Hz (CI [+0.50,+0.80], coherence 0.51, CV 0.52), 1.57x at seated 2.5 Hz (CI [+0.27,+0.63], coherence 0.74, CV 0.28). Rayleigh p=0.0000 for these. Gate 2 passes 3 cells: wr_x at 3.125, 3.75 and seated 2.5 Hz; 5.0 Hz has CV 0.52 > 0.5 and is excluded by rule.
- Entry-vs-seated same-frequency control: entry responses are 5.7x-74.8x larger than seated responses across outputs (disp_x 13.8x, disp_y 12.3x, disp_z 74.8x, wr_x 5.7x, wr_y 10.9x, wr_z 11.9x, yaw 30.3x); the entry response is task-driven, not environment-driven.
- No cross-environment difference: 35 (segment x output) cells, no cell survives Holm. Largest: seg3 wr_z variance ratio 5.94, nominal p=0.026, Holm p=0.92; seg0 wr_z 4.53, p=0.047, Holm 1.00; seg3 disp_x 4.27, p=0.053, Holm 1.00. Response direction is non-random (Rayleigh p=0.000 / 0.030 / 0.011 / 0.058 / 0.908), but not aligned with bore tilt azimuth (permutation p=0.437 / 0.520 / 0.663 / 0.169 / 0.333, all >=0.17); it is a fixed robot/contact anisotropy.
- Environment-information endpoint: BC_probe delta R2 = +0.0022 (A->B; RMSE 2.4958 -> 2.4930 deg; +0.16% as printed; paired error-difference CI [-0.0070,+0.00002] deg) and -0.0001 (B->A; 2.2012 -> 2.2013 deg; +0.15% as printed; CI [-0.0104,+0.0040] deg). Time-shift is identical to real (+0.0022 / -0.0001). Spectrum-preserving phase-randomised surrogate is better than real (+0.0050 / +0.0047). Cross-episode shuffle p=0.149 (A->B) / 0.134 (B->A). Paired-error CI upper bounds imply delta R2 <=0.0056 (A->B) and <=0.0094 (B->A), more than 10x below the pre-registered 0.10. Gate 3/4/5 FAIL. Report's power at p=4: 0.29 for true delta R2=0.10 and 0.46 for 0.19 (24 reps; false positive 3/24=0.12); the prereg amendment records 0.42 and 0.50; the two document sets differ.

Verdict (s11): "总判定：PARTIAL。" Gates 1 and 2 PASS; Gates 3, 4 and 5 FAIL. The report states the response "不携带超越视觉先验的环境信息，且不优于任何负对照" and therefore does not enter belief updating.

### A5. Cross-stage inherited conclusions

- The environment variable established throughout is one 2-D geometric quantity, the bore-axis angle theta, range 0.35-4.92 deg, with 3 mm lateral offset and random azimuth/yaw (M3.12.2 s1). No report identifies friction, stiffness, clearance or contact mode.
- Static visual geometry already predicts theta with R2 = 0.978 / 0.959 from two features (M3.12.0 s4.2). M3.12.2 measures a visual-prior 2-D RMSE of 2.349 deg (n=117).
- The visual-prior residual is nearly structureless: deployable state/action variants improve relative RMSE by at most +0.14% in A->B (B_state +0.06%, C_action +0.08%, BC +0.14%) and at most +0.69% in B->A (C_action); M3.12.2 reads the 2.35 deg error as "more like observation noise than a systematic bias correctable by interaction." (s10.1-s10.2.)
- No tested dynamic channel, active or passive, has demonstrated incremental environment information beyond the visual prior: M3.11.1 (innovation), M3.12.0 (spectra), M3.12.1 (PRBS), M3.12.2 (stepped sine) all fail at the causal/control gate.

## B. Falsified claims (what must NOT be re-packaged as novel)

1. Do not claim that the M3.11.0/M3.11.1 prediction innovation drives belief updating. Zeroing the innovation was significantly better in A->B (+0.0090 deg, CI [+0.0024,+0.0158]); shuffling cost only in B->A; privileged replacement gave the same band. M3.11.1 s3.2/s5 Q6.
2. Do not claim sequential or accumulative belief updating on this data. 0/120 episodes had >=2 time-separated evidence blocks; lag-1 autocorrelation 0.998; posterior moved in <10% of replay steps and was frozen 82-87% of the time. M3.11.1 s1/s3.4.
3. Do not claim a calibrated posterior. D's 90% coverage was 0.967 / 0.983 against 0.85-0.95; 50% coverage 0.800 / 0.900 against 0.40-0.60. M3.11.1 s3.3.
4. Do not claim frequency-domain features identify the environment. Spectral R2 was +0.073/+0.031 versus static +0.978/+0.959; 0/12 incremental cells passed; all CIs were on the worse side. M3.12.0 s4.2/s4.4.
5. Do not claim a closed-loop coherence is a plant transfer function or a contact measurement. All 48 pairs exceeded the coherence null, but this is a controller property; no band above 1.5 Hz was interpreted. M3.12.0 s4.1/s7. The requested band index was removed from the feature set because it is a coarse copy of the label (s7).
6. Do not claim that breaking the action-outcome time correspondence destroys the spectral information. The time-shift control improved A->B R2 by 0.33 (0.337 -> 0.666); permutation p=0.993/0.984. M3.12.0 s4.3.
7. Do not claim the M3.12.1 PRBS probe response carries environment information. It was -6.7% / -31.7% relative to persistence, never reached +10%, and was worse than its time-shift/shuffle controls in B->A. M3.12.1 s3.4.
8. Do not claim the M3.12.2 stepped-sine response carries environment information. delta R2 = +0.0022 / -0.0001; the pre-registered 0.10 is excluded by the CI upper bounds; the surrogate was better than real; shuffle p=0.149/0.134. M3.12.2 s10/s11.
9. Do not claim the response-direction anisotropy is an environment signal. Rayleigh phase is non-random for three segments, but alignment with bore tilt azimuth has permutation p>=0.17; the report calls it a fixed robot/contact anisotropy. M3.12.2 s9.5.
10. Do not claim the earlier M3.11.0-M3.12.1 "matched pairs" were the same scene. env.reset() was unseeded; the two arms differed by 61.6 mm before the probe. After seeding, 120/120 pairs were bit-identical at step 0. CA s6; M3.12.2 s4.
11. Do not claim a 2-D lateral probe or 2x2 compliance matrix was tested. action[1] and action[2] were pinned at +/-1 on 87.8% / 99.8% of seated steps; the total action is clamped after the probe is added, so such a probe is silently deleted under the frozen policy. M3.12.2 s2; CA s4.
12. Do not claim displacement sensing measured the 2.5-5 Hz response. disp_x/y/z coherence was 0.09-0.32 and no displacement cell passed Gate 2; only wr_x did. M3.12.2 s9.2.
13. Do not claim the PD wrench is a measured contact force. It is the controller's task_wrench = kp*pos_error + kd*(-vel); no force/torque sensor exists, and net_forces_w was unavailable. M3.12.2 s2/s13; CA s7.
14. Do not present "frequency analysis" or "active probing" itself as a contribution. M3.12.2 explicitly prohibits treating frequency-domain analysis as a result in itself; M3.12.1's probe execution was real, but its information claim failed.

## C. Locked channels (cannot carry a probe, or cannot carry probe-derived environment information)

1. action[3] roll and action[4] pitch: overwritten to pi and 0 every control step, so they actuate nothing. Their saturation fractions of 7.5% / 5.3% are irrelevant. Cannot carry a probe. (M3.12.1 audit s2/s3; M3.12.2 CA s1.)
2. action[1] world-y and action[2] world-z: pinned at +/-1 on 87.8% and 99.8% of seated control steps; RlGames clamps the SUM of policy action plus probe to [-1,1], so the probe is silently removed. In the passive M3.11.0 data the saturation was 64.0% / 82.6%. Cannot carry the probe under the frozen policy; action[2] is also the safety-critical insertion axis. (CA s1/s4; M3.12.2 s2.)
3. action[0] world-x: the only usable position channel (5.0% passive saturation; 14.2% clamp bite at 0.006-0.02 amplitude in the audit; 9.6% mean formal clamp bite). It can carry the probe, and it did produce measurable wr_x response, but no tested probe on it carried environment information beyond the visual prior. It cannot support a 2-D lateral probe or 2x2 compliance matrix. (M3.12.1 audit s3; M3.12.2 s9-s10.)
4. action[5] yaw: actuated and has 20.3% clamp bite; a 6-episode pilot found 3.125 Hz coherence 0.725 and per-cycle CV 0.148, success 6/6, but there was no paired baseline arm, so no identification conclusion is permitted. Not locked, but not established. (M3.12.2 s6.)
5. disp_x / disp_y / disp_z: coherence 0.10-0.30 / 0.09-0.32 / 0.12-0.19 across the five segments; no Gate 2 cell. The arm's closed-loop response is low-pass (about 1.4 Hz onset) and blocked by the 0.057 mm radial clearance, so it cannot resolve 2.5-5 Hz probe response. (M3.12.2 s9.2; CA s7.)
6. wr_y / wr_z: coherence 0.04-0.21 / 0.04-0.16; no Gate 2 cell. Only wr_x was measurable. (M3.12.2 s9.2.)
7. The visual observer during insertion: 0% valid over 5,351 insert-phase frames (approach 54.8%, align 13.0%); the hole estimate is made from early frames and held. It contributes one measurement per episode and cannot supply within-insertion environment information. (M3.11.1 s6; M3.12.1 audit s5.)
8. True contact force: net_forces_w could not be read; the task has no force/torque sensor interface. The only "force-like" channel is the controller's PD wrench, which is not a measurement. (CA s7; M3.12.2 s2.)
9. The static visual prior itself is a ceiling, not a channel: two static features already give R2 0.978 / 0.959, while every dynamic addition is neutral or negative. (M3.12.0 s4.2.)

## D. What remains genuinely unknown (things no report tested)

1. Whether any physical observable carries environment information beyond the visual prior. M3.12.2 explicitly restricts its claim to "this probe design, this observation channel, this sample size"; it cannot claim the physics has no information. (M3.12.2 s13.)
2. Whether friction, clearance, stiffness or contact mode are identifiable. Only theta was studied; M3.11.1 prohibited extending theta to these, and M3.12.2 recommends changing the environment parameter. (M3.11.1 s0/s6; M3.12.2 Q8.)
3. Whether a real robot has these channels. All results are simulation; the real-hardware equivalent of the PD wrench would be an external-wrench estimate from joint-torque sensing, which was never tested. (M3.12.2 s13; CA s7.)
4. Whether a shallow or pre-alignment probe works. The frozen policy crosses 0.5-20 mm in about 8 steps; a descent-rate cap jammed the peg at 5.7 mm and failed insertion; no solution was tested. (M3.12.1 s2; PR m3_12_1.)
5. Whether a 2-D lateral probe or 2x2 compliance matrix works with a policy that has headroom on y/z. Impossible under the frozen policy; no unfrozen-policy test exists. (M3.12.2 s2.)
6. Whether the yaw channel carries environment information. Only a 6-episode pilot without a paired baseline was run; no identification claim was made. (M3.12.2 s6.)
7. Whether physics above ~1.5 Hz or at 50-100 Hz is informative. The control interface is 15 Hz (Nyquist 7.5 Hz), so the higher band was unattainable and not measured. (M3.12.1 audit s1; M3.12.2 s13.)
8. Whether effects of delta R2 = 0.01-0.05 exist. At p=4 the measured power was 0.29 for 0.10 and 0.46 for 0.19; the reports can exclude the pre-registered 0.10 but not small effects. (M3.12.2 s10.1.)
9. Whether a belief updater or adaptive policy can work on any channel. Both were prohibited and not started; no report contains an action-changing result. (All four reports; M3.12.2 s11.)
10. Whether contact-solver chaos can be eliminated in paired runs. After seeding, half the pairs diverged after a contact event (pilot), with pre-probe divergence median 1.35e-5 m and max 1.11e-3 m; the reports call this physics, not a pairing defect. (M3.12.2 s4; CA s6.)
11. Whether other probe amplitudes, waveforms, durations or environment distributions would work. Only the M3.12.1 PRBS (0.004, 36 steps) and M3.12.2 stepped sine (0.010, 120 steps) designs were formally tested. (M3.12.1 s2; M3.12.2 s3.)
12. Whether the ~40% learned correction to the observer is a belief mechanism or simply a better estimator. M3.11.1 calls it a legitimate observer improvement and says it should be folded back into the observer, not counted as belief updating; no test distinguishes the two. (M3.11.1 s3.2/s6.)

## E. Direct quotes (short) for later citation

1. "The 145 valid steps per episode are therefore one strongly autocorrelated measurement, not 145 independent observations." - docs/M3.11.1_REPORT.md s1.
2. "Gate 5 (sequential update) is BLOCKED, and the final verdict can be at most PARTIAL." - docs/M3.11.1_REPORT.md s1.
3. "No. The innovation is not the driver: zeroing it does not hurt (it helps in A->B), shuffling it costs only in B->A, and the privileged replacement changes nothing." - docs/M3.11.1_REPORT.md s5 Q6.
4. "The environment is highly identifiable - from static geometry (R2 = 0.96-0.98). It is not identifiable from the dynamic response at all." - docs/M3.12.0_FREQUENCY_REPORT.md s4.2.
5. "destroying the time correspondence improves A->B by 0.33 R2" - docs/M3.12.0_FREQUENCY_REPORT.md s4.3 (emphasis in original).
6. "The time-shift control is the decisive one: if the cross-spectral features encoded a real action-to-outcome relation, breaking that relation would destroy their value. It does the opposite." - docs/M3.12.0_FREQUENCY_REPORT.md s4.3.
7. "Frequency analysis does not create information that was never measured." - docs/M3.12.0_FREQUENCY_REPORT.md s5 Q9.
8. "the probe-response model is not better than its own controls" - docs/M3.12.1_REPORT.md s3.4.
9. "That response did not carry environment information beyond the visual prior." - docs/M3.12.1_REPORT.md s3.5.
10. "the features carry variance, not causality" - docs/M3.12.1_REPORT.md s4 Q5.
11. "That is a statement about this probe design and this data size, not proof that the physics is uninformative." - docs/M3.12.1_REPORT.md s4 Q8.
12. "探针臂与基线臂在探针开始之前就相差 61.6 mm" - docs/M3.12.2_REPORT.md s4.
13. "没有一格在多重比较校正后存活" - docs/M3.12.2_REPORT.md s9.4 (no cell survives multiple-comparison correction).
14. '预注册要求的那一档效应被 95% 置信区间排除，而不是"未检出"' - docs/M3.12.2_REPORT.md s10.1.
15. '不能声称"物理系统不存在环境信息"' - docs/M3.12.2_REPORT.md s13.
16. "总判定：PARTIAL。" - docs/M3.12.2_REPORT.md s11.
17. "只有控制器 PD 力旋量在 2.5–5 Hz 仍能分辨探针" - docs/M3.12.2_REPORT.md s9.2.
