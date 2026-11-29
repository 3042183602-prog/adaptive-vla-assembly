# M3 Research Survey: World-Model Prediction Residual for Online VLA Adaptation in Precision Assembly

**Search date:** 2026-11-27. **Scope:** 8 OpenAlex queries covering VLA RL/post-training, action-conditioned world models, online motor adaptation/system identification, prediction-error/surprise gating, peg-in-hole assembly, active probing, and sim-to-real precision assembly. Only papers returned by those queries are cited. This is a literature/novelty assessment, not an experiment report.

## 1. Novelty verdict

**Moderately novel at the mechanism-and-task level; not novel at the component level.** The literature already contains (i) reward-driven online RL/post-training of VLAs, (ii) latent action-conditioned world models and residual dynamics correction, (iii) prediction-error or surprise gating, and (iv) RL/visual-tactile sim-to-real peg-in-hole assembly. I did **not** find a returned paper that uses a world-model prediction residual as the **deployment-time adaptation signal for a pretrained VLA** in contact-rich precision assembly.

The closest work is **ReDRAW** (latent-state dynamics residuals), but it calibrates a world model to a target environment and then trains a policy in imagination; it does not gate VLA action corrections online. **VLA-RFT** and **World4RL** use world models as training simulators, not as residual sensors at test time. **VLA-RL**, **RL Token**, and **RIPT-VLA** adapt VLAs through reward, not prediction error. **RMA** and **SPI-Active** adapt through history or system identification, not through a VLA-coupled residual. Surprise-gated memory uses prediction error to decide what to remember, not what action to change.

**Defensible claim:** a frozen pretrained VLA plus a small latent world model and a residual-gated adaptation head, where normalized multi-step prediction error decides *whether* and *how much* to adapt at deployment, evaluated on unseen pose/clearance offsets in precision assembly. **Do not claim** “first WM + VLA” or “first residual adaptation”; both already exist separately. Novelty rests on the coupling and the assembly evidence.

## 2. Literature map

| Paper | Year | Venue / id | Link | Method in one line | What it needs | Relation to our hypothesis |
|---|---:|---|---|---|---|---|
| TD-MPC2 | 2024 | ICLR 2024; arXiv:2310.16828 | [link](https://proceedings.iclr.cc/paper_files/paper/2024/hash/cf73d57b6dcda32b293df7c2d5341f49-Abstract-Conference.html) | Decoder-free latent world model with local trajectory optimization, scaled across tasks and embodiments. | Reward, online environment, latent-model training. | Supplies the latent WM/planning machinery; no VLA and no residual-gated adaptation. |
| LaDi-WM | 2025 | CoRL 2025; PMLR 305; arXiv:2505.11528 | [link](https://proceedings.mlr.press/v305/huang25a.html) | Diffusion world model predicts future VFM latents; diffusion policy refines actions using forecast states. | Action-video data, diffusion policy, future-latent pretraining. | Predicted future is used to refine actions, but not as an online surprise/residual gate. |
| ReDRAW | 2026 | L4DC 2026; PMLR 331; arXiv:2504.02252 | [link](https://proceedings.mlr.press/v331/lanier26a.html) | Pretrained latent autoregressive WM calibrated by residual corrections to latent dynamics, then imagined RL. | Simulator pretraining, target trajectories, reward, imagined rollouts. | **Closest prior:** dynamics-residual adaptation, but offline model calibration and RL, not VLA test-time gating. |
| VLA-RFT | 2025 | arXiv:2510.00406 | [link](https://arxiv.org/abs/2510.00406) | Data-driven action-conditioned visual WM as controllable simulator; trajectory-level verified rewards for VLA RL. | Real interaction data to fit WM, reference goals, reward model. | WM improves VLA training; residual is not a deployment adaptation signal. |
| World4RL | 2026 | IEEE RA-L 2026; DOI 10.1109/LRA.2026.3728345 | [link](https://doi.org/10.1109/LRA.2026.3728345) | Diffusion WM as a frozen simulator for end-to-end policy RL refinement. | Multi-task data, reward, diffusion WM. | WM-based policy refinement; no online residual gate. |
| VLA-RL | 2026 | IROS 2026; DOI 10.1109/IROS61738.2026.11776895 | [link](https://doi.org/10.1109/IROS61738.2026.11776895) | Online RL for autoregressive VLA with a fine-tuned process reward model. | Online environment, sparse/process rewards. | Reward-driven VLA online adaptation baseline. |
| RL Token (RLT) | 2026 | arXiv:2604.23073 | [link](https://arxiv.org/abs/2604.23073) | Compact “RL token” readout plus small actor-critic, anchored to the VLA. | A few hours of real practice, reward. | Efficient reward-driven VLA adaptation; no world model. |
| RIPT-VLA | 2025 | arXiv:2505.17016 | [link](https://arxiv.org/abs/2505.17016) | Sparse-reward interactive VLA post-training with dynamic rollouts and leave-one-out advantages. | Online rollouts, binary success reward. | VLA post-training baseline; no residual or WM. |
| FPO | 2026 | ICRA 2026; DOI 10.1109/ICRA57385.2026.11696958 | [link](https://doi.org/10.1109/ICRA57385.2026.11696958) | Flow Policy Optimization for RL fine-tuning flow-matching VLAs without intractable ratios. | Online environment, reward, flow-matching VLA. | Makes VLA RL practical; still reward-driven. |
| PAIR-VLA | 2026 | arXiv:2605.13105 | [link](https://arxiv.org/abs/2605.13105) | PPO plus paired visual invariance/sensitivity objectives for visually robust VLA RL. | Paired visual variants, reward. | Targets visual shift, not dynamics prediction residual. |
| RMA | 2021 | arXiv:2107.04034 | [link](https://arxiv.org/abs/2107.04034) | Base policy plus adaptation module estimates extrinsics from recent state-action history. | Sim training, terrain randomization, proprio history. | Online adaptation precedent; no WM, no VLA, locomotion. |
| A-RMA | 2022 | IROS 2022; DOI 10.1109/IROS47612.2022.9981091 | [link](https://doi.org/10.1109/IROS47612.2022.9981091) | Fine-tunes the RMA base policy to tolerate an imperfect extrinsics estimator. | Simulator, RL fine-tuning. | Handles estimator error explicitly; not residual-gated VLA. |
| SPI-Active | 2025 | CoRL 2025; PMLR 305; arXiv:2505.14266 | [link](https://proceedings.mlr.press/v305/sobanbabu25a.html) | Sampling-based system identification with active exploration maximizing Fisher information. | Real trajectories, simulator, state/torque data. | Uses prediction error for parameter ID, not for action correction. |
| P2HNet | 2023 | Actuators 12(4):144; DOI 10.3390/act12040144 | [link](https://doi.org/10.3390/act12040144) | Learned landmark extraction for visual servoing, plus spiral search and force insertion. | Synthetic images, calibrated camera, force control. | Strong precision-assembly pipeline; no learned WM or VLA. |
| Variable-compliance DRL | 2020 | Applied Sciences 10(19):6923; DOI 10.3390/app10196923 | [link](https://doi.org/10.3390/app10196923) | Off-policy model-free RL with compliance control and sim-to-real transfer for hole-position uncertainty. | Simulator, reward, compliance controller. | Assembly RL baseline; no VLA/WM residual. |
| Blind Precise Assembly | 2026 | arXiv:2610.23849 | [link](https://arxiv.org/abs/2610.23849) | Blind proprioceptive RL over randomized poses, grasps, and clearances entirely in simulation. | Joint history, simulator, randomized fixtures. | Strong contact-rich assembly baseline; no VLA or WM residual. |
| Sim-to-real visual–tactile assembly | 2026 | IEEE TII 2026; DOI 10.1109/TII.2026.3704120 | [link](https://doi.org/10.1109/TII.2026.3704120) | Privileged oracle policy in sim distilled into a visual–tactile embodiment policy. | Privileged sim states, vision, tactile sensing. | Sim-to-real assembly; no online residual adaptation. |
| Active inference survey | 2021 | arXiv:2112.01871 | [link](https://arxiv.org/abs/2112.01871) | Reviews prediction-error/free-energy minimization for robot perception, control, and learning. | Generative model, free-energy objective. | Theoretical precedent for prediction error driving action. |
| Prediction-error memory consolidation | 2021 | Künstliche Intelligenz; DOI 10.1007/s13218-020-00700-8 | [link](https://doi.org/10.1007/s13218-020-00700-8) | Uses deep-model prediction error to gate memory consolidation and limit forgetting. | Deep predictor, episodic memory. | Prediction error as a gate, but for memory rather than control. |
| Surprise-gated robot memory | 2026 | arXiv:2606.03787 | [link](https://arxiv.org/abs/2606.03787) | Bayesian surprise in a V-JEPA-2 latent space gates episodic memory formation. | Latent encoder, memory store. | Surprise-gating precedent; not action adaptation. |

## 3. Loss and update forms

- **Latent prediction residual:** \(\hat z_{t+1}=f_\phi(z_t,a_t)\), \(r_t=\lVert h_\xi(o_{t+1})-\hat z_{t+1}\rVert_2^2/d\), with \(d\) the latent dimension and a running scale for normalization.
- **Residual-gated adapter:** \(\alpha_t=\sigma\!\left(w^\top[r_t,\bar r_{t-k:t},c_t]+b\right)\), \(a_t=\pi_\theta(o_t,\ell)+\alpha_t\,\Delta\pi_\psi(z_t,r_t,h_t)\), \(\psi\leftarrow\psi-\eta\,\alpha_t\nabla_\psi L_{\text{adapt}}\).
- **Training objective:** \(L=L_{\text{BC}}+\lambda_w L_{\text{WM}}+\lambda_r L_{\text{PPO}}+\lambda_s\mathbb E[\alpha_t]\), where \(L_{\text{WM}}=\mathbb E\lVert h_\xi(o')-f_\phi(z,a)\rVert^2\) and \(L_{\text{PPO}}\) is the clipped policy loss on the adapted action.

## 4. Candidate contributions

1. **Residual-gated test-time adapter for a pretrained VLA.** We freeze the VLA and world model and learn only a small adaptation head plus a gate driven by normalized latent prediction error. The gate distinguishes informative contact/dynamics surprises from aleatoric noise, so adaptation occurs only when the model’s prediction actually breaks. This differs from reward-based VLA RL (VLA-RL, RLT, RIPT-VLA) and from ReDRAW’s offline residual model calibration.

2. **Precision-assembly benchmark for unseen-offset recovery.** We formalize evaluation under held-out pose, clearance, friction, and payload offsets, with success, insertion time, and recovery-after-N-trials as primary metrics. The benchmark isolates the regime where residual gating should matter: contact transitions and tight-clearance insertion, not free-space reaching. It also exposes false alarms under occlusion or unmodelable contact noise.

3. **Residual diagnostics as an interpretable adaptation signal.** We decompose prediction error into latent channels and timescales, and test whether residual spikes align with contact formation, jamming, and clearance mismatch. This yields an interpretable trigger and an ablation of what part of the residual is actually useful. The analysis turns “surprise” from a metaphor into a measurable control variable.

## 5. Minimal algorithm sketch

```text
Require: VLA πθ, latent encoder hξ, world model fφ, adapter Δψ, gate gω
Offline:
1  pretrain πθ by BC; train hξ, fφ on demonstrations with L_WM
2  meta-train Δψ, gω over randomized pose/clearance/friction/payload shifts
Deploy (πθ and fφ frozen; only ψ, ω adapt):
3  for each episode:
4    z ← hξ(o0); h ← empty
5    for t = 0..T:
6      a0 ← πθ(o_t, instruction)
7      r ← 0 if t=0 else ||hξ(o_t) − fφ(z_prev, a_prev)||² / d
8      α ← gω(r, mean(r), contact_t)
9      a ← a0 + α Δψ(z, r, h)
10     execute a; observe o_{t+1}, contact_{t+1}
11     z ← hξ(o_{t+1}); h ← h ∪ {(z, a, r)}
12     if α > τ and feedback is available:
13       ψ ← ψ − ηψ α ∇ψ L_adapt
14       ω ← ω − ηω ∇ω (L_adapt + λs α)
15     if r > τ_WM:                     # optional, slow
16       φ ← φ − ηφ ∇φ L_WM
17 return πθ, Δψ, gω
```

## 6. Planned ablation table

Expected directions are **design hypotheses**, not measured results. Report absolute values in the paper; use the same evaluation seeds and online budget.

| Variant | Success rate ↑ | Insertion time ↓ | Sample efficiency ↑ | Unseen-offset recovery ↑ |
|---|---|---|---|---|
| Imitation-only VLA | baseline | baseline | n/a (no online update) | baseline |
| + RL (PPO/GRPO on VLA) | ↑ | → or ↓ | ↓ (reward-heavy; more online episodes) | ↑ |
| + WM residual gating (ours) | ↑↑ | ↓↓ | ↑↑ (fewer episodes to recover) | ↑↑ |

**Metric definitions.** Success = peg reaches target insertion depth without jamming or timeout. Insertion time = seconds from approach to success. Sample efficiency = success after a fixed online budget (e.g., 100 episodes). Unseen-offset recovery = success on held-out pose/clearance offsets after 20 adaptation trials.

## 7. Citation strategy and claim boundaries

- **VLA adaptation baselines:** cite VLA-RL, RLT, RIPT-VLA, FPO, and PAIR-VLA; position residual gating as a self-supervised alternative/complement to reward-driven post-training.
- **World models:** cite TD-MPC2, LaDi-WM, VLA-RFT, World4RL, and especially ReDRAW; state clearly that ReDRAW adapts the model, while we use the residual to adapt the policy.
- **Online adaptation:** cite RMA, A-RMA, and SPI-Active; contrast history-based extrinsics estimation and active system identification with residual-gated VLA action correction.
- **Assembly:** cite P2HNet, variable-compliance DRL, Blind Precise Assembly, and visual–tactile sim-to-real assembly; these establish task difficulty and sim-to-real baselines.
- **Theory:** cite the active-inference survey and prediction-error/surprise-gating papers for the premise that prediction error can allocate adaptation, while noting they do not close the loop on VLA control.

**Bottom line:** the hypothesis is publishable if the contribution is the **deployment-time, residual-gated VLA adapter plus precision-assembly evidence**. Without that coupling and the unseen-offset result, it reads as an incremental combination of existing VLA RL, world models, and surprise gating.
