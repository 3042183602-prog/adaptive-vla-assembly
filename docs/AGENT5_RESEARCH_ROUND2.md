# Agent 5 第二轮调研：预测残差驱动自适应的机制、可辨识性与证据门槛

> **状态**：文献/方法论分析，未实现新模型，未训练，未产生实验数字。  
> **日期**：2026-11-27。  
> **范围**：prediction-residual-driven adaptation；RMA/privileged-to-proprio distillation；online system identification；latent-variable dynamics/world models；VLA RL 与 test-time adaptation。  
> **与第一轮的关系**：保留 `docs/m3_research_survey.md` 不变；本文深化其第 3–7 节，重点回答“哪些主张可辩护、哪些只是重组、需要什么证据”。  
> **检索说明**：本会话没有暴露 `web_search` 工具；我改用 OpenAlex API 与 DOI/arXiv landing page 核验题名、年份、venue 和链接，方法描述取自摘要或原文。对 2025–2026 的预印本只做元数据级核验；第一轮 survey 中未能二次核验的条目会明确标为“survey-listed, not re-verified”。本文不引用无法给出链接的论文，不编造数字。

---

## 0. 结论先行

### 0.1 一句话判断

**组件级不新，耦合方式有中等新颖性；真正可辩护的贡献不是“用残差做自适应”，而是把残差明确定义为一个可校准的“是否/多大程度自适应”的决策变量，并用因子化偏移、负对照和 do(gate) 实验证明它相对于 always-on adaptation、RMA 式历史适应、residual RL 和 reward-driven VLA RL 的增量价值。**

### 0.2 五个判断

1. **RMA 不是“残差驱动”的。** RMA 的 adaptation module 是从近期 state-action history 估计 privileged extrinsics，再用特权标签在仿真中监督；部署时只用 proprio history。它解决的是“从历史推断环境 latent”，不是“用 world-model prediction residual 决定是否改动作”。把 RMA 的 history encoder 换成 residual gate，并不自动构成新机制。
2. **“残差驱动参数更新”在控制里很老。** 自适应控制、Kalman innovation、recursive least squares 都把 prediction/tracking error 作为更新信号。真正的新东西只能是：残差作用在**预训练 VLA 的动作修正**上，而不是参数估计本身；并且要证明这个残差比 tracking error、reward、history latent 更适合做部署期门控。
3. **world model 文献早已把 prediction error/uncertainty 用在自己内部。** Dreamer/TD-MPC2 用 latent prediction 训练和规划；PETS/MOPO 用 ensemble uncertainty 做规划或悲观惩罚；ReDRAW 直接用 latent-state dynamics residual 校准 world model。差别必须落在“residual 的消费者是谁”：是 model、planner、reward，还是 frozen VLA 的 action adapter。
4. **VLA RL 是强基线，TTA 是强对照。** VLA-RL、RIPT、ConRFT、VLA-RFT、RLT、World4RL 都能在部署/后训练阶段改变策略，但主要靠 reward 或交互回报；Tent/TTT 这类 TTA 不依赖 dynamics model，靠熵或自监督在测试时更新参数。若本文既不比它们少用监督，也不比它们更稳，就只剩“又一个 adapter”。
5. **最大的风险不是“有人做过完全一样的东西”，而是残差本身被混杂。** 高残差可能来自接触随机性、视觉外观、位姿误差、编码器尺度、动作噪声，而不是“动力学参数变了”。如果 gate 只是学会了识别 shift ID，或者 adapter 只是记住了训练时见过的残差模式，那么所有“test-time adaptation”主张都会失效。

### 0.3 主张强弱

- **最强可辩护主张（需要实验支持）**：在接触丰富的精密装配中，校准后的 latent prediction residual 可以作为“何时/多大程度”启用 frozen VLA 动作修正的决策信号；在 held-out pose/clearance 组合偏移上，它相对 always-on adapter、random gate、RMA-style history adapter 和 reward-driven VLA RL 有增量，并且该增量在 shuffled-residual / random-WM 负对照下消失。
- **最弱、不应主张**：首次 WM+VLA、首次 residual adaptation、首次 VLA test-time adaptation、首次 privileged-to-proprio、残差“识别”了摩擦/间隙、残差“因果解释”了失败、方法普遍优于 VLA RL、方法解决了 sim-to-real。

---

## 1. 问题拆解：残差不是一个信号，而是三个不同问题

### 1.1 形式定义

令观测编码器为 `hξ`，latent dynamics 为 `fφ`，动作 `a_t`，则一步预测残差可写为

\[
r_t = d\big(h_\xi(o_{t+1}),\, f_\phi(h_\xi(o_t), a_t)\big)
\]

其中 `d` 可以是 L2、余弦距离、Mahalanobis 距离或负对数似然。这个定义看起来简单，但 `r_t` 同时依赖：

- 编码器 `hξ` 的尺度、维度、是否冻结、是否任务相关；
- 动力学模型 `fφ` 的训练分布与容量；
- 动作表示、控制频率、动作重复（action repeat）；
- 预测 horizon（一步还是多步）；
- 接触/遮挡等 aleatoric 噪声；
- 归一化方式和阈值校准集。

因此，**残差不是“环境变化”的物理量，而是“当前模型在其表示空间里有多意外”的统计量**。这一点决定了后面所有可辨识性和因果解释的边界。

### 1.2 detection、identification、correction 必须分开

| 问题 | 问法 | 输出 | 评价指标 | 本文是否可能成立 |
|---|---|---|---|---|
| Q1 Detection | 当前 regime 是否超出模型支持？ | 一个 calibrated score / gate | AUROC、AUPRC、ECE、false alarm rate、detection delay | 最可能成立，也是最小主张 |
| Q2 Identification | 哪个 latent/physical 参数变了？ | 参数估计 `θ̂` | 参数误差、可辨识性、 excitation 条件 | 很难；接触丰富装配中通常不成立 |
| Q3 Correction | 动作应该怎么改？ | 残差动作 `Δa` 或 adapter 参数 | success、insertion time、recovery trials | 需要单独证明 adapter 有效，不能由 Q1 推出 |

一个 gate 只解决 Q1；一个 adapter 只解决 Q3；Q2 是可选的，而且是最容易被过度主张的部分。**如果论文的主要证据只是“残差高时成功率下降”，那最多是 Q1 的相关性，不是 Q2，也不是 Q3。**

### 1.3 不要把四种“误差”混为一谈

| 信号 | 定义 | 需要什么 | 不能推出什么 |
|---|---|---|---|
| prediction error / surprise | 模型预测与实际观测的差异 | 世界模型、编码器 | 不等于任务失败，不等于参数变化 |
| tracking error | 实际轨迹与参考轨迹的差异 | 参考轨迹/控制器 | 不等于模型新颖性；参考可能本身是错的 |
| reward / regret | 任务回报或与最优策略的差 | reward、交互 | 不等于动力学 surprise；稀疏 reward 下几乎不可用 |
| uncertainty | aleatoric/epistemic 不确定性 | 概率模型/ensemble | 高不确定不等于需要改动作；可能只该观望 |
| OOD/novelty score | 相对训练分布的偏离 | 密度模型/距离 | 不等于可适应；novel 也可能不可控 |

这张表是“可辩护主张”的基础：**prediction residual 可以作为 detection 信号，但不能自动替代 reward、tracking error 或 parameter estimate。**

### 1.4 “test-time adaptation”一词要先定义

文献里至少有三类不同东西：

1. **Test-time training / TTA（ML 意义）**：在测试样本上做自监督或熵最小化，更新模型参数。Tent、TTT 是代表。
2. **Test-time adaptive inference/control**：部署时只做前向门控和已元训练好的 adapter，不更新参数；或只更新极小的 normalization/adapter 参数。
3. **Online adaptation**：与环境交互、流式更新，可能使用 reward，也可能是无 reward 的 sysID。

本文建议在论文中明确写：

- 若 `ψ, ω` 在部署时更新：可以叫 **test-time adaptation**，但必须证明“更新是必要的”（freeze 版本会掉点）。
- 若只做 gate + frozen adapter：叫 **test-time adaptive inference/control**，不要叫 TTA。
- 若同时更新 world model：叫 **online model adaptation**，并与 policy adaptation 做消融，否则无法区分收益来源。

---

## 2. 论文表：谁已经做了什么

> 表中“Signal”指真正驱动适应/学习的信号；“What adapts”指被改变的对象。  
> 链接均为 DOI 或 arXiv landing page。2026 年条目是当前检索环境中的正式/预印本记录；本文不复述其未核验的实验数字。

### 2.1 核心先验：适应、系统辨识、世界模型

| 论文（年/venue） | Signal | What adapts | 监督/特权 | 与本题关系 |
|---|---|---|---|---|
| [RMA: Rapid Motor Adaptation for Legged Robots](https://doi.org/10.15607/RSS.2021.XVII.011)（RSS 2021） | 近期 state-action history → latent extrinsics | base policy 的 condition | 仿真特权环境参数；部署只用 proprio history | 最接近的 privileged-to-proprio 先验；无 prediction residual gate、无 VLA、无装配 |
| [Adapting Rapid Motor Adaptation for Bipedal Robots](https://doi.org/10.1109/IROS47612.2022.9981091)（IROS 2022；常称 A-RMA） | 同 RMA 的 history adaptation | 双足 base policy / adaptation module | 仿真特权信息与策略微调 | 说明“适应模块不完美”本身是问题；仍不是残差门控 |
| [Learning to Adapt in Dynamic, Real-World Environments Through Meta-Reinforcement Learning](https://arxiv.org/abs/1803.11347)（ICLR 2019） | 近期轨迹 → 快速更新 dynamics model | dynamics model / policy | meta-RL、reward、在线交互 | 在线模型适应的强先验；不是 policy residual gate |
| [Sampling-Based System Identification with Active Exploration for Legged Robot Sim2Real Learning](https://arxiv.org/abs/2505.14266)（CoRL 2025；SPI-Active） | 主动采样，最大化 Fisher information | 物理参数估计 | 真实轨迹、仿真器、状态/力矩 | 用采样/预测匹配做参数辨识，不是动作修正 |
| [ASID: Active Exploration for System Identification in Robotic Manipulation](https://arxiv.org/abs/2404.12308)（ICLR 2024） | 主动探索轨迹 → 参数 | 操作任务中的系统参数 | 仿真、交互 | 操作领域的主动 sysID；与“残差 gate”是不同问题 |
| [Adaptive control of robot manipulators](https://doi.org/10.1177/027836498700600303)（IJRR 1987） | tracking error → 参数自适应律 | 控制器参数 | 参考轨迹、模型结构 | 提醒：error-driven adaptation 是经典控制，不是新概念 |
| [Adapting World Models with Latent-State Dynamics Residuals](https://arxiv.org/abs/2504.02252)（L4DC 2026；ReDRAW） | latent-state dynamics residual | pretrained world model 的校准 | 目标环境轨迹、reward、imagined RL | **最接近的 residual 先验**；它 adapts model，不是用 residual gate VLA |
| [LaDi-WM: A Latent Diffusion-based World Model for Predictive Manipulation](https://arxiv.org/abs/2505.11528)（CoRL 2025） | 未来 VFM latent 预测 | diffusion policy 的 action refinement | 动作-视频数据、diffusion policy | 预测未来可改动作，但没有显式 surprise gate |
| [TD-MPC2: Scalable, Robust World Models for Continuous Control](https://arxiv.org/abs/2310.16828)（ICLR 2024） | latent WM + local trajectory optimization | planner/action | reward、在线环境 | 提供 latent WM/规划机制；无 VLA、无测试时残差门控 |
| [Dream to Control: Learning Behaviors by Latent Imagination](https://arxiv.org/abs/1912.01603)（ICLR 2020） | latent imagination + value | policy（在想象中） | reward | world model 作为训练场；不是部署期 residual 传感器 |
| [Mastering diverse control tasks through world models](https://doi.org/10.1038/s41586-025-08744-2)（Nature 2025；DreamerV3） | latent WM + imagined rollouts | policy | reward | 证明通用 WM 的强度；也说明 WM 内部早已消费 prediction error |
| [Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models](https://arxiv.org/abs/1805.12114)（NeurIPS 2018；PETS） | ensemble uncertainty + trajectory sampling | planner | reward、probabilistic model | uncertainty 用于规划；不是 policy gate |
| [MOPO: Model-based Offline Policy Optimization](https://arxiv.org/abs/2005.13239)（NeurIPS 2020） | ensemble uncertainty → pessimistic reward | policy | offline data、reward | 不确定性惩罚；与 test-time residual gate 不同 |
| [Residual Policy Learning](https://arxiv.org/abs/1812.06298)（arXiv 2018） | reward → residual action | 在 base controller 上加 residual | reward、交互 | **结构上最像“action adapter”**；但驱动信号是 reward，不是 prediction residual |
| [Residual Reinforcement Learning for Robot Control](https://doi.org/10.1109/ICRA.2019.8794127)（ICRA 2019） | reward → residual action | 控制器 residual | reward、交互 | 同上；说明“residual correction”本身不新 |
| [Tent: Fully Test-Time Adaptation by Entropy Minimization](https://arxiv.org/abs/2006.10726)（ICLR 2021） | prediction entropy | normalization/affine 参数 | 无标签测试数据 | TTA 基线；无 dynamics model，不能直接处理接触动力学 |
| [Test-Time Training with Self-Supervision for Generalization under Distribution Shifts](https://arxiv.org/abs/1909.13231)（ICML 2020） | 自监督辅助任务 | 模型参数 | 无标签测试数据 | TTA 基线；说明 test-time update 的经典做法 |

### 2.2 VLA、装配与理论边界

| 论文（年/venue） | Signal | What adapts | 监督/特权 | 与本题关系 |
|---|---|---|---|---|
| [OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246)（CoRL 2024；PMLR 270） | 大规模机器人示范 | 通用 VLA | 示范、视觉-语言预训练 | 可用的 frozen base policy；本身不做在线适应 |
| [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/abs/2307.15818)（CoRL 2023） | 机器人轨迹 + 网络视觉-语言数据 | VLA | 示范、VQA | VLA 泛化先验；不是自适应方法 |
| [VLA-RL: Towards Masterful and General Robotic Manipulation with Scalable Reinforcement Learning](https://doi.org/10.1109/IROS61738.2026.11776895)（IROS 2026） | reward / online RL | VLA policy | reward、在线环境 | 强 reward-driven 基线；不是 residual |
| [Interactive Post-Training for Vision-Language-Action Models](https://arxiv.org/abs/2505.17016)（arXiv 2025；RIPT-VLA） | 稀疏 reward + 交互 | VLA policy | reward、rollouts | 交互后训练基线；不是 self-supervised residual |
| [ConRFT: A Reinforced Fine-tuning Method for VLA Models via Consistency Policy](https://doi.org/10.15607/RSS.2025.XXI.019)（RSS 2025） | reward + consistency | VLA policy | reward、示范 | RL fine-tuning 基线 |
| [VLA-RFT: Vision-Language-Action Reinforcement Fine-tuning with Verified Rewards in World Simulators](https://arxiv.org/abs/2510.00406)（arXiv 2025） | world simulator + verified reward | VLA policy | verified reward、WM | WM 当训练模拟器；不是部署期 residual sensor |
| [RL Token: Bootstrapping Online RL with Vision-Language-Action Models](https://arxiv.org/abs/2604.23073)（arXiv 2026；RLT） | compact RL token + actor-critic | VLA 附近的 policy head | reward、真实练习 | 高效 reward-driven 适应；无 WM residual |
| [World4RL: Diffusion World Models for Policy Refinement With Reinforcement Learning for Robotic Manipulation](https://doi.org/10.1109/LRA.2026.3728345)（RA-L 2026） | diffusion WM 作为 frozen simulator | policy | reward、WM | WM 用于 policy refinement；不是 residual gate |
| [What to Ignore, What to React: Visually Robust RL Fine-Tuning of VLA Models](https://arxiv.org/abs/2605.13105)（arXiv 2026；PAIR-VLA） | paired visual invariance/sensitivity + RL | VLA policy | reward、paired visual variants | 针对视觉 shift；不是动力学 residual |
| [Factory: Fast Contact for Robotic Assembly](https://doi.org/10.15607/RSS.2022.XVIII.035)（RSS 2022） | 任务 reward / 仿真 | 装配策略 | 仿真、接触 | 接触丰富 peg-in-hole 的基准来源；不是自适应方法 |
| [Variational Autoencoders and Nonlinear ICA: A Unifying Framework](https://arxiv.org/abs/1907.04809)（AISTATS 2020；iVAE） | 辅助变量/非平稳性 → 可辨识 latent | 生成模型 | 辅助变量、假设 | 说明 latent 可辨识需要强假设；residual 不能随意物理解释 |
| [Toward Causal Representation Learning](https://doi.org/10.1109/JPROC.2021.3058954)（Proc. IEEE 2021） | 干预/环境变化 → causal variables | 表示 | 因果假设、干预 | 为“residual 的因果解释”提供边界：没有干预就不能声称因果 |
| [Shortcut learning in deep neural networks](https://doi.org/10.1038/s42256-020-00257-z)（Nature Machine Intelligence 2020） | 数据偏差 → shortcut | 任意网络 | 无 | 解释 residual memorization / 视觉捷径的风险 |
| [A theory of learning from different domains](https://doi.org/10.1007/s10994-009-5152-4)（Machine Learning 2010） | 源域/目标域差异 | 学习器 | 域假设 | held-out shift 评估的理论背景；不能直接给出可识别保证 |
| [Overcoming catastrophic forgetting in neural networks](https://doi.org/10.1073/pnas.1611835114)（PNAS 2017） | 在线更新 → 遗忘 | 网络参数 | 任务序列 | 在线 adapter 的稳定性风险 |
| [Active Inference: A Process Theory](https://doi.org/10.1162/NECO_a_00912)（Neural Computation 2017） | prediction error/free energy | 感知与行动 | 生成模型 | “prediction error 驱动行动”的理论先验；不是可比的 VLA 方法 |

### 2.3 哪些是重组，哪些可能新

| 组件 | 已有先验 | 单独使用时的定位 | 新颖性判断 |
|---|---|---|---|
| residual action on base policy | Residual Policy Learning、Residual RL | 结构复用 | 不新 |
| privileged-to-proprio distillation | RMA、A-RMA | 训练范式复用 | 不新 |
| error-driven parameter update | adaptive control、Kalman/RLS、SPI-Active、ASID | 控制/辨识复用 | 不新 |
| latent world model + planning | Dreamer、TD-MPC2、PETS | 模型/规划复用 | 不新 |
| latent residual → model calibration | ReDRAW | 最接近的 residual 先验 | 不新，且是最强威胁 |
| prediction error → memory/action gating | active inference；surprise-gated memory（第一轮 survey 列出，本轮未二次核验） | 概念先验 | 概念不新，需具体证据 |
| reward-driven VLA adaptation | VLA-RL、RIPT、ConRFT、VLA-RFT、RLT | 强基线 | 不新 |
| test-time parameter update | Tent、TTT | TTA 基线 | 不新 |
| **residual-gated action adapter for frozen VLA in contact-rich assembly** | 本轮聚焦检索未找到完全对应的组合 | 候选机制 | **中等新颖性，需证据** |
| **factorized shift + negative controls + do(gate) protocol** | 各组件分别存在，组合未见于本轮文献 | 方法论 | **可辩护的方法论贡献** |
| “residual identifies friction/clearance” | 无可辨识性保证 | 过度主张 | 不应作为主张 |

**判断**：本文的新颖性不在零件，而在“残差的消费者 + 门控的决策语义 + 装配中的因子化证据”。如果只展示 architecture，不展示 negative controls 和 do(gate)，审稿人完全可以把它归为上述零件的重组。

---

## 3. 与 RMA / privileged-to-proprio distillation 的关系

### 3.1 RMA 到底做了什么

RMA 可以抽象为：

\[
e_t = q_\omega(\text{history of }(o,a)),\qquad a_t = \pi_\theta(o_t,e_t)
\]

训练时，仿真器提供 privileged environment parameters（例如地形、负载、电机特性等）；`qω` 被监督去回归这些特权量。部署时没有特权量，`qω` 只靠近期 proprio history 推断 `e_t`。因此：

- 它的适应信号是 **history 中的信息**，不是 world-model prediction residual；
- 它的适应是 **持续条件化**，不是“检测到意外才启用”；
- 它的监督是 **privileged labels in simulation**，不是部署期自监督；
- 它主要面向 locomotion，不是 contact-rich VLA assembly。

RMA 的核心贡献是“把特权信息蒸馏成一个可在部署时从 history 推断的 latent”，而不是“用 surprise 决定是否适应”。**这两件事不能在论文里混写。**

### 3.2 A-RMA 的提醒

A-RMA 把 RMA 思路扩展到双足，并处理 adaptation module 不完美时的策略鲁棒性。它给出的方法论提醒是：

- history estimator 会错；
- 仅靠一个固定 estimator 持续条件化，可能在分布外失效；
- 需要让 base policy 对 estimator error 鲁棒。

这与本文的 gate 有相似动机，但 A-RMA 仍然不是“用 residual 决定是否/多大程度适应”。如果本文的 adapter 只是“history encoder + privileged distillation + residual action”，那更像 RMA/A-RMA 在 VLA 上的移植，而不是新机制。

### 3.3 对比表

| 维度 | RMA / A-RMA | 本文候选 |
|---|---|---|
| 适应信号 | history → latent extrinsics | latent WM prediction residual（+ history） |
| 何时适应 | 每步条件化 | gate 决定是否/多大程度 |
| 被适应对象 | base policy 的 condition | frozen VLA 的 residual action adapter |
| 监督 | 仿真特权参数 | 部署期可无 reward；但 meta-training 可能用特权/仿真 |
| 主要失败 | history 不可辨识、非平稳、estimator error | residual 混杂、aleatoric 接触、residual memorization |
| 最小对照 | history-only adaptation | RMA-style history adapter + always-on adapter + random gate |

### 3.4 新颖性边界

可以把“RMA 式”与“残差门控式”的区别压缩成一句话：

> RMA 问的是“从历史里能推断出什么环境 latent”；本文问的是“当前模型有多意外，以及这个意外是否值得改变动作”。

这句话只有在以下条件下才成立：

1. residual 是独立计算的，不是 history encoder 的副产品；
2. gate 的开关确实改变 adapter 的行为；
3. 在 held-out shift 上，gate 比 always-on 和 RMA-style history adapter 更好；
4. 在 residual 被 shuffled/randomized 后，收益消失。

否则，读者有理由把它归为“RMA + residual action + gating”的组合。

---

## 4. 与 online system identification 的关系

### 4.1 残差驱动参数更新是经典控制，不是新发明

在自适应控制、Kalman filtering、recursive least squares 中，innovation/prediction error 本来就是更新信号。经典 adaptive control 用 tracking error 调整控制器参数；系统辨识用 prediction error 拟合参数。**“residual 驱动 adaptation”在控制论层面是旧思想。**

因此，本文不能把“residual-driven”本身当作新颖性。必须把新颖性限定在：

- residual 的消费者是 **frozen VLA 的 action adapter**，不是参数估计器；
- residual 是 **latent world model** 的预测误差，不是 tracking error；
- gate 解决的是 **是否/多大程度**，不是“估计哪个物理参数”；
- 评估在 **contact-rich assembly 的 held-out 组合偏移** 上，而不是参数辨识 benchmark。

### 4.2 SPI-Active / ASID 的定位

SPI-Active 和 ASID 都是主动系统辨识：选择能最大化信息量（如 Fisher information）的轨迹，估计仿真器参数。它们与本文的关系是：

- **相同点**：都承认“被动数据可能不足以识别参数”，都需要 excitation；
- **不同点**：它们的目标是参数估计/仿真校准，本文的目标是部署期动作修正；
- **威胁**：如果本文声称“residual 识别了摩擦/间隙”，就必须做参数恢复实验；否则只能声称“residual 检测到偏移”。

### 4.3 可辨识性条件

接触丰富装配的动力学是 hybrid（接触/分离、粘滞/滑动）、非光滑、带摩擦滞回和柔性。要从 residual 反推参数，至少需要：

1. **模型结构正确**：接触模型、摩擦模型、柔性模型不能严重错配；
2. **持续激励**：轨迹要覆盖不同接触模式、速度、力；
3. **可观测性**：关键状态（接触力、间隙、位姿）能从观测中恢复；
4. **参数可区分**：不同参数组合不能产生相同 residual；
5. **噪声可控**：aleatoric 接触噪声不能淹没参数效应。

这些条件在真实装配中通常不成立。**因此，本文最稳妥的主张是 detection + correction，而不是 identification。**

### 4.4 三个层次的主张

| 主张 | 需要证明 | 本文是否应主张 |
|---|---|---|
| residual 对 dynamics shift 敏感 | 因子化干预下的 ROC/响应矩阵 | 可以，若实验支持 |
| residual 能恢复物理参数 | 参数误差、可辨识性分析 | 通常不应 |
| residual 能推出最优动作修正 | 与 oracle 比较、adapter 消融 | 不应单独由 residual 推出 |

---

## 5. 与 latent-variable dynamics / world models 的关系

### 5.1 world model 内部已经消费 prediction error

- **Dreamer / DreamerV3**：latent dynamics 用 prediction/reconstruction 目标训练，策略在 imagined latent rollout 中学习。prediction error 是训练信号，不是部署期 gate。
- **TD-MPC2**：decoder-free latent WM + local trajectory optimization；WM 的预测误差通过规划间接影响动作，但没有显式“surprise gate”。
- **PETS / MOPO**：ensemble uncertainty 用于规划或悲观 reward；不确定性是 model-internal，不是“是否 adapt VLA”的决策变量。
- **ReDRAW**：直接用 latent-state dynamics residual 校准预训练 WM，再在想象中做 RL。这是最接近的 residual 先验。

### 5.2 ReDRAW 是最强的新颖性威胁

ReDRAW 的“residual”与本文的“residual”在形式上非常接近：都是 latent dynamics 的预测偏差。区别在于：

| 维度 | ReDRAW | 本文候选 |
|---|---|---|
| residual 用来做什么 | 校准/修正 world model | 门控 VLA 的 action adapter |
| 适应对象 | model | policy/action |
| 时间 | 目标环境上的离线/仿真校准 + imagined RL | 部署时在线 |
| 监督 | target trajectories + reward | 部署期可无 reward |
| 风险 | 如果本文也在线更新 WM，区别会消失 | 必须冻结 WM 或做严格消融 |

**最危险的情况**：本文既更新 WM，又更新 adapter，还说“residual 驱动 adaptation”。这时无法区分收益来自 model correction 还是 policy correction，和 ReDRAW 的边界会变得很模糊。

### 5.3 LaDi-WM / VLA-RFT / World4RL 的定位

- **LaDi-WM**：预测未来 VFM latent，再用 diffusion policy  refine action。它已经证明“预测未来可以改动作”，只是没有显式 surprise gate。
- **VLA-RFT**：WM 作为可控 simulator，用 verified reward 做 VLA RL；WM 是训练基础设施，不是部署期 residual sensor。
- **World4RL**：diffusion WM 作为 frozen simulator 做 policy refinement；同样是训练期使用。

因此，“WM + VLA”本身不新；“用 WM 预测未来来改动作”也不新。本文剩下的差异只能是：**residual 作为部署期门控信号，且消费者是 frozen VLA 的 action adapter。**

### 5.4 残差质量：五个必须报告的技术点

1. **表示**：`hξ` 是冻结 VFM、任务训练 encoder，还是 proprio encoder？不同表示下 residual 的含义不同。
2. **度量**：L2、余弦、Mahalanobis、负对数似然；不同度量对尺度/维度敏感。
3. **归一化**：raw、running z-score、quantile、ensemble variance；必须报告校准集和阈值选择方式。
4. **aleatoric vs epistemic**：接触/遮挡导致的高残差不等于“新动力学”；需要 predicted variance 或 ensemble disagreement 分解。
5. **horizon**：一步 residual 对噪声敏感；多步 residual 会累积模型误差。应报告 1-step、k-step、discounted 版本，不要只挑一个。

### 5.5 latent 的可解释性陷阱

“把 residual 分解到 latent channel，发现某个通道对应接触/摩擦”听起来很吸引人，但 latent 通常不可辨识：

- 冻结 VFM 的维度没有物理含义；
- 任务训练的 encoder 可以做维度旋转/缩放而不改变预测损失；
- 不同 seed 的 latent 通道不可对齐；
- residual 的通道分解可能只是度量选择的结果。

若要做这种分析，至少需要：跨 seed 对齐、probe、干预验证、与 privileged 参数的相关性，并明确“相关”不是“识别”。

---

## 6. 与 VLA RL / test-time adaptation 的关系

### 6.1 VLA RL 是 reward-driven，不是 residual-driven

VLA-RL、RIPT、ConRFT、VLA-RFT、RLT、World4RL 都在不同程度上改变 VLA 策略，但共同点是：

- 需要 reward、success label、或可验证的回报；
- 需要在线/仿真 rollouts；
- 适应对象通常是 policy 参数或 policy head；
- 评价通常看 success / return / sample efficiency。

本文若声称“部署期无 reward”，就必须在**相同环境步数、相同参数预算、相同初始状态**下比较；否则“更好”可能只是“多用了交互/多用了参数”。

### 6.2 TTA 是另一个强对照

Tent/TTT 在测试时用无标签目标更新参数，和本文的“部署期自适应”最接近。但：

- TTA 通常没有 dynamics model，处理的是视觉/分类/分割 shift；
- TTA 的熵最小化在 nonstationary/label shift 下可能 collapse；
- TTA 的更新是全局参数更新，本文的 gate 是选择性更新；
- TTA 的评价是 accuracy/calibration，本文是 contact-rich control success；
- 控制中的测试样本是闭环、序列相关、动作会改变后续分布的，TTA 的 i.i.d. batch 假设不成立。

因此，本文可以把 gate 定位为 **selective TTA for control**：不是每个样本都更新，而是 residual 高时才更新/启用 adapter。但这需要证明“选择性”本身有价值，而不只是“少更新”。

### 6.3 VLA 的特殊性

VLA 与普通策略不同：

- 动作是 chunked / multimodal（diffusion/flow）；
- 视觉-语言预训练带来语义泛化，但也带来 visual shortcut；
- 推理延迟高，控制频率低；
- 动作 residual 可能破坏 chunk 的时间一致性。

方法论上的后果：

- gate 应该在 chunk 边界或固定控制周期上决策，而不是每帧随机开关；
- residual 的 horizon 要与 action chunk 长度匹配；
- 评价要包含动作平滑度/抖动，否则“成功率提升”可能以机械磨损/安全性为代价；
- 视觉 residual 与 proprio residual 要分开消融，否则无法判断是动力学还是外观。

### 6.4 公平比较的最低要求

| 维度 | 要求 |
|---|---|
| 环境步数 | 所有在线方法相同；报告总交互量 |
| 参数/计算 | 报告 adapter 参数量、推理延迟、更新次数 |
| 初始状态 | 配对/固定 seed；同一批 held-out 初始位姿 |
| 监督 | 明确是否用 reward、success label、privileged state |
| 训练数据 | 同一批示范；同一 VLA checkpoint |
| 评测 | 同一套 shift splits；不要为本文方法单独调阈值 |

---

## 7. 可辨识性与 residual confounding

### 7.1 形式化：residual 是多个因素的函数

把 residual 写成：

\[
r_t = F_\phi(\theta_t, \nu_t, \varepsilon_t)
\]

其中 `θ_t` 是任务相关动力学参数（摩擦、间隙、负载、接触模式），`ν_t` 是 nuisance（光照、遮挡、纹理、传感器噪声），`ε_t` 是随机性。这里的 residual confounding 不是回归残差，而是指 `r_t` 同时与多个未观测原因相关；把 `r_t` 当作 shift 的代理时，相关性会被这些原因混杂。即便忽略 encoder 的不可辨识性，`F` 一般也不是单射：

- 不同 `θ` 可以产生相同 residual；
- 相同 `θ` 在不同 `ν` 下可以产生不同 residual；
- 动作 `a_t` 也进入 `F`，所以 residual 是内生的（endogenous）。

因此，“residual 高”不能唯一推出“动力学变了”，更不能推出“哪个参数变了”。即使 `h` 可逆，`F` 仍可能把多个 `θ` 映射到同一个 `r`；residual 的可辨识性弱于 latent 的可辨识性。

### 7.2 三个可辨识性层次

| 层次 | 问题 | 最低证据 | 常见错误 |
|---|---|---|---|
| Detection identifiability | ID 与 shift 的 residual 分布可分离吗？ | 因子化 shift 的 ROC/PR、校准 | 把高残差直接当 shift |
| Parameter identifiability | 能恢复 `θ` 吗？ | 参数误差、excitation 分析、可辨识性证明 | 把 residual 通道当物理量 |
| Action identifiability | 最优修正唯一吗？ | 与 oracle 比较、多解分析 | 从 detection 直接推 correction |

本文最可能达到第一层；第二层通常不成立；第三层需要 adapter 的独立证据。

### 7.3 因果图与 collider 风险

一个简化的因果图：

\[
U \rightarrow R,\quad U \rightarrow Y,\quad A \rightarrow R,\quad A \rightarrow Y,\quad X \rightarrow R,\quad X \rightarrow Y
\]

其中 `U` 是未观测的动力学/任务参数，`X` 是观测/外观，`A` 是动作，`R` 是 residual，`Y` 是结果。Gate 选择 `R` 高的样本，相当于**条件化在一个 collider 上**（`R` 同时受 `U` 和 `A` 影响）。这会带来两个问题：

1. **选择偏差**：高 residual 的 episode 可能系统性地有更极端的动作或更罕见的接触模式；adapter 在这些样本上训练，会学到动作特定的 shortcut。
2. **内生性**：动作影响 residual；residual 又影响下一步动作。用 residual 做 gate，等于用策略自己的输出做反馈，可能形成自我确认的 loop。

如果忽略这一点，就会出现“gate 很有效，但只在某种动作模式下有效”的假象。

### 7.4 装配中的具体混杂

| 混杂因素 | 如何伪造“residual 有效” | 诊断 |
|---|---|---|
| 接触阶段 | 接触瞬间 residual 天然高；gate 只是检测“接触了” | 在 ID 接触段做 residual 分布；条件化 contact phase |
| 位姿误差 | 位姿偏移导致 residual 高；adapter 学的是位姿修正，不是动力学适应 | 分离 pose-only vs dynamics-only shift |
| 间隙/clearance | 间隙变化与位姿误差相关；residual 无法区分 | 因子化 clearance × pose 干预 |
| 摩擦/负载 | 无 force sensing 时不可观测；residual 可能只是接触力变化 | 仿真中单独干预 friction/payload；检查参数恢复 |
| 视觉外观 | 光照/纹理改变 residual；动力学没变 | 同动力学、不同外观的配对测试 |
| 遮挡/传感器噪声 | 高 residual 但无可适应信息 | 注入噪声，测 false alarm |
| 时间/磨损 | residual 随执行时间漂移；gate 学的是“第几秒” | 打乱时间、分段校准 |
| VLA 自身误差 | 动作 chunk 边界/多模态导致 residual 高 | 固定动作、只变观测；或固定观测、只变动作 |

### 7.5 诊断协议：把“混杂”变成可测的量

1. **因子化干预矩阵**：在仿真中单独改变 pose、clearance、friction、payload、lighting、occlusion，记录 residual 响应。理想结果是对动力学因素敏感、对外观因素不敏感；如果两者都敏感，gate 需要 modality-specific 校准。
2. **配对反事实**：同一初始状态、同一动作序列，只改变一个因素；比较 residual 差异。这是最干净的检测证据。
3. **动作条件 residual**：固定 `U`，改变 `A`，看 residual 是否变化；若变化很大，说明 residual 被动作主导，gate 需要条件化 `A`。
4. **shift-ID probe**：训练一个分类器从 residual 预测 shift 类型；如果很容易，说明 residual 含 shift 信息；但这不证明它能指导动作。再用 held-out shift 类型测试，区分“检测”与“记忆”。
5. **负对照**：shuffled residual、random WM、permuted action、placebo adapter；如果收益仍在，机制主张失败。

---

## 8. 残差的因果解释

### 8.1 残差是观测，不是原因

“prediction residual causes adaptation”是类别错误。Residual 是一个观测统计量；gate 是一个决策规则；adapter 是一个干预。更准确地说，`R` 是未观测 `U` 的代理（proxy）：除非满足充分性与外生性，`R → Y` 不是因果效应。可检验的因果链是：

\[
\text{shift} \rightarrow \text{latent dynamics change} \rightarrow R \rightarrow G \rightarrow \Delta a \rightarrow Y
\]

每一段都需要单独证据：

| 箭头 | 假设 | 检验 |
|---|---|---|
| shift → R | residual 对动力学变化敏感 | 因子化干预、配对反事实 |
| R → G | gate 校准/阈值合理 | 检测 ROC、ECE、false alarm |
| G → Δa | gate 确实改变 adapter 输出 | gate on/off 的 action 差异 |
| Δa → Y | 修正改善任务结果 | do(gate) 配对 rollout |
| 无 G–Y 混杂 | 没有未观测变量同时影响 gate 和结果 | 随机化 gate、仿真反事实 |

### 8.2 do(gate) 实验

最强的机制证据不是“residual 高时成功率高”，而是：

> 在同一初始状态、同一策略噪声、同一动作序列分布下，强制 `do(G=1)` 与 `do(G=0)` 的配对比较；若 `G=1` 只在 residual 高的状态下改善 `Y`，而在 residual 低的状态下无改善或有害，则说明 gate 有决策价值。

在仿真中可以做；在真实机器人上只能在安全状态做随机化。这个实验比“相关性”强得多，也更难被 residual memorization 解释。

### 8.3 可以说什么、不可以说什么

- **可以**：“residual 是 shift 的 predictive diagnostic”；“gate 在 residual 高的状态下有正决策价值”；“residual 对摩擦变化的敏感性高于对外观变化的敏感性”（若有因子化证据）。
- **不可以**：“residual 解释了失败”；“residual 识别了摩擦系数”；“residual 是因果变量”；“gate 导致成功”（除非有 do(gate) 或随机化证据）。

### 8.4 因果主张的最低门槛

若要声称“causal interpretation of residuals”，至少需要：

1. 明确 SCM 和假设（哪些变量观测、哪些未观测）；
2. 因子化干预/随机化，而不是只看观测相关；
3. 证明 residual 对目标干预敏感、对 nuisance 不敏感；
4. 证明 gate 的干预（do(G)）改变结果；
5. 讨论 collider/selection bias；
6. 在 held-out 干预上复现。

没有这些，最好把“causal”降级为“predictive/diagnostic”。

---

## 9. 失败模式

| 失败模式 | 机制 | 症状 | 诊断实验 | 可能失效的主张 |
|---|---|---|---|---|
| 分布偏移误报 | 视觉/外观 shift 抬高 residual，动力学未变 | gate 频繁触发，ID 性能下降 | 同动力学、不同外观配对测试 | “residual 检测动力学” |
| 接触 aleatoric 噪声 | 接触瞬间天然高残差 | 每次接触都触发，adapter 抖动 | ID 接触段 residual 分布；predicted variance | “高残差=需要适应” |
| residual memorization | adapter 记住训练 shift 的 residual 模式 | 只在见过的 shift 上有效 | held-out 组合、shift-ID probe | “泛化到未见偏移” |
| 非平稳/适应盲区 | running normalization 把漂移吸收掉 | 渐变漂移检测延迟，gate 不触发 | 阶跃/斜坡 change-point 测试 | “在线适应非平稳动力学” |
| collider/选择偏差 | gate 条件化在受动作影响的 residual 上 | 只在特定动作模式有效 | 随机化 probe、动作条件 residual | “residual 是外生信号” |
| 模型利用 | WM 错误导致 residual 误导 | adapter 修正方向错误 | WM held-out error vs policy gain | “WM residual 可靠” |
| 灾难性漂移 | 在线更新过拟合单 episode | 后续 episode 变差，ID 退化 | reset ablation、长期在线测试 | “test-time adaptation 稳定” |
| 延迟 | residual 需要下一帧，接触事件已过 | 高频控制下适应太晚 | 控制频率/延迟 sweep | “实时适应” |
| 表示/度量伪影 | 编码器尺度/维度改变 residual | 换 seed 后阈值失效 | 重新编码、归一化消融 | “residual 通道可解释” |
| 评估泄漏 | 阈值/归一化在测试集上调 | 结果不可复现 | 预注册、calibration/test 分离 | 全部性能主张 |
| 识别错因子 | residual 高但 adapter 修错参数 | 成功率不升或局部改善 | 因子化 shift × adapter 响应矩阵 | “residual 指导正确修正” |
| VLA 不必要 | blind proprio 策略已足够 | VLA 方法相对 blind baseline 无优势 | blind/proprio baseline | “VLA 自适应”必要性 |

---

## 10. 评估协议

### 10.1 研究问题

- **RQ1（检测）**：residual 对动力学 shift 的敏感性/特异性是否高于视觉 nuisance？
- **RQ2（决策价值）**：residual gate 是否优于 always-on adapter、random gate、RMA-style history adapter？
- **RQ3（更新必要性）**：部署期更新 `ψ` 是否必要，还是 frozen meta-adapter 就够？
- **RQ4（泛化）**：能否泛化到 held-out 的 pose/clearance 组合、未见过的偏移幅度、非平稳变化？
- **RQ5（安全性）**：是否避免 ID 退化、false alarm、抖动、灾难性漂移？
- **RQ6（机制）**：收益是否在 shuffled residual / random WM / placebo adapter 下消失？do(gate) 是否有效？

### 10.2 数据划分

| Split | 训练时可见 | 测试内容 | 目的 |
|---|---|---|---|
| ID | 是 | 同分布 | 不得显著退化 |
| Interpolation | 部分 | 训练范围内的新组合 | 基本泛化 |
| Extrapolation | 否 | 超出训练幅度的 pose/clearance | 真正的 offset 泛化 |
| Composition | 否 | pose × clearance × friction 的未见过组合 | 防组合记忆 |
| Nuisance | 否 | 光照/纹理/遮挡变化，动力学不变 | 测 false alarm |
| Nonstationary | 否 | episode 内阶跃/斜坡变化 | 测检测延迟/恢复 |
| Novel object | 否 | 新 peg/hole 几何 | 测任务泛化 |

关键：**按 shift family 和 episode 划分，不按帧随机划分**；阈值校准集必须与测试集分离。

### 10.3 Baselines

| Baseline | 作用 | 必须报告 |
|---|---|---|
| Frozen VLA / BC | 下限 | success、time |
| Always-on adapter（无 gate） | 检验 gate 是否必要 | 同参数量/同更新次数 |
| Random gate（匹配触发率） | 检验“选择性”是否只是少更新 | 触发率、成功率 |
| RMA-style history adapter | 最强结构先验 | 同 privileged 监督 |
| Online sysID + adaptive controller | 经典控制对照 | 参数估计/成功率 |
| Residual RL（reward） | 残差动作 + reward | 同环境步数 |
| VLA-RL / RIPT / ConRFT | reward-driven VLA 基线 | 同 online budget |
| Tent/TTT-style TTA | 无 dynamics 的 TTA 对照 | 同更新次数/参数量 |
| Oracle privileged adapter | 上界 | 特权状态/参数 |
| Blind/proprio policy | 检验 VLA 必要性 | 同任务、同数据 |

### 10.4 Ablations

1. residual 来源：latent vs pixel vs proprio vs action-conditioned；
2. horizon：1-step vs multi-step vs discounted；
3. 归一化：raw vs running z-score vs Mahalanobis vs ensemble variance；
4. gate 输入：residual only vs +history vs +contact vs +action；
5. gate 结构：learned vs fixed threshold vs CUSUM；
6. adapter：action residual vs latent residual vs full head；
7. 更新：frozen adapter vs test-time update；
8. WM：frozen vs online update；
9. reset：episode reset vs continual；
10. 容量/计算：匹配参数量的 placebo adapter。

### 10.5 Metrics 与统计

**主指标**：success rate（按 episode，不按 step）。  
**次指标**：insertion time、recovery after k trials、first-success trial、false alarm rate、detection AUROC/AUPRC、ECE、adaptation latency、ID degradation、action jitter、safety violations、compute。

统计要求：

- 预注册主指标和主要 split；
- 至少 5 个训练 seed（若算力允许，更多）；评估 episode 用 bootstrap 95% CI；
- 同一组 held-out 初始状态配对比较；
- 报告所有 shift family，不只报最好的；
- 报告 effect size，不只 p 值；
- 不要用测试集选阈值；阈值校准单独 split。

### 10.6 负对照与可证伪性

| 负对照 | 若方法仍有效，说明什么 |
|---|---|
| shuffled residual（同 episode 内打乱） | 收益不来自 residual 的时间对应 |
| random WM residual | 收益不来自 world model |
| permuted action residual | 收益不来自 action-conditioned dynamics |
| placebo adapter（同参数量、随机输出） | 收益不来自额外容量 |
| gate 恒开/恒关 | 收益不来自“选择性” |
| 无 shift 的 ID 测试 | 是否伤害 ID |
| reset adapter | 收益是否依赖在线状态 |
| shift-ID probe | gate 是否只是分类环境 |

### 10.7 最低证据包（E1–E6）

在声称“test-time adaptation”之前，至少完成：

- **E1 校准/检测**：ID vs shift 的 residual 分布、ROC/PR、ECE、false alarm；因子化 nuisance 测试。
- **E2 因子化响应矩阵**：pose/clearance/friction/payload/lighting 各自干预下的 residual 响应；证明不是单一“接触检测器”。
- **E3 主 benchmark**：held-out pose/clearance 组合上的 success/time/recovery；与 frozen、always-on、random gate、RMA-style、VLA-RL 对比。
- **E4 消融**：residual 来源/horizon/归一化、gate、adapter、更新、WM freeze。
- **E5 负对照 + do(gate)**：shuffled/random/placebo；gate on/off 配对因果实验。
- **E6 非平稳**：阶跃/斜坡变化下的 detection delay、recovery、ID 退化。

没有 E1–E6，“test-time adaptation”最多是“test-time heuristic”。

### 10.8 什么才算“test-time adaptation”证据

必须同时满足：

1. 目标 shift 在训练时完全 held out（无 target 数据、无 shift ID、无 target 阈值调参）；
2. 部署时没有 reward/success label；
3. 确实发生了参数更新（或明确声明只是 adaptive inference）；
4. 更新是必要的：freeze 版本掉点；
5. 收益随适应 trials 增长，reset 后消失/下降；
6. 相对 always-on/random gate 有增量；
7. 负对照下收益消失；
8. ID 性能不退化，安全指标可接受；
9. 统计上跨 seed/shift 稳健；
10. 与 oracle privileged adaptation 的差距被报告。

---

## 11. 可辩护主张 / 不可主张

### 11.1 可辩护主张（按证据强度分级）

**D1（formulation，弱但安全）**  
“我们把 frozen VLA 的部署期适应形式化为：由 calibrated latent prediction residual 决定是否/多大程度启用 action adapter 的序列决策问题，并在 contact-rich assembly 的 held-out pose/clearance shifts 上评估。”  
——这是问题定义贡献，不声称 first。

**D2（detection，需 E1/E2）**  
“在因子化仿真干预下，latent residual 对动力学参数变化（pose/clearance/friction/payload）的敏感性高于对纯视觉外观变化的敏感性；但 residual 不能可靠恢复物理参数。”  
——可辩护，因为同时承认不能识别。

**D3（decision value，需 E3/E5）**  
“在 matched online budget 和 matched adapter capacity 下，residual-gated adapter 相对 always-on adapter、random gate、RMA-style history adapter 在 held-out 组合偏移上有更高 success/recovery；该增益在 shuffled-residual 和 placebo-adapter 下消失。”  
——这是最核心的可辩护实验主张，但必须由数据决定，不能先写死。

**D4（mechanism，需 E5）**  
“do(gate) 配对实验显示，gate 的收益集中在 residual 高的状态；在 residual 低的状态，强制适应无收益或有害。”  
——比相关性更强，但仍不是“causal identification”。

**D5（methodology/benchmark，需完整协议）**  
“我们提供一个区分 detection、identification、correction 的评估协议，包含 held-out 组合偏移、非平稳变化、负对照和 do(gate)，用于防止把 always-on adaptation 或 residual memorization 误报为 test-time adaptation。”  
——这是方法论贡献，通常比“新模块”更耐久。

**D6（negative result，需如实报告）**  
“原始 latent residual 被接触 aleatoric 噪声/视觉 nuisance 主导；未经校准的 residual 不是可靠 gate。”  
——负结果也可以是有价值的贡献，前提是实验干净。

**D7（terminology，概念贡献）**  
“我们区分 test-time training、test-time adaptive inference 和 online model adaptation，并只在实际更新参数时使用 TTA 一词。”  
——安全且必要。

### 11.2 不可主张

| 不可主张 | 原因 |
|---|---|
| “首个 WM + VLA” | LaDi-WM、VLA-RFT、World4RL 等已存在 |
| “首个 residual adaptation” | RMA/adaptive control/ReDRAW/residual RL 已覆盖相邻形式 |
| “首个 VLA test-time adaptation” | Tent/TTT 及 VLA 后训练文献已覆盖相邻空间；检索不可能穷尽 |
| “首个 privileged-to-proprio” | RMA 是明确先验 |
| “residual 识别了摩擦/间隙” | 需要参数恢复和可辨识性，通常不成立 |
| “residual 因果解释了失败” | 残差是观测，不是原因；需要干预 |
| “普遍优于 VLA RL” | 任务/预算/监督不同；最多说在特定 held-out shift 上有增量 |
| “self-supervised” | 若 meta-training 用了 privileged/reward，就不能说训练自监督；只能说部署期无 reward |
| “test-time adaptation” | 若部署时没有参数更新，只能叫 adaptive inference |
| “解决了 sim-to-real” | 仿真 held-out shift ≠ 真实机器人 |
| “residual 是 uncertainty” | prediction error、aleatoric、epistemic 是不同量 |
| “VLA 必要” | 需要 blind/proprio baseline；接触装配中 proprio 可能已足够 |

### 11.3 主张强度阶梯

| 级别 | 主张 | 需要的证据 | 本文可能达到 |
|---|---|---|---|
| L0 | residual 与失败相关 | 观测相关性 | 容易，但很弱 |
| L1 | residual 可检测 dynamics shift | 因子化干预 + ROC/ECE | 可能 |
| L2 | gate 有决策价值 | always-on/random gate 对照 | 目标 |
| L3 | 机制是 residual，不是容量/记忆 | 负对照 + do(gate) | 目标 |
| L4 | residual 可识别参数 | 参数恢复/可辨识性 | 通常不应 |
| L5 | 通用 test-time adaptation | 多任务/实体/真实机器人 | 不应在本阶段声称 |

**建议论文把自己定位在 L2–L3，明确不碰 L4–L5。**

### 11.4 可直接使用的 claim 模板

- “Under held-out [shift family], [method] improves [primary metric] over [baseline] at matched [online budget/compute]; the gain disappears under [negative control].”
- “The residual is predictive of [shift] but does not identify [parameter]; we therefore frame it as a detection/decision signal, not a system-identification method.”
- “We call this test-time adaptive inference rather than test-time adaptation because [no parameter update / only gate+adapter forward pass].”
- “Our contribution is the coupling and the evidence protocol, not the invention of world models, residual policies, or privileged distillation.”

---

## 12. 开放问题与项目风险

1. **VLA 的必要性**：如果 blind/proprio 策略在装配中已经很强，VLA 的视觉-语言泛化必须带来可测优势；否则整个“VLA + residual”故事会被质疑。第一轮 survey 已列出 blind precise assembly 方向；本轮未二次核验其具体数字，但评估中应加入 proprio/blind baseline。
2. **residual 的任务相关性**：latent residual 可能对任务无关的视觉变化敏感。是否能学到 value-aware/task-relevant residual，是方法成败关键。
3. **接触的 null model**：接触瞬间的高残差是正常物理现象，不是“意外”。需要 contact-phase-conditioned calibration，但部署时 contact label 可能不可用。
4. **非平稳检测**：running normalization 会把渐变漂移吸收；需要 change-point detection 和固定校准窗口，二者会引入新的超参数。
5. **test-time update 还是 frozen adapter**：如果 frozen meta-adapter 已经足够，就不应叫 TTA；如果必须更新，如何避免灾难性遗忘和 collider bias？
6. **collider/selection bias**：gate 条件化在 residual 上会选择动作分布；需要随机化 probe 或 explicit action conditioning。
7. **real robot**：仿真中的因子化干预容易，真实中难以随机化摩擦/间隙；真实实验应至少做安全范围内的 gate on/off 和外观/位姿配对。
8. **可复现性**：阈值、归一化、seed、shift 采样范围必须预注册；否则很容易“调”出正结果。
9. **负结果的价值**：如果 residual 被证明主要反映接触噪声，这本身是重要发现；不要为了正结果强行加模块。

---

## 13. 引用与检索边界

- 本文表格中的论文均给出 DOI 或 arXiv 链接；年份/venue 以 OpenAlex/DOI 元数据为准。2025–2026 预印本的 venue 可能随后变化，引用时以最终 proceedings 为准。
- 第一轮 survey 中的部分 2026 条目（如 surprise-gated memory、某些 assembly 预印本）本轮未逐一二次核验；本文没有把它们作为核心论据。需要时请回到 `docs/m3_research_survey.md` 并标注“survey-listed”。
- 本文没有复述任何论文的实验数字；所有“更好/更差”均为方法论上的预期或待检验假设，不是实测结论。
- 检索不是穷尽的。尤其“residual-driven adaptation”在控制、故障诊断、online learning 中有大量邻近工作；本文的“未找到”只应理解为“在本轮聚焦检索与表中范围内未找到”，不能写成“literature has never”。

**最终建议**：把论文主张压缩为一句话——

> 我们研究“在 contact-rich assembly 中，latent prediction residual 是否能作为 frozen VLA 的部署期适应门控信号”，并用因子化 held-out shifts、负对照和 do(gate) 证明它的增量；我们不声称首次、不声称系统辨识、不声称因果识别。
