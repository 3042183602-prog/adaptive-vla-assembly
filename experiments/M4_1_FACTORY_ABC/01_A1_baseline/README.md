# M4.1 Stage 1 - A1 (pi0.5 LoRA) baseline

冻结 A1 在**原始 Factory 盲孔**（factory_hole_8mm.usd，collision SHA 4bad48cd…）上的 20 Episode 基础能力评估。
本目录是 M4.1 的门禁实验；B/C 是否继续，取决于这里的 failure_stage 分布，而不是取决于是否出现个别成功。

## 1. 两个继承 bug 的修正

1. **peg tip 口径**：measure.py 使用 held_pos（peg 下端面）计算 depth / lateral / tilt。
   A3 的 measure() 使用 fingertip_midpoint_pos，depth 起点整体偏移。20270601 这个 reset 上实测
   fingertip→peg 下端面固定偏置是 **32.306 mm**；A3 的 "depth 起点 −44 mm" 是 fingertip 口径的读数，
   对应的真实 peg 下端深度是 **−12.191 mm**。depth_fingertip_mm_legacy 仅保留作审计，不参与判据。
2. **official success**：只调用
   raw._get_curr_successes(success_threshold, check_rot=False)。
   不额外传 check_rot=True。每步还独立重算
   xy_dist < 2.5 mm AND (held_pos.z - fixed_pos.z) < height*0.04，并记录 success_formula_match。
   reward、success_threshold、原始几何、物理参数均未改。

## 2. 协议

- 20 个种子已预先登记在 seeds.json：**20270601..20270620**，连续、无替换、失败不换种子。
  前三个种子与继承 A3 C 组相同，但本轮换用修正口径和新数据，不是对 A3 的重新标注。
- 每个 Episode：真实 env.step，149 步上限（Factory 的 10 s / 15 Hz），每个 control step 都做一次
  A1 前向；A1 动作**不经外部 delta**，final_action == base_action（逐位）。
- 每个 reset 后写 initial_checks：孔位姿、peg 位姿、初始 lateral/depth/tilt、fingertip→peg 偏置、
  joint limit margin、reset 时不得 success；任一 FAIL 则该 Episode 不进入统计并中止。
- 若 149 步触发 Factory 强制 auto-reset，最后一步的 post-step state 属于下一 Episode，不参与指标；
  最后一步 success 由 info["log"]["Metrics/success_rate"] 兜底，并明确记录。
- 视觉通道：本机无可用 RTX 渲染，两个相机使用 M3.12.1 同任务真实录制，每 control step 一帧。
  **state/action 闭环真实，vision 不闭环**；不得把本轮称为 visual closed-loop。

### 噪声键

A1 是随机策略。每个 Episode/step 的 JAX noise key 固定为

    noise_key = (seed * 1000 + k + 1) mod 2**31

该公式在运行前固定，不随结果改变。种子决定 reset；噪声键决定同一 reset 下的策略采样。

## 3. 指标

每 Episode 记录：success / reward / steps / completion_time(wall+sim) / peak_force /
force_integral / lateral_error(min, final, at max depth) / angular_error(at max depth, min/max/final) /
insertion_depth(max inside-bore depth) / max_depth / max_penetration / failure_stage，以及
first_contact_k / first_contact_lateral / first_contact_depth / post_contact_depth_gain。

T3 证据字段：e_x（控制步目标 TCP 与下一步实际 TCP）、e_R（xyzw 四元数测地角）、
tracking_ratio、yaw_error、joint_limit_margin、EMA lag、env position clip 次数、bridge clamp。
注意 e_x / e_R 是由步首状态重建的 control-step target；Factory 会在每个 physics substep
重新计算 target，因此它不是内部最后一次 substep 的 target。

failure_stage 五级（描述性，不是 success 判据）：

| stage | 规则 |
|---|---|
| Approach | max depth < −5 mm，从未到达孔口平面附近 |
| Alignment | 到达孔口平面附近，但既未对准（depth ≥ −2 mm 且 lateral ≤ 1.0 mm），也未在孔口/倒角产生合格接触（depth ≥ −2 mm、lateral ≤ 5.5 mm、F > 0.2 N） |
| First Contact | 已对准或已在孔口/倒角接触，但从未进入 ≥1 mm（lateral ≤1 mm） |
| Insertion | 进入 ≥1 mm 且 lateral ≤1 mm，但孔内最大深度 <24 mm |
| Final Completion | 孔内深度 ≥24 mm，但 official success 从未为 true |
| Success | official success 至少一次为 true；failure_stage=null |

## 4. Shadow（T4）

shadow.py 每步调用冻结的 Stage 0 Physical Belief（5-member ensemble），记录 μ、σ、OOD max|z|、
trust_state、candidate delta 及其过桥后的 final_if_executed；**candidate 绝不送入 env.step**。
执行的 final_action 逐位等于 base_action，per-episode 记录 candidate_not_executed_all=true。
Stage0 belief 在 Factory 分布上预期 OOD；这不是通过归一化掩盖的 bug，而是 B/C 的数据输入。

## 5. 文件

| file | role |
|---|---|
| measure.py | 修正后的几何/力/success 测量；xyzw 四元数（IsaacLab 3.0） |
| stage.py | 五级 failure_stage 与逐 Episode/汇总统计 |
| shadow.py | Stage 0 belief + candidate delta（只记录，不执行） |
| run_a1_baseline.py | 20 Episode 真实 env.step 主程序；可断点续跑 |
| reprocess.py | 从 JSONL 重算 summary（不改 raw 数据） |
| action_bridge.py / shadow_adapter.py | 从 M4.0 Track A 原样复制，仅用于 candidate 诊断 |
| seeds.json | 预登记 20 个种子 |

## 6. 远端运行

    # A1 server（JAX，无 Isaac）
    cd /home/student4/experiments/pi05_belief_adapt/m3_13/pi05
    nohup setsid /dev/shm/pi05_venv/bin/python pi05_server.py --port 47831 --ready-file /tmp/m41_server.ready ...

    # Isaac 侧（无 JAX）
    cd /home/student4/adaptive_vla_assembly/experiments/M4_1_FACTORY_ABC/01_A1_baseline
    nohup setsid /home/student4/IsaacLab/env_isaaclab/bin/python run_a1_baseline.py       --out-dir /home/student4/adaptive_vla_assembly/results/M4_1/a1_baseline       --episodes 20 --start-ep 0 --max-steps 149 --server-port 47831 --shadow on ...

    # 结果重算（可选，不改 JSONL）
    /home/student4/IsaacLab/env_isaaclab/bin/python reprocess.py       --out-dir .../results/M4_1/a1_baseline --seeds seeds.json --episodes 20

## 7. 补充门禁

- G11 代码在 ../03_g11_control_authority/；数据在 results/M4_1/g11_control_authority/；
  详细报告 docs/M4.1_G11_CONTROL_AUTHORITY.md。结论：dim3/4 在真实 env.step 中恒为零，B/C 不能用残差修倾角。
- G13 声明在 results/M4_1/g13_environment_independence.json：20 Episode = **1 个物理环境**，
  不是 20 个独立环境；只报 episode-level 0/20 与精确 95% CI [0, 0.168433]，不报跨环境显著。

## 8. 硬约束

未改 A1 checkpoint、官方 success、reward、原始 Factory 几何/物理。未使用 Stage 0 v1 通孔资产。
未挑选种子、未删除失败 Episode。状态只使用 PASS/FAIL/BLOCKED/NOT RUN；未跑过的不标 PASS。
