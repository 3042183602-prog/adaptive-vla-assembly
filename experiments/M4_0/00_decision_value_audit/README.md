# M4.0-0 / 00_decision_value_audit — 审查一 + 审查三（只读静态分析）

本目录只做**两件诊断性的事**，不下沉到训练、不碰 GPU：

| 审查 | 问题 | 脚本 | 结果 |
|---|---|---|---|
| 审查一 | π0.5 每次推理**实际**获得什么信息 | audit_policy_inputs.py | results/M4_0/decision_value_audit/policy_inputs.json |
| 审查三 | 动作系统是否有**足够控制能力** | audit_action_authority.py | results/M4_0/decision_value_audit/action_authority.json |

报告：docs/M4.0-0_REVIEW1_POLICY_INPUTS_AND_AUTHORITY.md

## 只读契约

两个脚本都**只读**：不写 checkpoint、不写 norm stats、不加载 JAX、不启动 Isaac、不发网络请求。
输入只有仓库内已有的产物（results/、data/、experiments/）与源码文本。

**代码行号是运行时用字符串检索出来的**，不是手抄的。如果某个 anchor 消失，脚本会打印
ANCHOR MISSING 并以退出码 1 结束，而不是静默产出一条没有依据的结论。

## 运行

在仓库根目录：

    python3 experiments/M4_0/00_decision_value_audit/audit_policy_inputs.py \
        --out results/M4_0/decision_value_audit/policy_inputs.json
    python3 experiments/M4_0/00_decision_value_audit/audit_action_authority.py \
        --out results/M4_0/decision_value_audit/action_authority.json

纯 numpy + 标准库，本机（无 GPU、无 Isaac）即可复现。

## audit_policy_inputs.py 在算什么

| 项 | 做法 |
|---|---|
| 相机数与槽位 | camera_mapping.json + pi05_zerith.py 的插槽定义 |
| 视觉地面采样 | 由 intrinsics.fx 与机位半径算 m/px，再乘 384/224 得到模型输入尺度上的 m/px |
| state 逐维语义 | feature_contract.json 的 layout 乘 norm_stats.json 的 q01/q99，得每维训练分位带宽与离散分桶宽度 |
| π0.5 的 state 双通道 | 连续分支（不裁剪，越界线性外推）vs 文本分支（digitize 到 256 桶，越界饱和） |
| 闭环 state 覆盖度 | 用 30 步真实 proprio30_first8 反算归一化后 |z|>1 的比例 |
| 记忆 / 接触 | 观测字段闭集、socket 协议字段、obs_order、contact sensor 的 history_length |

## audit_action_authority.py 在算什么

用到的是仓库里**唯一**一次真实 π0.5 闭环（M3.13 T4b，30 步）的逐步遥测，因此下面每个
"实测"数字都来自真实 env.step，不是模型推断：

| 项 | 做法 |
|---|---|
| 经验雅可比 J(3x7) | 对 29 个差分最小二乘拟合 d(tip_pos)/d(joint_pos) |
| 界面增益 M(3x3) | 拟合 d(tip_pos)/d(后 EMA 指令位移) |
| 三段工况 | 接近（未接触）/ 接触后 / 轴向冻结（单步轴向变化 < 50 um） |
| 饱和 | 实测位移对指令幅度的比值分箱，证明接口是"封顶"而不是"跟随" |
| EMA 累积 | 解析式 threshold * delta * (n - 4(1 - 0.8^n)) |
| 残差可达性 | 三个独立估计（理想跟踪 / 实测增益 / 直接观测收敛率）+ 单命令阶梯 |
| 插入充分性 | 25*tan(theta) 判据、径向间隙、所需倾角削减倍数 |

## 不做的事

- 不重测继承事实（推理延迟、显存、零残差逐位相等、失败帧 2.026 度、单命令 0-250 um 等）。
- 不把"接口打通"当收益证据。两份 JSON 里没有一处把可用性写成收益。
- 不在本目录训练 / 推理 / 仿真；那是 Track A/B 的工作。
