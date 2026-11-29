# adaptive_vla_assembly

**面向精密装配的自适应 VLA：视觉-语言-动作策略 + 动作条件创新预测 + 闭环验证**

仿真环境：NVIDIA Isaac Lab 官方 **Factory Peg-Insertion**（Franka Panda）。
与本仓库隔离的 Zerith-H1 MuJoCo 工程见冻结说明 `zerith_h1_mujoco/docs/FREEZE_ZERITH_H1.md`。

研究链条（自底向上，每一层都先有可复现的真实数据，再谈模型）：

```
真实仿真 -> 官方 PPO 专家 -> 真实多扰动轨迹 -> 动作条件创新预测器 -> 视觉 VLA 闭环
   M3.0        M3.1              M3.2.3              M3.2.4              M3.3
```

---

## 里程碑与结论速览

| 阶段 | 内容 | 关键结果 | 报告 |
|---|---|---|---|
| M3.0 | 环境探针 + 官方 rl_games PPO 复现 | obs 19/43-D，action Box(6)，官方 success 键 `logs_rew_curr_success` | [M3.0](docs/M3.0_REPORT.md) |
| M3.1 | 正式 PPO 基线（512 env，1500 iters）+ 真实 RGB 轨迹 | 20 集评测 **95%** 成功率，mean reward 368.6，mean steps 149 | [M3.1](docs/M3.1_REPORT.md) |
| M3.2.1–2 | Adaptive VLA 骨架 + 创新预测器初版 | 审计发现 5 个缺陷（action 置零、视觉均值池化等） | [DEBUG](docs/M3.2.3_DEBUG_REPORT.md) |
| M3.2.3 | 多扰动真实轨迹采集（3×3×10） | **90 集 / 13,410 帧 / 50 成功（55.6%）**，完整性 90/90 通过 | [M3.2.3](docs/M3.2.3_REPORT.md) |
| M3.2.4 | 创新预测器修正 + A/M/B/C/D/E 严格消融 | **动作条件显著有效**（C vs B：−0.000732，CI[−0.001025,−0.000440]）；**视觉不显著**（D vs C 的 CI 跨 0） | [M3.2.4](docs/M3.2.4_REPORT.md) |
| M3.3 | VLA-BC / Adaptive VLA 闭环对照 | 进行中 | [M3.3](docs/M3.3_REPORT.md) |

## 三个已被数据回答的问题

1. **倾斜是主导失效因素**：官方 PPO 在 `tilt=0` 时 0/3/6 mm 偏移全 10/10 成功，`tilt=5°` 掉到 0.1–0.2。
2. **动作条件改善动力学预测**：C（本体+动作）相对 B（仅本体）在**动力学分量**上提升 15.5%，`d_ee_angvel` 提升 34.9%；位置/姿态分量本来就能被 `速度×dt` 免费解释。
3. **视觉（当前形态）没有带来预测增益**：8×8 池化的 Qwen3-VL token 在 3°/5° 上既不优于 C，也不优于时序打乱对照 E。

## 仓库结构

```
configs/      实验配置（含 M3.2.4 完整消融配置）
models/       策略 / 预测器 / 数据接口（纯 PyTorch + numpy）
scripts/      采集、训练、评估、验收、绘图脚本
docs/         每阶段正式报告与调试记录
coordination/ 项目状态、阶段状态、实验台账
data/         仅提交小体积 JSON/CSV/PNG 结果；大数据与权重见 .gitignore
```

## 复现（GPU 服务器，Isaac Lab 3.0 + Python 3.12）

```bash
# M3.1 PPO 基线
bash scripts/train_ppo.sh

# M3.2.3 多扰动采集（单实例串行、可断点续采、自动验收）
./env_isaaclab/bin/python scripts/m3_2_3_collect_r5.py --mode verify  --ckpt <PPO.pth> --out ~/m3_2_3_r5
./env_isaaclab/bin/python scripts/m3_2_3_collect_r5.py --mode collect --ckpt <PPO.pth> --out ~/m3_2_3_r5
./env_isaaclab/bin/python scripts/m3_2_3_accept.py

# M3.2.4 预测器消融
python3 scripts/m3_2_4_freeze.py && python3 scripts/m3_2_4_audit.py
python3 scripts/m3_2_4_extract_vision.py          # 3.2 GB 视觉特征缓存
python3 scripts/run_ablation.py --arms A,M,B,C,D,E --seeds 0,1,2 --epochs 60

# M3.3 闭环对照
python3 scripts/m3_3_train.py --mode bc --seed 0 --epochs 80
python3 scripts/m3_3_train.py --mode adaptive --seed 0 --epochs 80
./env_isaaclab/bin/python scripts/m3_3_eval.py --policies ppo,bc,adaptive \
    --groups 0:0,3:3,3:5 --seeds 0,1,2,3,4 --tag round1
```

## 数据契约（冻结，勿改）

- 30-D proprio：`joint_pos[7], joint_vel[7], fingertip_quat[4](xyzw), ee_linvel[3], ee_angvel[3], prev_actions[6]`
- 24-D privileged：`fixed_pos[3], fixed_quat[4], held_pos[3], held_quat[4], fingertip_midpoint_pos[3], fingertip_midpoint_quat[4], fingertip_pos_rel_fixed[3]`
- 动作语义：`action[0:3]×0.02 m`、`action[3:6]×0.097 rad`（轴角），环境侧 EMA α=0.2，位置目标裁剪 ±0.05 m
- 成功判据：官方 `logs_rew_curr_success`，**reward 从不当作成功标签**
- 四元数约定：**(x, y, z, w)**

## 不在本仓库的资产（见 .gitignore）

| 资产 | 体积 | 原因 / 重建方式 |
|---|---|---|
| `data/m3_2_3_perturb/` | 249 MB | 90 条真实扰动轨迹，保留在实验服务器；`scripts/m3_2_3_collect_r5.py` 可重采 |
| `data/m3_2_4/feat/` | 3.2 GB | Qwen3-VL 特征缓存；`scripts/m3_2_4_extract_vision.py` 可重建（约 12 分钟/90 集） |
| 所有 `*.pt` | ~40 MB | 权重；配置 + 固定种子 + 训练脚本即可复现 |
