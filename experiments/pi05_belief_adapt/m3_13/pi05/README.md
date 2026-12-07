# M3.13 / 交付项 4 — 真实 π0.5（A1 LoRA）在线推理链路

本目录是 M3.13 交付项 4 的全部代码。报告见 `docs/M3.13_PI05_INFERENCE.md`，
结果见 `results/m3_13_vla_closed_loop/pi05_inference/`。

远程运行目录与此处同路径：`/home/student4/experiments/pi05_belief_adapt/m3_13/pi05/`。

## 硬约束（脚本已内建，勿改）

- **A1 原始权重不改**：模型由官方 `init_train_state`（加载冻结 `pi05_base`）+
  项目官方 `restore_lora`（只恢复 LoRA 因子与投影头）复现。脚本只读 checkpoint。
- **官方解码/归一化流程不改**：所有 transform 都是 pinned openpi 与项目官方
  `pi05_zerith` 适配器的原对象，直接 import，没有重写。
- **不用随机/全零冒充真实观测**：图像来自真实 RGB 文件，state 来自真实 proprio 记录 /
  真实环境读数；唯一的随机量是 flow-matching 噪声，且用固定 key。
- 只用 GPU0；不使用 `nvidia-smi` / `pgrep -f` / `pkill -f`（该机会挂起）。

## 两个解释器（必须分开，别尝试合并）

| 解释器 | 用途 | 关键包 |
|---|---|---|
| `/dev/shm/pi05_venv/bin/python` (cp311) | JAX / openpi / 模型 | jax, flax, openpi (pinned `215abfb…`) |
| `/home/student4/IsaacLab/env_isaaclab/bin/python` (cp312) | Isaac Sim / Factory 环境 | isaaclab, isaaclab_tasks |

两者互不兼容（互无对方的包），所以闭环用**双进程 + localhost socket**。

## 文件

| 文件 | 作用 |
|---|---|
| `pi05_common.py` | 官方 transform 链组装（注入 prompt → ZerithInputs → Normalize(quantile) → ResizeImages(224) → TokenizePrompt(discrete_state) → PadStatesAndActions(32)）、真实观测构造、录像读取 |
| `pi05_decode.py` | 官方反归一化 / 6 维截断 / 环境阈值映射 / EMA 契约的**纯 numpy 可执行形式**，含 `--selftest`（7 项断言） |
| `pi05_infer_once.py` | **T2**：真实观测单次推理，记录加载/首次/稳态耗时、显存、32 维与 6 维动作统计 |
| `pi05_server.py` | 常驻 A1 推理服务（cp311），TCP + 长度前缀 JSON，给闭环用 |
| `pi05_closed_loop.py` | **T4**：Factory 环境 + 真实 `env.step` 的 N 步闭环（cp312），含 EMA 逐位校验与物理量测量 |
| `probe_newton_factory.py` | **T4a 全 app 最小复现**：Factory 环境 × Newton 物理 × NewtonWarpRenderer 相机 |
| `repro_hole_articulation.py` | **T4a 决定性最小复现**：用 Newton 直接解析孔件/销件 USD（不需启动 app） |
| `obs_check.py` | 观测构造的独立校验（形状 / mask / token 长度 / 32 维尾零） |

## 运行

### T3 自检（纯 numpy，无 GPU）

```bash
/dev/shm/pi05_venv/bin/python pi05_decode.py --selftest
```

### T2 真实观测推理

```bash
/dev/shm/pi05_venv/bin/python pi05_infer_once.py \
  --out-dir /home/student4/results/m3_13_vla_closed_loop/pi05_inference \
  --steps 0,37,74,111,148
```

### T4a 复现渲染器 BLOCKED

```bash
# 决定性（数十秒，不需要 app）
/home/student4/IsaacLab/env_isaaclab/bin/python repro_hole_articulation.py

# 全 app（约 2 分钟，会打印最终 KeyError）
/home/student4/IsaacLab/env_isaaclab/bin/python probe_newton_factory.py \
  --out-dir /home/student4/results/m3_13_vla_closed_loop/pi05_inference/probe --res 224 --steps 3
```

### T4b 闭环（两个终端 / 两个 nohup 作业）

```bash
D=/home/student4/results/m3_13_vla_closed_loop/pi05_inference

# 1) 先起服务（~25 s 就绪）
nohup setsid env CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  /dev/shm/pi05_venv/bin/python pi05_server.py --port 47811 \
  --ready-file $D/server_ready.json > $D/server.log 2>&1 &
for i in $(seq 1 40); do [ -f $D/server_ready.json ] && break; sleep 2; done

# 2) 再跑环境侧（--vision recorded 视觉随步前进；constant 为冻结消融）
nohup setsid env CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES \
  /home/student4/IsaacLab/env_isaaclab/bin/python pi05_closed_loop.py \
  --out-dir $D/closed_loop --steps 30 --vision recorded --tag main \
  --server-port 47811 > $D/closed_loop_main.log 2>&1 &
```

## 契约速查（详见报告 §T1/T3）

- 模型输出 **(15, 32) 归一化动作**；6 个真实通道是 **索引 0..5**，其余 26 维是零填充位。
- 反归一化：`a = (y + 1)/2 * (q99 − q01 + 1e−6) + q01`（quantile，pi05）。
- 6 维是 **delta（目标增量）**，单位"环境动作单位"：pos 乘 **0.02 m/轴**，rot 乘 **0.097 rad**。
- dim 3/4（roll/pitch）**无权限**：环境每步把 roll 覆写为 π、pitch 覆写为 0；只有 dim 5（yaw）可转。
- **EMA 在执行侧**：`env‑side actions = 0.2*new + 0.8*prev`，顺序是"先 EMA、后乘阈值"；调用方必须传原始动作。
- state 30 维：`joint_pos(7) | joint_vel(7) | fingertip_quat(4) | ee_linvel(3) | ee_angvel(3) | prev_actions(6)`，
  其中 `prev_actions` 是**环境 EMA 之后**的动作。
- prompt：`insert the peg into the hole`；pi0.5 把 state 量化成 256 桶后拼进文本
  （`Task: …, State: …;\nAction: `），实测有效 token 124/200。
