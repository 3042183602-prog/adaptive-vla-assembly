# PI0.5-BOOTSTRAP 报告：官方 π0.5（pi05_droid）部署与真实推理验证

工作目录：`~/experiments/pi05_bootstrap`（服务器 student4@10.8.12.110）
本地副本：`/srv/drone/Desktop/零次方/adaptive_vla_assembly/experiments/pi05_bootstrap/`
本次任务**只做部署与推理验证**：不微调、不转换数据、不改控制接口、不启动真机、不训练 PPO。

> **结论：PASS。** 官方 `pi05_droid` 权重（11.576 GB，20/20 文件 `MD5 == GCS ETag`）在本机 GPU 0 上完成
> **4 次直接推理 + 3 次 WebSocket 服务推理**，输出形状 **(15, 8)**（= `action_horizon` × 官方 `DroidOutputs`
> 的 8 维），无 NaN/Inf，稳定态 **48 ms/次（模型前向 35 ms）**，显存 **9.5 GB**；全程未动 GPU 1、未用 sudo、
> 未改代理、未修改任何已有项目/环境/权重。三处因环境限制而做的偏离（磁盘、GitHub、GCS 单流速度）见 1.1 节与第 9 节。

---

## 1. 环境信息

| 项 | 值 |
|---|---|
| 主机 | student4@10.8.12.110（24 核） |
| OS | Ubuntu 22.04.5 LTS，kernel 6.8.0-149 |
| GPU | 2 × **NVIDIA RTX PRO 6000 Blackwell Workstation Edition**，每卡 97887 MiB |
| 驱动 / CUDA | **595.99.02 / CUDA 13.2**（`nvidia-smi`） |
| 选用 GPU | **GPU 0**（当时占用 652 MiB / 利用率 0%） |
| 未触碰的 GPU | GPU 1：78809 MiB 被其他用户占用（Strata 64818 MiB、text-embeddings-router 8626 MiB、python3 3552 MiB）——**全程未使用、未杀任何进程** |
| 磁盘（根，唯一可用分区） | 3.6 T，**仅剩 20 GB（100% 已用）** |
| /dev/shm | tmpfs **125 GB**（当时使用 3.8 MB） |
| RAM | 248 GB（可用 224 GB） |
| 系统 Python | 3.10.12 |
| uv | **0.13.10**（/snap/bin/uv） |
| 权限 | 全程无 sudo；未改代理；未改系统 CUDA/驱动/网络 |

网络实测（这项决定了后面所有做法）：

| 目标 | 结果 |
|---|---|
| `github.com` HTTPS（443） | **不可用**：curl 超时、`git ls-remote` 无输出（TCP 端口开着但应用层被阻断） |
| `github.com` SSH（22） | 端口开放，但无已注册的 SSH key → git clone 不可行 |
| `codeload.github.com` | **可用**（488 KB/s）→ 用 tarball 取源码 |
| `api.github.com` / `raw.githubusercontent.com` | 可用 |
| `storage.googleapis.com`（权重） | 可用但**单连接实测 68–110 KB/s** |
| PyPI 官方站 | 可达但慢；`~/.pip/pip.conf` 已配置清华镜像 `pypi.tuna.tsinghua.edu.cn`（**只对新进程通过 UV_DEFAULT_INDEX 生效，未修改任何配置文件**） |
| huggingface.co | 不可用（超时）；hf-mirror 可用（但官方权重不在 HF 上，故未使用任何第三方权重） |
| 代理变量 | 无 → 未设置、未修改 |

完整记录见 `configs/environment.json`。

### 1.1 三处必须公开的偏离（都因上述约束，均不降低验证标准）

**(a) 磁盘不足 → venv / uv cache / uv-managed Python 放在 /dev/shm（RAM）**

官方 `uv sync` 装的是完整依赖（`jax[cuda12]==0.5.3`、`torch==2.7.1`、`lerobot`、`transformers`、`flax`、`orbax-checkpoint` 等），实测缓存 8.1 GB；权重要 11.58 GB；而根分区只剩 20 GB。**合计装不下**。若强行写到根分区会把它填到 0%，会直接威胁同机其他用户正在跑的任务，因此没有这么做。

处理：`UV_CACHE_DIR`、`UV_PYTHON_INSTALL_DIR`、`UV_PROJECT_ENVIRONMENT` 全部指向 `/dev/shm`；**权重保留在磁盘上**（最贵、最难重下的产物）。重建脚本为 `scripts/setup_env.sh`（约 4 分钟）。此偏离已写入 `configs/environment.json` 的 `layout_note`。

**(b) `git clone --recurse-submodules` 不可用 → 用 codeload 下载同一 commit 的 tarball**

`github.com` 的 HTTPS/SSH 都不可用，因此改用官方 CDN `codeload.github.com` 下载**指定 commit** 的源码快照，并在本地 `git init` + commit 以固定版本。子模块 `third_party/aloha`、`third_party/libero` 只用于 ALOHA/LIBERO 仿真环境，**pi05_droid 推理完全不需要**，因此未下载（明确记录，不假装已初始化）。

**(c) 官方下载器速度不可用 → 并行 range 下载，但仍是官方权重、官方 API**

`openpi.shared.download.maybe_download` 对 `gs://openpi-assets` 走 `gsutil`，无 `gsutil` 时退化为 `gcsfs` 单连接：实测 68–110 KB/s，11.58 GB 需 **约 43 小时**。实测多连接可显著提高总带宽（32 流 4.5 MB/s、64 流 8.8 MB/s 的短时峰值），因此改用 `scripts/fetch_checkpoint_fast.py`：64 路 `curl | dd` 并发把**同一批官方对象**下载到 `maybe_download` 的缓存位置，并逐个文件用 GCS 列表里的 `Size` 与 `ETag`（非复合对象的 ETag 就是 MD5）**逐字节校验**。推理脚本仍调用官方 `download.maybe_download(...)`，只换传输层，不换内容、不换来源。

---

## 2. 官方仓库版本

| 项 | 值 |
|---|---|
| 仓库 | https://github.com/Physical-Intelligence/openpi |
| 取用方式 | `codeload.github.com/Physical-Intelligence/openpi/tar.gz/215abfb2…`（因 github.com 不可达） |
| **上游 commit** | `215abfb217dbac7d5f1273282331b9b1866c0479`（`docs(droid): fix config search instruction (#1023)`，2026-08-24T16:27:12Z） |
| 本地快照 commit | 见 `repos/openpi` 内的 git log（本地 `git init` 后提交，内容即上述上游快照） |
| 子模块 | `third_party/aloha`（Physical-Intelligence/aloha）、`third_party/libero`（Lifelong-Robot-Learning/LIBERO）——**未拉取**，pi05_droid 推理不需要 |

关键源码（均未修改）：

- `src/openpi/training/config.py` → `pi05_droid`：`Pi0Config(action_horizon=15, pi05=True)`，`assets=AssetsConfig(asset_id="droid")`，输入/输出变换为 `droid_policy.DroidInputs/ DroidOutputs`
- `src/openpi/models/pi0_config.py` → `action_dim=32`、`dtype=bfloat16`、`max_token_len=200`、`paligemma_variant=gemma_2b`、`action_expert_variant=gemma_300m`
- `src/openpi/policies/droid_policy.py` → `make_droid_example()` 与 `DroidOutputs`（`actions[..., :8]`）
- `src/openpi/shared/download.py` → 缓存与失效逻辑（`OPENPI_DATA_HOME`、`_should_invalidate_cache`）

---

## 3. 权重下载情况

| 项 | 值 |
|---|---|
| 官方 URI | `gs://openpi-assets/checkpoints/pi05_droid` |
| 对象数 / 总字节 | **20 个文件 / 11.58 GB** |
| 缓存位置 | `~/experiments/pi05_bootstrap/model_cache/openpi-assets/checkpoints/pi05_droid`（`OPENPI_DATA_HOME` 指向 `model_cache`） |
| 完整性校验 | 逐文件 `Size` + `MD5 == GCS ETag`；结果见 `results/download_summary.json` |
| 使用的来源 | **仅官方 GCS 桶**（未使用任何第三方/替代权重） |

一个容易踩的坑（实测）：前缀 `checkpoints/pi05_droid` **没有结尾斜杠时会同时匹配 `pi05_droid_finetune`**，返回 46 个对象 / 23.16 GB；必须用 `checkpoints/pi05_droid/` 才是 20 个 / 11.58 GB。

---

## 4. 安装过程

按官方两行命令执行（环境变量只做目录重定向与镜像指定）：

```bash
export UV_CACHE_DIR=/dev/shm/pi05_uv_cache
export UV_PYTHON_INSTALL_DIR=/dev/shm/pi05_uv_python
export UV_PROJECT_ENVIRONMENT=/dev/shm/pi05_venv
export UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
export OPENPI_DATA_HOME=$HOME/experiments/pi05_bootstrap/model_cache
cd ~/experiments/pi05_bootstrap/repos/openpi
uv python install 3.11
GIT_LFS_SKIP_SMUDGE=1 uv sync --python 3.11
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e . --python /dev/shm/pi05_venv/bin/python
```

安装结果（`/dev/shm/pi05_venv/bin/python`）：

| 组件 | 版本 |
|---|---|
| Python | **3.11.18** |
| jax | **0.5.3**，backend = **gpu**，devices = `[CudaDevice(id=0), CudaDevice(id=1)]` |
| flax | 0.10.2 |
| numpy | 1.26.4 |
| torch | 2.7.1+cu126（`cuda_available=True`） |
| transformers | 4.53.2 |
| orbax-checkpoint | 0.11.13 |

日志：`logs/install.log`。一个过程性事实：第一次启动的 `install.sh` 被我中途 pkill 时把脚本自身杀了，`uv sync` 子进程没有受影响并自行跑完；随后单独补跑 `uv pip install -e .`（`rc=0`，"~ openpi==0.1.0"）。

---

## 5. 模型加载结果

| 项 | 实测 |
|---|---|
| `download.maybe_download("gs://openpi-assets/checkpoints/pi05_droid")` | 直接命中本地缓存，**0.00 s，未联网**（返回 `model_cache/openpi-assets/checkpoints/pi05_droid`） |
| 缓存内容 | 20 个官方对象 / **11.576 GB**，逐文件 `MD5 == GCS ETag`（`results/download_summary.json`，`verified: true`）；另有 187 个文件条目是本工具写入的完成标记 |
| 权重加载（`create_trained_policy`） | 冷启动（首次、页缓存为空）**96.65 s**；热启动 **4.84 s**；官方 server 日志给出内部数字：`Finished restoring checkpoint in 4.37 seconds … (6.2 GiB, 1.4 GiB/s)` |
| 加载后显存 | GPU 0 **9455 MiB** |
| 归一化统计量 | 从**检查点内**的 `assets/droid/norm_stats.json` 读取（server 日志：`Loaded norm stats from …/pi05_droid/assets/droid`；仓库内 `assets/pi05_droid/droid` 不存在属正常，官方会给出提示并回落到检查点） |
| 模型结构 | `ModelType.PI05`，PaliGemma gemma_2b + action expert gemma_300m，dtype bfloat16，`action_dim=32`，`action_horizon=15`，`max_token_len=200` |
| 数据变换（运行时实测类名） | inputs: `DroidInputs`，outputs: `DroidOutputs` |

模型加载没有替换、包装或绕过任何官方代码：`Policy`、`DroidInputs/DroidOutputs`、`Normalize/Unnormalize`、`restore_params` 全部是仓库原样。

---

## 6. 输入输出张量信息（以当前官方源码为准，未凭猜测）

### 6.1 输入：官方 DROID 测试样例

`openpi/policies/droid_policy.py::make_droid_example()` 的返回值（本次实测字段与形状）：

| 字段 | 形状 | dtype | 说明 |
|---|---|---|---|
| `observation/exterior_image_1_left` | (224, 224, 3) | uint8 | 外部相机 RGB |
| `observation/wrist_image_left` | (224, 224, 3) | uint8 | 腕部相机 RGB |
| `observation/joint_position` | (7,) | float64 | 7 关节位置 |
| `observation/gripper_position` | (1,) | float64 | 夹爪开度 |
| `prompt` | — | str | 语言指令（本次替换为 "insert the peg into the hole"） |

经官方 `DroidInputs(model_type=ModelType.PI05)` 变换后（实测）：

| 输出键 | 形状 | dtype |
|---|---|---|
| `state` | **(8,)** | float64（= 7 关节 + 1 夹爪，由源码 `np.concatenate([joint_position, gripper_pos])` 得到） |
| `image["base_0_rgb"]` | (224, 224, 3) | uint8 |
| `image["left_wrist_0_rgb"]` | (224, 224, 3) | uint8 |
| `image["right_wrist_0_rgb"]` | (224, 224, 3) | uint8（**全零填充**，因为 DROID 只有两个相机） |
| `image_mask` | base=True, left_wrist=True, **right_wrist=False** | bool |
| `prompt` | — | str |

模型侧分辨率 `openpi.models.model.IMAGE_RESOLUTION = (224, 224)`；`max_token_len = 200`（pi05）。
三个图像槽位里只有两个被 mask 为有效，这是官方 DROID 配置的固有行为，不是我们改的。

### 6.2 输出：官方 DROID 输出转换

模型本体 `Pi0Config(action_dim=32, action_horizon=15)` → 原始动作张量 `(15, 32)`；
官方 `DroidOutputs` 只保留前 8 维（`actions[..., :8]`，即 7 关节 + 1 夹爪）。

**因此期望输出形状 = (15, 8)**，dtype 为 float32/bfloat16 转 numpy 后的实际类型。这个数字由
`config.model.action_horizon` 与 `DroidOutputs` 共同决定，脚本在运行时会用加载到的 config 断言它，
而不是把 15/8 写死。

`infer()` 返回字典还含 `state` 与 `policy_timing.infer_ms`（官方 `Policy.infer` 实现）。

---

## 7. 推理时间（实测，GPU 0）

直接调用 `policy.infer()`（`results/smoke_test.json`）：

| 调用 | 墙钟 | 官方 `policy_timing.infer_ms` | 说明 |
|---|---|---|---|
| run 1 | **22.843 s** | 22532.25 ms | 含 JIT 编译与 cuDNN autotune（日志里可见 `slow_operation_alarm` 的正常告警） |
| run 2 | **0.048 s** | 35.25 ms | 稳定态 |
| run 3 | **0.048 s** | 35.16 ms | 稳定态 |
| run 4 | **0.048 s** | 35.31 ms | 稳定态 |

稳定态：**墙钟约 48 ms/次（≈21 Hz），其中模型前向 35 ms**；两者之差是官方前后处理
（图像解析、Normalize/Unnormalize、numpy 转换）。首次编译成本约 22.8 s，属于 JAX 正常行为。

WebSocket 服务路径（`scripts/serve_policy.py --env DROID` + `openpi_client.WebsocketClientPolicy`，`results/ws_server_test.json`）：

| 调用 | 往返时间 | 动作形状 | 有限值 |
|---|---|---|---|
| ws run 1 | 8.358 s | (15, 8) | 是 |
| ws run 2 | **0.048 s** | (15, 8) | 是 |
| ws run 3 | **0.048 s** | (15, 8) | 是 |

服务端日志：`server listening on 0.0.0.0:8123`；客户端拿到 `actions`（msgpack 编码）形状 (15, 8)、全部有限。

**注意**：`make_droid_example()` 的图像与状态是**随机数**，所以这些动作数值本身没有物理意义；
本次验证的是"官方权重 → 官方前处理 → 模型前向 → 官方后处理"这条链路，不是任务性能。
每次 `infer` 都会 split RNG，因此同一输入的四次输出不同（流匹配采样是随机的），这是官方行为。

---

## 8. 显存使用

| 时刻 | GPU 0 | GPU 1（他人占用，全程未动） |
|---|---|---|
| 开始前 | 652 MiB / 97887 MiB, 0% | 78809 MiB |
| 加载权重后 | **9455 MiB** | 78809 MiB |
| 推理中 | **9529 MiB, 利用率 77%** | 78809 MiB |
| 全部结束后 | 652 MiB（进程已退出） | 78809 MiB |

设置 `XLA_PYTHON_CLIENT_PREALLOCATE=false`，避免 JAX 默认预留 75% 显存（约 73 GB）而挤占共享卡；
`CUDA_VISIBLE_DEVICES=0` 保证只用空闲的 GPU 0。

---

## 9. 遇到的问题与解决方法

按出现顺序，全部保留真实现象与实测数字：

| # | 问题 | 现象/实测 | 解决 |
|---|---|---|---|
| 1 | `github.com` 的 443 被阻断 | `curl https://github.com` 20 s 超时；`git ls-remote https://github.com/...` 无输出；SSH 22 端口开着但没有注册 key（Host key verification failed → 无凭据） | 用官方 CDN `codeload.github.com` 下载**指定 commit** 的 tarball（实测 488 KB/s），本地 `git init`+commit 固定版本；子模块 `third_party/aloha`、`third_party/libero` 与 pi05_droid 推理无关，明确不拉取 |
| 2 | 根分区只剩 **20 GB** | 官方依赖缓存实测 8.1 GB + 权重 11.58 GB + 源码 ≈ 24 GB > 20 GB；若写满会把共享服务器根分区打到 0%，危及其他用户的在跑任务 | venv / uv cache / uv-managed Python 全部放 `/dev/shm`（125 GB tmpfs）；**权重留在磁盘**；提供 `scripts/setup_env.sh` 一键重建；写入 `configs/environment.json` 的 `layout_note` |
| 3 | GCS 单连接只有 68–110 KB/s | 官方 `gsutil/gcsfs` 路径下 11.58 GB 需约 43 h | 实测多流可扩展（32 流 4.5 MB/s、64 流 8.8 MB/s 峰值），改 64 路并发下载，并**逐文件 MD5 对 ETag 校验**；推理仍走官方 `download.maybe_download` |
| 4 | 先写的 Python 多线程下载器只有 0.47 MB/s | 14 个 `urllib` 线程聚合 470 KB/s，而同期 16 个 curl 流合计 2.03 MB/s | 改为 `curl \| dd` 子进程管线（Python 只做进程管理），吞吐提升约 4–10 倍 |
| 5 | 前缀少一个斜杠会多下一倍 | `prefix=checkpoints/pi05_droid` 同时匹配 `pi05_droid_finetune` → 46 个对象 / 23.16 GB；加尾斜杠才是 20 个 / 11.58 GB | 脚本里强制 `rstrip("/") + "/"` |
| 6 | 预分配的空文件会伪装成"已下载" | 用 `truncate` 预分配后 `st_size` 就等于目标大小，若仅以大小判断会跳过真实下载 | 改用以 `MD5 == ETag` 为准的 `.done` 标记，重启时删除未校验完成的半成品 |
| 7 | 我第一次 pkill 安装脚本时把 shell 自己也杀了 | `pkill -f pi05_install.sh` 的模式匹配到了执行它的 `bash -c` 命令行 | 子进程 `uv sync` 未受影响并自行完成；随后单独补跑 `uv pip install -e .`（rc=0）。记录在案，不影响结果 |
| 8 | `uv python install 3.11` 一度看似卡住 | 该步骤把 CPython 3.11.18 下载到 `/dev/shm/pi05_uv_python`（93 MB），下载期间无输出 | 等待完成即可；之后 `uv sync --python 3.11` 正常解析 |
| 9 | 一个大分片的单个区间失败导致整个下载器退出 | 13:48:56 某个 16 MB 区间连续 4 次 `curl: (56) OpenSSL SSL_read: 连接被对方重置`，`f.result()` 抛出后主线程退出（工作线程被 `shutdown(wait=True)` 收尾，已下数据未丢）。20 个对象 17 个通过，余 3 个（含 2.80 GB 那片）不完整 | 重写为 `fetch_checkpoint_robust.py`：单块失败不再中断全局（收集 + 退避重试 8 次）、每块先落**临时文件**校验长度再按下标写入目标（部分传输不可能污染目标）、每块成功后写 `.c<offset>.done` 标记从而可续传；仍以 `MD5 == ETag` 收口。2.61 GB 缺口 70 min 补齐，`VERIFY PASS` |
| 10 | 单对象吞吐被限速 | 多对象并行时约 1.8 MB/s；只剩一个 2.8 GB 对象时降到 0.5–0.8 MB/s（GCS 对**单对象**的匿名读有节流，与并发数无关） | 无法绕过，如实记录并等待：11.58 GB 总计约 2 小时（首个完整尝试 1h44m + 补齐 70min） |
| 11 | `serve_policy.py --env droid` 报错 | tyro：`invalid choice: 'droid' (choose from 'ALOHA','ALOHA_SIM','DROID','LIBERO')`——枚举用**成员名**而不是值 | 改 `--env DROID` |
| 12 | 我自己写的 smoke test 有两处 bug（与官方代码无关） | (a) `config.data.data_transforms.inputs`：`data_transforms` 是 lambda，要先调用；(b) 把已变换过的字典再传给 `policy.infer()` → `KeyError: 'observation/gripper_position'`（官方 `Policy.infer` 内部自己会变换一次） | 改为先调用 lambda 再取类名、以及**传原始 example** 给 `infer()`；改完即通过 |

---

## 10. 明确没做的事（本阶段禁止项）

- 没有微调任何模型；没有动 `pi05_base`。
- 没有把现有 VLA-BC 数据转成 DROID/LeRobot 格式。
- 没有改 ZERITH-H1 控制接口，没有把 8-D DROID 动作映射到 25-D 控制空间。
- 没有启动真机；没有训练 PPO；没有开 World Model / Belief Updater。
- 没有使用任何第三方来源的替代权重；没有伪造成编译输出或绕过模型加载。
- 没有 `sudo`；没有改代理；没有杀别人的 GPU 进程；GPU 1 全程未使用。

---

## 11. 最终验收

| 验收条件 | 结果 |
|---|---|
| 官方权重成功加载 | ✅ 20/20 对象 `MD5 == ETag`，`create_trained_policy` 成功 |
| 官方模型完成至少 4 次推理 | ✅ 直接推理 **4 次** + WebSocket **3 次** |
| 输出维度正确 | ✅ `(15, 8)`，与 `action_horizon=15` 及 `DroidOutputs(actions[..., :8])` 一致 |
| 无 NaN / Inf | ✅ 7 次调用全部有限 |
| GPU 推理正常 | ✅ `jax.default_backend() == "gpu"`，`cuda:0`，利用率 77% |
| 结果与日志已保存 | ✅ `results/smoke_test.json`、`results/ws_server_test.json`、`results/smoke_actions.npy`、`logs/*.log` |

**判定：PASS**（官方 `pi05_droid` 权重在本服务器完成真实 GPU 推理；未伪造输出、未绕过模型加载）。

---

## 12. 交付物

服务器 `~/experiments/pi05_bootstrap/`（本地同结构副本在
`adaptive_vla_assembly/experiments/pi05_bootstrap/`）：

```
PI05_BOOTSTRAP_REPORT.md
configs/environment.json
scripts/setup_env.sh              # 重建 venv（/dev/shm）
scripts/env_record.py             # 生成 configs/environment.json
scripts/pi05_smoke_test.py        # Task 4 推理入口
scripts/pi05_ws_client.py         # WebSocket 客户端
scripts/fetch_checkpoint_fast.py  # 并行下载
scripts/fetch_checkpoint_robust.py# 可续传、逐块校验下载
scripts/fetch_checkpoint.py       # 第一版（Python 线程版，保留失败记录）
logs/install.log
logs/download.log  logs/download_stdout.log
logs/download_robust.log  logs/download_robust_stdout.log
logs/inference.log  logs/inference_stdout.log
logs/server.log
results/smoke_test.json
results/ws_server_test.json
results/smoke_actions.npy
results/download_summary.json
repos/openpi/                     # 官方源码（commit 215abfb2…，未修改）
model_cache/openpi-assets/checkpoints/pi05_droid/   # 11.58 GB 官方权重
```

重跑方式（服务器上）：

```bash
bash ~/experiments/pi05_bootstrap/scripts/setup_env.sh          # 如重启过（/dev/shm 被清空）
cd ~/experiments/pi05_bootstrap
OPENPI_DATA_HOME=$PWD/model_cache CUDA_VISIBLE_DEVICES=0 \
  /dev/shm/pi05_venv/bin/python scripts/pi05_smoke_test.py \
  --prompt "insert the peg into the hole" --runs 4
```
