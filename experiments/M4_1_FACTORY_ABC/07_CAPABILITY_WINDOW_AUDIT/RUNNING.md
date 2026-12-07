# M4.1-07 复现命令（全部只读原始资产；不训练、不改资产）

分支 `m4.1-factory-abc`。远程 `m361-lab`，Isaac python `/home/student4/IsaacLab/env_isaaclab/bin/python`。

## 1. 碰撞几何实测（02）— 必须在 m361-lab 上跑（需要 `pxr`，不需要 GPU/Isaac）

```bash
# 上传脚本
scp audit_collision_geometry.py m361-lab:/home/student4/experiments/M4_1_FACTORY_ABC/07_CAPABILITY_WINDOW_AUDIT/
# 运行（约 50 s，纯 CPU）
ssh m361-lab "cd /home/student4/experiments/M4_1_FACTORY_ABC/07_CAPABILITY_WINDOW_AUDIT &&   nohup /home/student4/IsaacLab/env_isaaclab/bin/python audit_collision_geometry.py     --hole /tmp/https/omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/IsaacLab/Factory/factory_hole_8mm.usd     --peg  /tmp/https/omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/IsaacLab/Factory/factory_peg_8mm.usd     --out-dir /home/student4/results/M4_1/capability_window/geometry > /dev/null 2>&1 &"
# 取回
scp -r m361-lab:/home/student4/results/M4_1/capability_window/geometry/* results/M4_1/capability_window/geometry/
```

## 2. 三维扫掠（03）— 本地 CPU（只用 numpy）

```bash
python3 sweep_3d_geometry.py   --geometry results/M4_1/capability_window/geometry/geometry_summary.json   --out-dir  results/M4_1/capability_window/sweep   --pose-cases results/M4_1/capability_window/sweep/pose_cases.json     # ~3 min
```

## 3. A1 20 集表（01）— 本地 CPU，输入是 Stage 1 的产物

```bash
# Stage 1 产物在远程 results/M4_1/a1_baseline/（runner 写 .json/.jsonl/.complete）
scp 'm361-lab:/home/student4/adaptive_vla_assembly/results/M4_1/a1_baseline/a1_baseline_ep0*' results/M4_1/capability_window/stage1/
scp m361-lab:/home/student4/adaptive_vla_assembly/results/M4_1/a1_baseline/summary.json            results/M4_1/capability_window/stage1/
python3 stage1_audit.py --stage1-dir results/M4_1/capability_window/stage1                         --out-dir  results/M4_1/capability_window/stage1
```

## 4. 控制权限（04）— 本地 CPU

```bash
# env 源码快照（只读拷贝，用于定位 roll/pitch 覆盖行并计算 SHA256）
scp 'm361-lab:/home/student4/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/factory/*.py'     results/M4_1/capability_window/source_snapshot/
python3 control_authority.py --source-dir results/M4_1/capability_window/source_snapshot                              --jsonl results/M4_1/capability_window/stage1/a1_baseline_ep000.jsonl                              --out-dir results/M4_1/capability_window/control
```

## 5. SHA256

```bash
cd results/M4_1/capability_window && sha256sum -c <(grep -v '^#' SHA256SUMS | grep -v REMOTE:)
```

## 硬约束（本目录所有脚本都遵守）

- 不写、不替换任何 `.usd`；不碰 peg / 孔内径 / 孔底 / 官方 success / reward / A1 checkpoint。
- 不改 Stage 1 / Stage 2 的运行；不并发占用 GPU（Stage 2 运行期间不启动 Isaac）。
- 单进程串行；长任务用 `nohup` + 轮询。
