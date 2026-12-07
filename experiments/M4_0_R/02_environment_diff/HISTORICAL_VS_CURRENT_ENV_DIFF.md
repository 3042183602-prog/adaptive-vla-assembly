# HISTORICAL vs CURRENT ENVIRONMENT DIFF (M4.0-R)

状态：**PASS（差异已查证）**。本表只记录可追溯来源；查不到的项写"未查证"，不补猜。
历史运行 = 2026-11-27/28 的 frozen PPO Factory.pth 在原始 factory 资产上的 20 Episode 评估。
当前 M4.0 = 2026-12-07 的 pi0.5 A1 + ActionBridge 在 Stage 0 自建资产上的 A3 28 Episode。
两者不是同一个环境 + 不是同一个策略；本表把"环境差异"和"策略差异"分开。

来源缩写：
- **EVAL** = /home/student4/m3_1_eval.py、/home/student4/m3_1_eval2.log、/home/student4/m3_1_eval/evaluation_20.json、/home/student4/eps.txt（原始 Episode 日志；见 manifests/historical_evidence.json）
- **CFG** = /home/student4/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/factory/factory_tasks_cfg.py
- **ENV** = /home/student4/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/factory/factory_env.py
- **M4RUN** = experiments/M4_0/01_action_bridge/run_closed_loop.py
- **GEO** = docs/M3.13_GEOMETRY_AUDIT.md + results/m3_13_vla_closed_loop/geometry_audit.json
- **REG** = /home/student4/results/stage0/registry/environments.json
- **A3** = results/M4_0/trackA/a3_baseline/（28 Episode，4,172 次 env.step）

## 0. 一句话

历史 507 µm 是**原始 9.0 mm 盲孔 + 45°×1 mm 孔口倒角 + 盲孔底 z=0**；Stage 0 是**8.026–9.386 mm 通孔 + 0–20 µm 倒角 + 孔底 z=−3 mm**。success=max(depth)>20 mm 在两者上几何含义不同：原始资产上 24.99 mm 是**碰到底板**；Stage 0 上 >20 mm 只有在 peg 真正进入孔后才可能是插入，否则只是孔外下移。

## 1. 21 项逐项对照

| # | 项目 | 历史（原始资产 / PPO） | 当前 M4.0（Stage 0 / pi0.5） | 一致? | 查证来源 |
|---:|---|---|---|---|---|
| 1 | robot 型号 / DOF | Franka Panda，7 臂 DOF + 2 指；panda_fingertip_centered 为 TCP | 同一 robot、同一 TCP、同一 7+2 DOF | YES | CFG factory_tasks_cfg.py:134-176；ENV _init_tensors；M4RUN PEG_BODY/HOLE_BODY |
| 2 | peg 尺寸 | 直径 7.986009 mm（直壁 7.985990–7.986009），长 50.000001 mm；两端 0.5×0.5 mm、45° 倒角 | 同一 factory_peg_8mm.usd（M4 没有替换 peg） | YES | GEO §1；CFG Peg8mm；原始 peg SHA256 b5040c8c… |
| 3 | hole 尺寸 / 拓扑 | 原始孔：直壁直径 8.997851–9.000010 mm；有效孔深 25.000 mm；**盲孔**，孔底 z=0，z<0 为 3 mm 实心底板 | Stage 0 资产：直壁直径 8.023851–9.386000 mm；**通孔**，孔底 z=−3 mm，块高 28 mm | **NO** | GEO §2.2/§2.3；REG clearance_um/collision_profile；M4RUN build_env |
| 4 | 名义间隙 | 径向 505.921–507.005 µm（直径 1011.842–1014.010 µm） | 实际径向 18.04–706.74 µm（档位 20/40/70/130/260/700，档内 +0…+8）；M4 A3 实际用到 18–708 µm | **NO** | GEO §3；REG；A3 per_env |
| 5 | 57 µm 口径 | **不是原始资产的物理间隙**。它来自 task cfg Hole8mm.diameter=0.0081 m 与 peg=0.007986 m 的标称差 (8.1−7.986)/2=57 µm；原始 USD 实际是 9.0 mm 孔，物理 507 µm | 当前 task cfg 仍是 Hole8mm.diameter=0.0081（57 µm 标称），但实际碰撞资产被替换成 Stage 0 的 20–700 µm；57 µm 不能代表 A3 的物理孔 | **NO / 口径混淆** | CFG Hole8mm.diameter=0.0081、Peg8mm.diameter=0.007986；GEO §0.3、§3；REG |
| 6 | 倾角（初始/残余） | 初始 hand roll/pitch 噪声 0；yaw 噪声 ±0.785 rad；fixed yaw 360°。失败帧曾测到 **2.026°** 残余倾角 | 同一 reset 分布；Stage 0 registry 有 0/0.3/0.6° mount_tilt_deg，但 **A3 runner 明确 mount_tilt_applied=False，未施加**；实际倾角由物理接触产生 | 部分 YES / 部分 NO | CFG PegInsert.hand_init_orn_noise；M4RUN build_env meta mount_tilt_applied=False；GEO/§10.2 |
| 7 | 孔口倒角 | **45.00°，轴向 1.000 mm、径向 1.000 mm**；孔口平面 r=5.500 mm | Stage 0 S0/S1/S2 的 chamfer_um 为 0 / 0 / 7.2 µm；L040_S0 13.2 µm；L070_S0 20 µm；L260_S0 20 µm。最大 20 µm，**比原始小 50 倍**；且倒角只覆盖顶部 1.5 mm | **NO** | GEO §2.2；REG chamfer_um/chamfer_frac；stage0_design.json chamfer_rule |
| 8 | 初始位置 / 姿态 / 抓持 | Factory reset：fixed pos noise ±0.05 m；fixed yaw U(0,360°)；held pos noise [0.003,0,0.003] m；hand pos noise [0.02,0.02,0.01] m；hand orn noise yaw ±0.785 rad；grasp 由 reset IK 放在孔口上方 47 mm | 同一 Factory reset 代码；A3 只用 cfg.seed=20270601+100000*env_idx+ep 控制随机流；没有额外固定初始位姿 | YES（分布）/ 实际抽样不同 | CFG PegInsert；ENV _reset_idx/set_pos_inverse_kinematics；M4RUN reset_env |
| 9 | 碰撞几何 | 原始孔：visual 与 collision **同一 mesh**（1897 点/3806 三角形），approximation=sdf，SDF API=True，无显式 sdfResolution | Stage 0：visual 仍是原始 1897/3806 mesh（哈希 90fb83bb…），collision 是独立 bore_collision（3072/6144），sdf、sdfResolution=8192；visual 与 collision **不一致** | **NO** | GEO §2.1/§2.5；REG asset_checks.one_visual_one_collider；USD 哈希 |
| 10 | physics dt | 0.008333333333 s（1/120） | 同一 0.008333333333 s | YES | EVAL log "Physics step-size"；M4RUN meta physics_dt；ENV sim.dt |
| 11 | substeps / decimation | 8 个 physics substep / control step | 同一 decimation=8 | YES | EVAL log "Environment step-size 0.0666667"；M4RUN meta decimation |
| 12 | 控制频率 | 15 Hz（0.0666667 s） | 同一 15 Hz | YES | 同上 |
| 13 | action space | 6-D delta：3 位置增量（×0.02 m/unit）+ 3 轴角增量（×0.097 rad/unit）；EMA 0.2*new+0.8*prev；位置 target 相对 fixed frame 裁剪 ±0.05 m；**env 每步强制 roll=π、pitch=0，只有 yaw 有权限** | 同一 action space、同一 EMA、同一裁剪；ActionBridge 只做反归一化 + clip，不额外 EMA；A3 记录 bridge==direct | YES（接口）/ 有效 DOF 只有 4 | ENV _pre_physics_step/_apply_action:218,276-321；M4RUN；action_bridge.py；A1 audit |
| 14 | controller / 低层执行 | frozen PPO 输出 6-D action → Factory Cartesian impedance（compute_dof_torque）→ 7 关节力矩；PD 增益、质量阵、雅可比由 env 提供 | pi0.5 A1 输出 6-D action → ActionBridge → 同一 Factory Cartesian impedance / 同一关节力矩路径 | **策略不同，低层同一** | ENV generate_ctrl_signals；M4RUN env.step；A1 audit bridge==direct |
| 15 | reward | Factory 原生：keypoint baseline/coarse/fine + action penalty + engaged/success；success_threshold=0.04 | 完全同一 reward 函数和尺度；M4 没有改 reward | YES | ENV _get_factory_rew_dict；CFG PegInsert；git 无 reward 改动 |
| 16 | success 判据 | 官方 _get_curr_successes(check_rot=False)：xy 距离 < 2.5 mm **且** z_disp < height×0.04 = 1 mm。历史 eval 读 logs_rew_curr_success | 同一官方判据；**但 A3 run_closed_loop.py:391 传 check_rot=True**，额外要求 curr_yaw < ee_success_yaw=0.0。这是 A3 runner 的额外条件，不是 env 默认 | **NO（A3 runner 额外 yaw 条件）** | ENV _get_curr_successes:348-387；EVAL success_from_infos；M4RUN line 391；CFG ee_success_yaw=0.0 |
| 17 | termination | 时间到：episode_length_buf >= max_episode_length-1，149 步；无成功提前终止 | 同一终止；A3 记录 149 步 | YES | ENV _get_dones；EVAL/A3 steps=149 |
| 18 | termination 与 auto-reset | 149 步 done；eval 循环 break | A3 记录 auto_reset_steps=1，但 episode 仍记录 149 步 | 基本 YES | A3 summary；EVAL |
| 19 | observation | 19-D policy：fingertip_pos_rel_fixed(3)+quat(4)+linvel(3)+angvel(3)+prev_actions(6)；无接触通道 | 同一 19-D；pi0.5 state 是 30-D 当前 proprio（7+7+4+3+3+6），**无接触通道、无历史** | YES（Factory 侧）/ pi0.5 侧另有 30-D 契约 | ENV _get_observations；pi05_common.py STATE_LAYOUT |
| 20 | 接触传感器 | 历史 stock eval **没有显式 ContactSensor**；只在需要时由 env 的 activate_contact_sensors 提供原始接触 | M4/A3 显式加 ContactSensorCfg（peg→hole），只读，不改 physics；force_matrix_w 原始 wrench 被记录 | 读取方式不同，物理不变 | M4RUN build_env；stage0_stock_test.py；A3 rows contact_force |
| 21 | 视觉资产 / 相机 | 历史 PPO 是**状态策略**，不用相机；149 步的成功只依赖 19-D 状态 | pi0.5 用 2 路 224×224 相机；M4 的相机输入是 **M3.12.1 录制帧**，不是当前状态渲染（vision.closed_loop=False）；视觉孔半径仍是 507 µm，碰撞孔是 20–700 µm | **NO（视觉通道非闭环 + visual/collision 不一致）** | M4RUN vision 字段；GEO §2.5；A3 vision_frame |

## 2. 关键等价性判断

### 2.1 max_depth 24.99 mm 在原始资产上是什么

- 原始孔口 z=25 mm，孔底 z=0 mm；peg 长 50 mm，held_pos 是 peg 下端。
- 成功时 held_pos 在孔口下 24.99 mm，即 peg 下端接近 z=0 的**盲孔底板**；max_depth 不再增加是底板接触，不是穿过。
- 官方 success 还要求 xy<2.5 mm、z_disp<1 mm；24.99 mm 同时满足，故 3/3 成功是**盲孔插到底**。

### 2.2 Stage 0 通孔的 25 mm 不等价

- Stage 0 孔底 z=−3 mm，通孔；如果 peg 真的要达到 z_disp<1 mm，peg 下端需要到 z≈0（孔口下 25 mm），但**没有底板**，可以继续穿出。
- 因此 depth>25 mm 在 Stage 0 上**不是成功证据**：既可能是插入后穿出，也可能是孔外下移。A3 的 163 个 depth>25 步里，横向误差最小 49.3 mm（按 A3 的 fingertip 口径；见 §3 口径警告），证明这些步不在孔内。
- 反过来，原始资产的 success 不能直接搬到 Stage 0；Stage 0 需要“进入 + 到 z≈0”两个条件同时成立。

### 2.3 必须记录的口径错误（A3 runner）

run_closed_loop.py 的 measure() 把 fingertip_midpoint_pos 当作 tip_pos，并用它算 depth_mm。历史 stock 脚本用的是 held_pos（peg 下端）。两者相差一个“夹爪→peg 下端”的固定偏置；A3 的 depth_mm 因此整体偏负（起始 −44 mm 左右），不能直接与历史的 24.99 mm 比较。A3 的 success 仍来自官方 _get_curr_successes，所以 **0/28 的 success 结论不受这个口径错误影响**；但 depth>25、lateral 49.3 mm 这些派生量必须重算。M4.0-R 的新脚本 repro_ppo_steps.py 和 diagnostic_insert.py 使用 held_pos。

## 3. 结论

- 历史成功（19/20，3/3 复现）跑在**原始盲孔 + 507 µm + 1 mm 倒角**上；M4.0 的 0/28 跑在**Stage 0 通孔 + 18–708 µm + ≤20 µm 倒角**上。**H1 成立**：不是同一个环境。
- 历史 checkpoint、配置、Episode 日志已找到并哈希；见 manifests/historical_evidence.json。
- 不能把“历史 3/3”当作“当前 Stage 0 可达”；也不能把“Stage 0 0/28”当作“PPO 不会插”。两个结论必须分开写。
