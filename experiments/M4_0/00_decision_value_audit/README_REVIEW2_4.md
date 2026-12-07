# M4.0-0 / 00_decision_value_audit — 审查二 + 审查四（真实仿真诊断）

本目录的 **Review 2 / Review 4** 脚本是诊断性离线实验，不是正式 A/B/C，也不进入部署路径。

| 审查 | 问题 | 脚本 | 结果 |
|---|---|---|---|
| Review 2 | 不同物理参数是否改变最优动作 | run_physics_action.py + physics_worker.py + finalize_physics.py | results/M4_0/decision_value_audit/physics_changes_action.json |
| Review 4 | 完美 Oracle Belief 能否改善策略 | estimate_belief.py + run_oracle_belief.py + merge_oracle.py | results/M4_0/decision_value_audit/oracle_belief.json |

报告：docs/M4.0-0_REVIEW2_PHYSICS_VALUE_AND_ORACLE.md

## 运行（m361-lab）

Isaac 与 JAX 仍是双进程；Review 2 不需要 π0.5，Review 4 需要先启动 M3.13 pi05_server.py。

    # Review 2 (two sequential single-env Isaac workers per physical pair)
    /home/student4/IsaacLab/env_isaaclab/bin/python -u \
      experiments/M4_0/00_decision_value_audit/run_physics_action.py \
      --out-dir results/M4_0/decision_value_audit/physics_changes_action
    /home/student4/IsaacLab/env_isaaclab/bin/python \
      experiments/M4_0/00_decision_value_audit/finalize_physics.py \
      --dir results/M4_0/decision_value_audit/physics_changes_action

    # Review 4: frozen Stage-0 ensemble estimate, then two envs
    /home/student4/IsaacLab/env_isaaclab/bin/python -u \
      experiments/M4_0/00_decision_value_audit/estimate_belief.py \
      --env-ids L020_S0,L260_S0 \
      --out results/M4_0/decision_value_audit/belief_estimates.json
    # start pi05_server.py on port 47841 (see report), then:
    /home/student4/IsaacLab/env_isaaclab/bin/python -u \
      experiments/M4_0/00_decision_value_audit/run_oracle_belief.py \
      --env-id L020_S0 --steps 20 --server-port 47841 \
      --belief-json results/M4_0/decision_value_audit/belief_estimates.json \
      --out results/M4_0/decision_value_audit/oracle_L020_S0.json
    /home/student4/IsaacLab/env_isaaclab/bin/python -u \
      experiments/M4_0/00_decision_value_audit/run_oracle_belief.py \
      --env-id L260_S0 --steps 20 --server-port 47841 \
      --belief-json results/M4_0/decision_value_audit/belief_estimates.json \
      --out results/M4_0/decision_value_audit/oracle_L260_S0.json
    python3 experiments/M4_0/00_decision_value_audit/merge_oracle.py \
      --files results/M4_0/decision_value_audit/oracle_L020_S0.json \
              results/M4_0/decision_value_audit/oracle_L260_S0.json \
      --out results/M4_0/decision_value_audit/oracle_belief.json

## 只读 / 不修改

不改 A1 checkpoint、π0.5 Player、decode、EMA、环境判据；不写 Stage 0；不覆盖 Review 1/3 的
action_authority.json、policy_inputs.json、SHA256SUMS.txt。本目录的 _probe_env.py
是既有并行审计文件，Review 2/4 只额外读取其几何事实，不依赖它执行。
