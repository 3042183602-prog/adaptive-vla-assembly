# scripts/m3_3_eval.py 逐 hunk 审查（M3.5 vs M3.6.1）

归类依据：仅统计该 hunk 的**新增行**中出现的特征标记。

| hunk | 原文件位置 | +行 | -行 | 归类 | M3.6.1 标记 | M3.5 标记 |
|---|---|---|---|---|---|---|
| 1 | -79,6 | 7 | 0 | M3.6.1 | M3.6.1 | - |
| 2 | -199,6 | 18 | 0 | M3.6.1 | quat_angle_deg, tilt_error_deg | - |
| 3 | -339,6 | 2 | 0 | M3.5 | - | hidden_log, raw_log |
| 4 | -365,6 | 1 | 0 | M3.5 | - | raw_log |
| 5 | -381,6 | 1 | 0 | M3.5 | - | hidden_log |
| 6 | -485,22 | 25 | 2 | MIXED (M3.5 + M3.6.1) | A_MEAN_NP, A_STD_NP, M3.6.1 | is_takeover, l1_count, probe_expert |
| 7 | -514,21 | 55 | 2 | MIXED (M3.5 + M3.6.1) | A_MEAN_NP, A_STD_NP, M3.6.1 | dump_visual, hidden_log, l1_count |
| 8 | -538,6 | 5 | 0 | M3.6.1 | M3.6.1, prev_action = torch.as_tensor | - |
| 9 | -583,12 | 35 | 1 | M3.6.1 | M3.6.1, a.arm, action_saturated | - |

统计：{'M3.6.1': 4, 'M3.5': 3, 'MIXED (M3.5 + M3.6.1)': 2}
