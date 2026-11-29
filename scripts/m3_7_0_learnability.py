#!/usr/bin/env python3
"""M3.7.0 offline learnability analysis of the L1 intervention (40 formal episodes)."""
import csv, glob, json, math
from pathlib import Path
import numpy as np

ROOT = Path('/home/student4/adaptive_vla_assembly')
DATA = ROOT / 'data' / 'm3_6_1' / 'raw' / 'm361_formal'
OUT = ROOT / 'data' / 'm3_7_0'; (OUT / 'plots').mkdir(parents=True, exist_ok=True)
POS_SCALE, ROT_SCALE, GAIN_XY, CLIP_SIGMA = 0.02, 0.097, 1.15, 3.0
T = np.arange(-15, 16)


def q2mat(q):  # xyzw
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


eps = []
for d in sorted(glob.glob(str(DATA / '*' / '*' / 'seed_*'))):
    d = Path(d); m = json.loads((d / 'meta.json').read_text()); z = np.load(d / 'arrays.npz')
    priv = z['privileged'].astype(np.float64); prop = z['proprio'].astype(np.float64)
    rel = priv[:, 21:24]; xy = np.linalg.norm(rel[:, 0:2], axis=1) * 1000; zz = rel[:, 2] * 1000
    hq = priv[:, 3:7]
    tilt = np.array([math.degrees(math.acos(np.clip(abs(q2mat(q)[2, 2]), -1, 1))) for q in hq])
    e = {'arm': m.get('arm', d.parents[1].name), 'group': d.parents[0].name, 'seed': int(m['seed']),
         'l1': int(m.get('l1_step', -1)), 'success': bool(m['success']),
         'xy': xy, 'z': zz, 'tilt': tilt, 'rel': rel,
         'bc_raw': z['action_raw'].astype(np.float64), 'bc_exec': z['action'].astype(np.float64),
         'ppo_raw': z['expert_action'].astype(np.float64),
         'lin': prop[:, 18:21], 'ang': prop[:, 21:24], 'steps': int(m['steps'])}
    eps.append(e)

fmt = lambda v: float(v)
act_rows, traj_rows = [], []
win_stats = []
for e in eps:
    K = e['l1']
    if K < 0:
        continue
    # executed PPO action = raw (env consumes the player output directly; BC gets clip+gain)
    ppo_exec = e['ppo_raw']
    for k in range(-15, 16):
        i = K + k
        if i < 0 or i >= e['steps']:
            continue
        b_raw, b_ex, p_raw = e['bc_raw'][i], e['bc_exec'][i], ppo_exec[i]
        act_rows.append({'arm': e['arm'], 'group': e['group'], 'seed': e['seed'], 'k': k, 'step': i,
                         'bc_raw_0': b_raw[0], 'bc_raw_1': b_raw[1], 'bc_raw_2': b_raw[2],
                         'bc_exec_0': b_ex[0], 'bc_exec_1': b_ex[1], 'bc_exec_2': b_ex[2],
                         'ppo_exec_0': p_raw[0], 'ppo_exec_1': p_raw[1], 'ppo_exec_2': p_raw[2],
                         'diff_xy': float(np.linalg.norm(p_raw[0:2] - b_ex[0:2])),
                         'diff_z': float(p_raw[2] - b_ex[2]),
                         'diff_norm': float(np.linalg.norm(p_raw - b_ex)),
                         'bc_sat': float(np.mean(np.abs(b_ex) > 0.999)),
                         'ppo_sat': float(np.mean(np.abs(p_raw) > 0.999)),
                         'bc_exec_z_m_per_step': float(b_ex[2] * POS_SCALE),
                         'ppo_exec_z_m_per_step': float(p_raw[2] * POS_SCALE)})
        traj_rows.append({'arm': e['arm'], 'group': e['group'], 'seed': e['seed'], 'k': k,
                          'xy_mm': float(e['xy'][i]), 'z_mm': float(e['z'][i]), 'tilt_deg': float(e['tilt'][i]),
                          'lin_speed': float(np.linalg.norm(e['lin'][i])), 'ang_speed': float(np.linalg.norm(e['ang'][i]))})
    w = {'arm': e['arm'], 'group': e['group'], 'seed': e['seed'], 'success': e['success'],
         'xy0': float(e['xy'][K]), 'z0': float(e['z'][K]), 'tilt0': float(e['tilt'][K])}
    k15 = min(K + 15, e['steps'] - 1)
    w['dz_window_mm'] = float(e['z'][K] - e['z'][k15])
    w['dxy_window_mm'] = float(e['xy'][K] - e['xy'][k15])
    w['d_tilt_window_deg'] = float(abs(e['tilt'][K] - e['tilt'][k15]))
    if e['arm'] == 'treatment':
        dif = e['ppo_raw'][K:K + 15] - e['bc_exec'][K:K + 15]
        w['diff_z_mean'] = float(dif[:, 2].mean()); w['diff_xy_norm_mean'] = float(np.linalg.norm(dif[:, :2], axis=1).mean())
        w['diff_norm_mean'] = float(np.linalg.norm(dif, axis=1).mean())
        w['diff_z_sign_consistency'] = float(np.mean(np.sign(dif[:, 2]) == np.sign(np.median(dif[:, 2]))))
        w['bc_sat_mean'] = float(np.mean(np.abs(e['bc_exec'][K:K + 15]) > 0.999))
        w['ppo_sat_mean'] = float(np.mean(np.abs(e['ppo_raw'][K:K + 15]) > 0.999))
        w['action_continuity'] = float(np.mean(np.linalg.norm(np.diff(e['ppo_raw'][K:K + 15], axis=0), axis=1)))
    win_stats.append(w)

with open(OUT / 'action_analysis.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(act_rows[0].keys())); w.writeheader(); [w.writerow(r) for r in act_rows]
with open(OUT / 'trajectory_analysis.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(traj_rows[0].keys())); w.writeheader(); [w.writerow(r) for r in traj_rows]

trt = [w for w in win_stats if w['arm'] == 'treatment']
ctl = [w for w in win_stats if w['arm'] == 'control']
def summ(sub, keys):
    out = {}
    for k in keys:
        v = [s[k] for s in sub if s.get(k) is not None and np.isfinite(s.get(k, np.nan))]
        if v: out[k] = {'mean': round(float(np.mean(v)), 3), 'sd': round(float(np.std(v, ddof=1)), 3) if len(v) > 1 else None, 'n': len(v)}
    return out
summary = {
 'n_windows': {'treatment': len(trt), 'control': len(ctl)},
 'action_semantics': {'bc_raw': 'actor output before clipping and before XY gain',
                      'bc_exec': 'clip(+-3 sigma of train action stats) then XY * 1.15',
                      'ppo_exec': 'official player output fed to env unchanged (|a|<=1 enforced by env semantics)',
                      'pos_scale_m_per_unit': POS_SCALE, 'rot_scale_rad_per_unit': ROT_SCALE, 'gain_xy': GAIN_XY},
 'treatment_action': summ(trt, ['diff_z_mean', 'diff_xy_norm_mean', 'diff_norm_mean', 'diff_z_sign_consistency',
                                'bc_sat_mean', 'ppo_sat_mean', 'action_continuity']),
 'treatment_effect': summ(trt, ['dz_window_mm', 'dxy_window_mm', 'd_tilt_window_deg']),
 'control_effect': summ(ctl, ['dz_window_mm', 'dxy_window_mm', 'd_tilt_window_deg']),
}
# success vs failure inside treatment
S = [w for w in trt if w['success']]; F = [w for w in trt if not w['success']]
summary['treatment_success_vs_failure'] = {
 'success': {'n': len(S), **{k: round(float(np.mean([s[k] for s in S])), 3) for k in
                             ('xy0', 'z0', 'tilt0', 'dz_window_mm', 'diff_z_mean', 'diff_norm_mean', 'bc_sat_mean', 'ppo_sat_mean')}},
 'failure': {'n': len(F), **{k: round(float(np.mean([s[k] for s in F])), 3) for k in
                             ('xy0', 'z0', 'tilt0', 'dz_window_mm', 'diff_z_mean', 'diff_norm_mean', 'bc_sat_mean', 'ppo_sat_mean')}}}
# learnability: can the correction be predicted from the state at L1? episode-level leave-one-out linear fit
X, Y = [], []
for e in eps:
    K = e['l1']
    if e['arm'] != 'treatment' or K < 0:
        continue
    feat = np.concatenate([e['rel'][K], e['lin'][K], e['ang'][K], e['bc_exec'][K]])
    X.append(feat); Y.append(np.mean(e['ppo_raw'][K:K + 15] - e['bc_exec'][K:K + 15], axis=0))
X, Y = np.array(X), np.array(Y)
if len(X) >= 4:
    loo = []
    for i in range(len(X)):
        m = np.ones(len(X), bool); m[i] = False
        A = np.c_[X[m], np.ones(m.sum())]
        coef, *_ = np.linalg.lstsq(A, Y[m], rcond=None)
        pred = np.r_[X[i], 1.0] @ coef
        loo.append(float(np.mean((pred - Y[i]) ** 2)))
    var = float(np.mean(np.var(Y, axis=0)))
    summary['learnability'] = {'n_windows': int(len(X)), 'target_dim': 6,
                               'leave_one_out_mse': round(float(np.mean(loo)), 4),
                               'target_variance': round(var, 4),
                               'r2_loo': round(1 - float(np.mean(loo)) / max(var, 1e-9), 3),
                               'note': 'episode-level LOO; one window per episode, no frame leakage'}
# lead indicator: is the state 5 steps before L1 already different from a matched non-L1 state?
lead = []
for e in eps:
    K = e['l1']
    if K < 20: continue
    lead.append({'arm': e['arm'], 'group': e['group'], 'seed': e['seed'], 'success': e['success'],
                 'z_drop_prev15_mm': float(e['z'][K - 15] - e['z'][K]),
                 'xy_prev15_change': float(abs(e['xy'][K - 15] - e['xy'][K])),
                 'lin_speed_prev15': float(np.mean([np.linalg.norm(e['lin'][K - 15:K])]))})
if lead:
    summary['pre_l1_signals'] = {'n': len(lead),
        'z_drop_prev15_mean_mm': round(float(np.mean([l['z_drop_prev15_mm'] for l in lead])), 3),
        'z_drop_prev15_sd_mm': round(float(np.std([l['z_drop_prev15_mm'] for l in lead], ddof=1)), 3),
        'lin_speed_mean': round(float(np.mean([l['lin_speed_prev15'] for l in lead])), 4)}
(OUT / 'learnability_summary.json').write_text(json.dumps(summary, indent=1, default=str))
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for arm, col in (('control', '#4C78A8'), ('treatment', '#F58518')):
        sub = [r for r in traj_rows if r['arm'] == arm]
        for k in T:
            v = [r['z_mm'] for r in sub if r['k'] == k]
            if v: ax.plot(k, np.median(v), 'o', color=col, ms=4)
    ax.set_xlabel('steps relative to L1'); ax.set_ylabel('Z (mm, median)'); ax.set_title('M3.7.0: descent resumes only under PPO intervention'); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / 'plots' / 'z_vs_l1.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    d = [r for r in act_rows if r['arm'] == 'treatment']
    for k in T:
        v = [r['diff_norm'] for r in d if r['k'] == k]
        if v: ax.plot(k, np.median(v), 'o-', color='#B279A2', ms=3)
    ax.set_xlabel('steps relative to L1'); ax.set_ylabel('|a_PPO - a_BC| (exec space)'); ax.set_title('action gap during the intervention window'); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / 'plots' / 'action_gap.png', dpi=150); plt.close(fig)
except Exception as exc:
    print('plot skipped', exc)
print(json.dumps(summary, indent=1, default=str))
print('WROTE', OUT)
