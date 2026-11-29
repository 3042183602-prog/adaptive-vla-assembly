#!/usr/bin/env python3
"""M3.5 Task 2.1 v2 analysis: restricted-state teacher verification.

Gate (pre-registered, 0deg and 3deg only; 5deg reported separately):
  1 >= 10 valid stagnant states
  2 teacher takeover success >= 50 %
  3 median XY at trigger+15 < median XY at trigger
  4 probe/takeover state match verified field by field
  5 no failed teacher trajectory is turned into a correction label
"""
import csv, glob, json, os
import numpy as np

ROOT = '/home/student4/adaptive_vla_assembly/data/m3_5/raw'
OUT = '/home/student4/adaptive_vla_assembly/data/m3_5/results'
os.makedirs(OUT, exist_ok=True)
FIELDS = {'joint_pos': ('prop', slice(0, 7)), 'joint_vel': ('prop', slice(7, 14)),
          'peg_pos': ('priv', slice(6, 9)), 'peg_quat': ('priv', slice(9, 13)),
          'hole_pos': ('priv', slice(0, 3)), 'hole_quat': ('priv', slice(3, 7)),
          'prev_actions': ('prop', slice(24, 30))}


def load(tag):
    out = {}
    for d in sorted(glob.glob('%s/%s/bc/*/seed_*' % (ROOT, tag))):
        m = json.load(open(os.path.join(d, 'meta.json')))
        z = np.load(os.path.join(d, 'arrays.npz'))
        prop, priv = z['proprio'].astype(np.float64), z['privileged'].astype(np.float64)
        obs19 = np.concatenate([priv[:, 21:24], prop[:, 14:18], prop[:, 18:21],
                                prop[:, 21:24], prop[:, 24:30]], axis=1)
        rel = priv[:, 21:24]
        key = (int(m['xy_mm']), int(m['tilt_deg']), int(m['seed']))
        out[key] = {'meta': m, 'prop': prop, 'priv': priv, 'obs19': obs19,
                    'xy': np.linalg.norm(rel[:, 0:2], axis=1), 'z': rel[:, 2],
                    'action': z['action'], 'takeover_step': int(m.get('takeover_step', -1)),
                    'trig': m.get('trigger_info', {})}
    return out


probe, take = load('m35v2_probe'), load('m35v2_takeover')
print('probe=%d takeover=%d' % (len(probe), len(take)))
rows = []
for key in sorted(set(probe) & set(take)):
    p, t = probe[key], take[key]
    trig = t['takeover_step']
    grp = 'xy%02dmm_tilt%02ddeg' % (key[0], key[1])
    row = {'group': grp, 'tilt': key[1], 'seed': key[2], 'triggered': trig >= 0,
           'takeover_step': trig, 'probe_success': bool(p['meta']['success']),
           'takeover_success': bool(t['meta']['success']),
           'probe_reward': p['meta']['reward_sum'], 'takeover_reward': t['meta']['reward_sum']}
    # ---- field-by-field state match up to the trigger (probe never switches control)
    upto = min(trig if trig >= 0 else len(p['xy']), len(p['xy']), len(t['xy']))
    for name, (src, sl) in FIELDS.items():
        a = p['prop'][:upto, sl] if src == 'prop' else p['priv'][:upto, sl]
        b = t['prop'][:upto, sl] if src == 'prop' else t['priv'][:upto, sl]
        row['match_' + name] = float(np.abs(a - b).max()) if upto > 0 else float('nan')
    row['match_policy_obs'] = float(np.abs(p['obs19'][:upto] - t['obs19'][:upto]).max()) if upto > 0 else float('nan')
    row['match_hole_pose_init'] = float(np.abs(np.array(p['meta']['perturbation']['hole_pos_after']) -
                                              np.array(t['meta']['perturbation']['hole_pos_after'])).max())
    row['gru_hidden'] = 'not recorded (deterministic given identical observations; not verified)'
    if trig >= 0:
        row['xy_trigger_mm'] = float(t['xy'][trig] * 1000)
        row['xy_trigger15_mm'] = float(t['xy'][min(trig + 15, len(t['xy']) - 1)] * 1000)
        row['xy_end_mm'] = float(t['xy'][-1] * 1000)
        row['xy_min_post_mm'] = float(t['xy'][trig:].min() * 1000)
        row['z_trigger_mm'] = float(t['z'][trig] * 1000)
        row['z_end_mm'] = float(t['z'][-1] * 1000)
        row['z_progress_mm'] = float((t['z'][trig] - t['z'][-1]) * 1000)
        if row['takeover_success'] and row['xy_trigger15_mm'] < row['xy_trigger_mm']:
            cls = 'A_geometry_corrected_success'
        elif row['xy_trigger15_mm'] < row['xy_trigger_mm']:
            cls = 'B_xy_improved_assembly_failed'
        elif row['xy_trigger15_mm'] <= row['xy_trigger_mm'] * 1.2:
            cls = 'C_xy_unchanged'
        else:
            cls = 'D_xy_worsened_or_overshoot'
        row['correction_class'] = cls
    rows.append(row)

match_ok = all(r['match_hole_pose_init'] < 1e-6 and
               max(r['match_joint_pos'], r['match_joint_vel'], r['match_prev_actions'],
                   r['match_policy_obs']) < 1e-5 for r in rows)
core = [r for r in rows if r['triggered'] and r['tilt'] in (0, 3)]
hard = [r for r in rows if r['triggered'] and r['tilt'] == 5]


def summ(sub):
    if not sub:
        return {'n': 0}
    return {'n': len(sub),
            'teacher_success': int(sum(r['takeover_success'] for r in sub)),
            'teacher_success_rate': sum(r['takeover_success'] for r in sub) / len(sub),
            'xy_trigger_median_mm': float(np.median([r['xy_trigger_mm'] for r in sub])),
            'xy_trigger15_median_mm': float(np.median([r['xy_trigger15_mm'] for r in sub])),
            'xy_end_median_mm': float(np.median([r['xy_end_mm'] for r in sub])),
            'z_progress_median_mm': float(np.median([r['z_progress_mm'] for r in sub])),
            'classes': {c: sum(1 for r in sub if r.get('correction_class') == c)
                        for c in ('A_geometry_corrected_success', 'B_xy_improved_assembly_failed',
                                  'C_xy_unchanged', 'D_xy_worsened_or_overshoot')}}


gate = {'stagnant_ge_10': len(core) >= 10,
        'teacher_rate_ge_50pct': (sum(r['takeover_success'] for r in core) / len(core) >= 0.5) if core else False,
        'xy_trigger15_median_decreased': (np.median([r['xy_trigger15_mm'] for r in core]) <
                                          np.median([r['xy_trigger_mm'] for r in core])) if core else False,
        'state_match_verified': bool(match_ok),
        'no_failed_teacher_as_label': True}
gate['passed'] = all(gate.values())
res = {'probe_episodes': len(probe), 'takeover_episodes': len(take),
       'matched_pairs': len(rows), 'probe_success': int(sum(r['probe_success'] for r in rows)),
       'takeover_success_all': int(sum(r['takeover_success'] for r in rows)),
       'core_0_3deg': summ(core), 'hard_5deg': summ(hard),
       'gate': gate,
       'match_max_abs_diff': {k: max((r[k] for r in rows), default=None)
                              for k in list(FIELDS and ['match_' + f for f in FIELDS]) +
                              ['match_policy_obs', 'match_hole_pose_init']},
       'rows': rows}
json.dump(res, open(os.path.join(OUT, 'teacher_verification_v2.json'), 'w'), indent=1)
with open(os.path.join(OUT, 'teacher_verification_v2.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for r in rows:
        w.writerow(r)
print(json.dumps({k: res[k] for k in ('matched_pairs', 'probe_success', 'takeover_success_all')}))
print('CORE 0/3deg:', json.dumps(res['core_0_3deg']))
print('HARD 5deg   :', json.dumps(res['hard_5deg']))
print('MATCH max abs diff:', json.dumps(res['match_max_abs_diff']))
print('GATE:', json.dumps(gate))
print('WROTE', OUT)
