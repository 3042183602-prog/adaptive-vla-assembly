#!/usr/bin/env python3
"""M3.5 Task 2 analysis: teacher (PPO) recovery statistics from probe vs takeover runs."""
import glob, json, os, sys
import numpy as np

ROOT = '/home/student4/adaptive_vla_assembly/data/m3_5/raw'
OUTD = '/home/student4/adaptive_vla_assembly/data/m3_5/results'
os.makedirs(OUTD, exist_ok=True)


def load(tag):
    out = {}
    for d in sorted(glob.glob('%s/%s/bc/*/seed_*' % (ROOT, tag))):
        m = json.load(open(os.path.join(d, 'meta.json')))
        z = np.load(os.path.join(d, 'arrays.npz'))
        key = (int(m['xy_mm']), int(m['tilt_deg']), int(m['seed']))
        rel = z['privileged'][:, 21:24]
        out[key] = {
            'success': bool(m['success']), 'steps': m['steps'], 'reward': m['reward_sum'],
            'hole': m['perturbation']['hole_pos_after'],
            'xy': np.linalg.norm(rel[:, 0:2], axis=1), 'z': rel[:, 2],
            'takeover_step': int(m.get('takeover_step', -1)),
            'action': z['action'], 'expert': z['expert_action'],
            'is_takeover': z['is_takeover'] if 'is_takeover' in z else None,
        }
    return out

probe, take = load('m35_probe'), load('m35_takeover')
print('probe episodes=%d takeover episodes=%d' % (len(probe), len(take)))
rows = []
for key in sorted(set(probe) & set(take)):
    p, t = probe[key], take[key]
    dmatch = float(np.abs(np.array(p['hole']) - np.array(t['hole'])).max())
    trig = t['takeover_step']
    row = {'group': 'xy%02dmm_tilt%02ddeg' % (key[0], key[1]), 'seed': key[2],
           'hole_match_max_diff_m': dmatch,
           'probe_success': p['success'], 'takeover_success': t['success'],
           'takeover_step': trig, 'triggered': trig >= 0,
           'probe_min_xy_mm': float(p['xy'].min() * 1000), 'probe_final_z_mm': float(p['z'][-1] * 1000),
           'probe_reward': p['reward'], 'takeover_reward': t['reward']}
    if trig >= 0:
        row['xy_at_trigger_mm'] = float(t['xy'][trig] * 1000)
        row['z_at_trigger_mm'] = float(t['z'][trig] * 1000)
        post = t['xy'][trig:]
        row['xy_median_post_mm'] = float(np.median(post) * 1000)
        row['xy_min_post_mm'] = float(post.min() * 1000)
        row['z_min_post_mm'] = float(t['z'][trig:].min() * 1000)
        row['z_final_mm'] = float(t['z'][-1] * 1000)
        row['xy_median_pre_mm'] = float(np.median(t['xy'][:trig]) * 1000) if trig > 0 else float('nan')
        row['z_progress_mm'] = float((t['z'][trig] - t['z'][-1]) * 1000)
    rows.append(row)

valid = [r for r in rows if r['hole_match_max_diff_m'] < 1e-6]
trig = [r for r in valid if r['triggered']]
print('matched pairs=%d  stale/stagnant states=%d' % (len(valid), len(trig)))
print()
print('%-20s %4s %5s %6s %9s %9s %9s %9s %9s' % ('group', 'seed', 'match', 'trig', 'xy@trig', 'xyMedPost', 'z@trig', 'zProg', 'success'))
for r in valid:
    print('%-20s %4d %5.0e %6s %9s %9s %9s %9s %9s' % (
        r['group'], r['seed'], r['hole_match_max_diff_m'],
        r['takeover_step'] if r['triggered'] else '-',
        '%.2f' % r['xy_at_trigger_mm'] if r['triggered'] else '-',
        '%.2f' % r['xy_median_post_mm'] if r['triggered'] else '-',
        '%.2f' % r['z_at_trigger_mm'] if r['triggered'] else '-',
        '%.2f' % r['z_progress_mm'] if r['triggered'] else '-',
        r['takeover_success']))

summary = {'probe_episodes': len(probe), 'takeover_episodes': len(take),
           'matched_pairs': len(valid), 'stagnant_states': len(trig),
           'takeover_success': int(sum(r['takeover_success'] for r in trig)),
           'takeover_success_rate': (sum(r['takeover_success'] for r in trig) / len(trig)) if trig else None,
           'probe_success_on_triggered': int(sum(r['probe_success'] for r in trig)),
           'xy_median_at_trigger_mm': float(np.median([r['xy_at_trigger_mm'] for r in trig])) if trig else None,
           'xy_median_post_mm': float(np.median([r['xy_median_post_mm'] for r in trig])) if trig else None,
           'z_progress_median_mm': float(np.median([r['z_progress_mm'] for r in trig])) if trig else None,
           'per_group': {}}
for g in sorted({r['group'] for r in valid}):
    sub = [r for r in valid if r['group'] == g]
    tg = [r for r in sub if r['triggered']]
    summary['per_group'][g] = {
        'episodes': len(sub),
        'probe_success': int(sum(r['probe_success'] for r in sub)),
        'takeover_success': int(sum(r['takeover_success'] for r in sub)),
        'stagnant_states': len(tg),
        'teacher_recovered': int(sum(r['takeover_success'] for r in tg)),
        'teacher_success_rate': (sum(r['takeover_success'] for r in tg) / len(tg)) if tg else None,
        'xy_median_at_trigger_mm': float(np.median([r['xy_at_trigger_mm'] for r in tg])) if tg else None,
        'xy_median_post_mm': float(np.median([r['xy_median_post_mm'] for r in tg])) if tg else None,
        'z_progress_median_mm': float(np.median([r['z_progress_mm'] for r in tg])) if tg else None}
gate = {'stagnant_ge_10': len(trig) >= 10,
        'takeover_rate_ge_50pct': (summary['takeover_success_rate'] or 0) >= 0.5,
        'xy_median_decreased': (summary['xy_median_post_mm'] is not None and
                                summary['xy_median_at_trigger_mm'] is not None and
                                summary['xy_median_post_mm'] < summary['xy_median_at_trigger_mm'])}
gate['passed'] = all(gate.values())
summary['gate'] = gate
print()
print('GATE', json.dumps(gate))
print('stagnant=%d rate=%s xy_med %.2f -> %.2f mm, z_progress_med=%.2f mm' % (
    len(trig), summary['takeover_success_rate'], summary['xy_median_at_trigger_mm'] or -1,
    summary['xy_median_post_mm'] or -1, summary['z_progress_median_mm'] or -1))
for g, v in summary['per_group'].items():
    print('  %-20s episodes=%d stagnant=%d teacher_success=%s xy %.2f->%.2f zprog=%.2f' % (
        g, v['episodes'], v['stagnant_states'], v['teacher_success_rate'],
        v['xy_median_at_trigger_mm'] or -1, v['xy_median_post_mm'] or -1, v['z_progress_median_mm'] or -1))
json.dump({'rows': rows, 'summary': summary}, open(os.path.join(OUTD, 'teacher_verification.json'), 'w'), indent=1)
print('WROTE', os.path.join(OUTD, 'teacher_verification.json'))
