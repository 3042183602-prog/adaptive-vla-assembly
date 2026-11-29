#!/usr/bin/env python3
"""M3.6.1 evidence audit + statistics over the 40 formal episodes (runs on the lab server)."""
import glob, hashlib, json, math, os
from pathlib import Path
import numpy as np

ROOT = Path('/home/student4/adaptive_vla_assembly')
DATA = ROOT / 'data' / 'm3_6_1'
OUT = ROOT / 'data' / 'm3_6_1' / 'audit'
OUT.mkdir(parents=True, exist_ok=True)


def sha16(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


assign = json.loads((DATA / 'assignment.json').read_text())
print('ASSIGNMENT keys:', list(assign)[:6])

eps = []
for d in sorted(glob.glob(str(DATA / 'raw' / '*' / '*' / '*' / 'seed_*'))):
    d = Path(d)
    if not (d / 'meta.json').is_file():
        continue
    m = json.loads((d / 'meta.json').read_text())
    z = np.load(d / 'arrays.npz')
    keys = list(z.keys())
    priv = z['privileged'].astype(np.float64)
    rel = priv[:, 21:24]
    xy = np.linalg.norm(rel[:, 0:2], axis=1)
    zz = rel[:, 2]
    act = z['action'].astype(np.float64)
    raw = z['action_raw'].astype(np.float64) if 'action_raw' in z else None
    exp = z['expert_action'].astype(np.float64) if 'expert_action' in z else None
    hidden = z['hidden'] if 'hidden' in z else None
    ts = z['wall_ts'] if 'wall_ts' in z else None
    flags = z['is_takeover'] if 'is_takeover' in z else None
    K = int(m.get('l1_step', m.get('l1_ref_step', -1)))
    e = {
        'tag': d.parents[2].name, 'arm': m.get('arm', d.parents[1].name),
        'group': d.parents[0].name, 'seed': int(m.get('seed')), 'steps': int(m['steps']),
        'l1_step': K, 'success': bool(m['success']), 'reward': float(m['reward_sum']),
        'nan_action': bool(np.isnan(act).any() or np.isinf(act).any()),
        'nan_prop': bool(np.isnan(priv).any()),
        'keys': ','.join(sorted(keys)),
        'has_raw': raw is not None, 'has_exp': exp is not None,
        'has_hidden': hidden is not None, 'has_ts': ts is not None,
        'window_steps': int(np.nansum(flags)) if flags is not None else -1,
        'pts_sha': sha16(d / 'arrays.npz'), 'meta_sha': sha16(d / 'meta.json'),
        'vis_sha': sha16(d / 'visual.npz') if (d / 'visual.npz').is_file() else None,
        'npz_bytes': (d / 'arrays.npz').stat().st_size,
    }
    e['xy_at_l1'] = float(xy[K] * 1000) if 0 <= K < len(xy) else None
    k15 = min(K + 15, len(xy) - 1) if K >= 0 else None
    e['xy_plus15'] = float(xy[k15] * 1000) if k15 is not None else None
    e['xy_end'] = float(xy[-1] * 1000)
    e['z_at_l1'] = float(zz[K] * 1000) if 0 <= K < len(zz) else None
    e['z_end'] = float(zz[-1] * 1000)
    e['z_prog'] = (e['z_at_l1'] - e['z_end']) if e['z_at_l1'] is not None else None
    if raw is not None and K >= 0:
        e['bc_raw_vs_ppo_maxdiff_at_l1'] = float(np.abs(raw[K] - exp[K]).max())
        e['bc_final_vs_ppo_maxdiff_at_l1'] = float(np.abs(act[K] - exp[K]).max())
        e['sat_frac'] = float(np.mean(np.abs(act[K]) > 0.999))
    if hidden is not None:
        e['hidden_changed_in_window'] = bool(np.abs(np.diff(hidden[:K + 16], axis=0)).max() > 1e-9) if K >= 0 else None
    if ts is not None:
        e['ts_monotonic'] = bool(np.all(np.diff(ts) > 0))
    e['bc_resumed_after_window'] = bool(e['window_steps'] >= 0 and e['window_steps'] == 15) if e['arm'] == 'treatment' else None
    eps.append(e)

print('EPISODES', len(eps))
dups = {}
for e in eps:
    dups.setdefault(e['pts_sha'], []).append(e['seed'])
print('duplicate arrays sha:', {k: v for k, v in dups.items() if len(v) > 1})

def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))

def fisher(a, b, c, d):
    from math import comb
    n = a + b + c + d
    def p(x):
        return comb(a + b, x) * comb(c + d, a + c - x) / comb(n, a + c) if 0 <= a + c - x <= c + d and 0 <= x <= a + b else 0.0
    p0 = p(a)
    return sum(p(x) for x in range(0, min(a + b, a + c) + 1) if p(x) <= p0 + 1e-12)

stats = {}
for g in sorted({e['group'] for e in eps}):
    for arm in sorted({e['arm'] for e in eps}):
        sub = [e for e in eps if e['group'] == g and e['arm'] == arm]
        if not sub:
            continue
        k = sum(e['success'] for e in sub)
        p, lo, hi = wilson(k, len(sub))
        stats['%s/%s' % (g, arm)] = {'n': len(sub), 'success': k, 'rate': p, 'ci95': [lo, hi],
                                     'mean_reward': float(np.mean([e['reward'] for e in sub])),
                                     'l1_triggered': sum(1 for e in sub if e['l1_step'] >= 0)}
tests = {}
for g in sorted({e['group'] for e in eps}):
    c = [e for e in eps if e['group'] == g and e['arm'] == 'control']
    t = [e for e in eps if e['group'] == g and e['arm'] == 'treatment']
    if c and t:
        a, b = sum(e['success'] for e in t), len(t) - sum(e['success'] for e in t)
        cc, dd = sum(e['success'] for e in c), len(c) - sum(e['success'] for e in c)
        tests[g] = {'treatment': [a, b], 'control': [cc, dd], 'diff': (a / len(t)) - (cc / len(c)),
                    'fisher_p': fisher(a, b, cc, dd)}
seeds = {}
for g in sorted({e['group'] for e in eps}):
    s_c = {e['seed'] for e in eps if e['group'] == g and e['arm'] == 'control'}
    s_t = {e['seed'] for e in eps if e['group'] == g and e['arm'] == 'treatment'}
    seeds[g] = {'n_control': len(s_c), 'n_treatment': len(s_t), 'same_seeds': s_c == s_t,
                'intersection': len(s_c & s_t)}
res = {'episodes': len(eps), 'field_audit': {
    'all_have_raw': all(e['has_raw'] for e in eps), 'all_have_exp': all(e['has_exp'] for e in eps),
    'all_have_hidden': all(e['has_hidden'] for e in eps), 'all_have_ts': all(e['has_ts'] for e in eps),
    'any_nan': any(e['nan_action'] or e['nan_prop'] for e in eps),
    'all_ts_monotonic': all(e.get('ts_monotonic', False) for e in eps),
    'treatment_window_exactly_15': all(e['window_steps'] == 15 for e in eps if e['arm'] == 'treatment'),
    'control_window_zero': all(e['window_steps'] == 0 for e in eps if e['arm'] == 'control'),
    'duplicates': {k: v for k, v in dups.items() if len(v) > 1}},
  'seeds': seeds, 'stats': stats, 'tests': tests, 'episodes_detail': eps}
(OUT / 'audit.json').write_text(json.dumps(res, indent=1, default=str))
import csv
with open(OUT / 'episodes_audit.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(eps[0].keys()))
    w.writeheader()
    [w.writerow(e) for e in eps]
with open(OUT / 'sha256_manifest.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['tag', 'arm', 'group', 'seed', 'arrays_sha16', 'meta_sha16', 'visual_sha16', 'bytes'])
    for e in eps:
        w.writerow([e['tag'], e['arm'], e['group'], e['seed'], e['pts_sha'], e['meta_sha'], e['vis_sha'], e['npz_bytes']])
print('AUDIT', json.dumps(res['field_audit'], default=str))
print('SEEDS', json.dumps(seeds))
for k, v in stats.items():
    print('%-34s n=%2d succ=%2d rate=%.3f ci=[%.3f,%.3f] rew=%.1f l1=%d' % (
        k, v['n'], v['success'], v['rate'], v['ci95'][0], v['ci95'][1], v['mean_reward'], v['l1_triggered']))
for g, v in tests.items():
    print('TEST %-20s diff=%+.3f fisher_p=%.4f t=%s c=%s' % (g, v['diff'], v['fisher_p'], v['treatment'], v['control']))
print('WROTE', OUT)
