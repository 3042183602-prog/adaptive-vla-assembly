#!/usr/bin/env python3
"""M3.6.1 formal-only statistics (40 episodes) + process + failure analysis. Offline only."""
import csv, glob, hashlib, json, math, os
from pathlib import Path
import numpy as np

ROOT = Path('/home/student4/adaptive_vla_assembly')
DATA = ROOT / 'data' / 'm3_6_1'
RES = DATA / 'results'; RES.mkdir(parents=True, exist_ok=True)
PLOTS = DATA / 'plots'; PLOTS.mkdir(parents=True, exist_ok=True)
REL = [0, 5, 10, 15]

assign = json.loads((DATA / 'assignment.json').read_text())
eps = []
for d in sorted(glob.glob(str(DATA / 'raw' / 'm361_formal' / '*' / '*' / 'seed_*'))):
    d = Path(d)
    m = json.loads((d / 'meta.json').read_text()); z = np.load(d / 'arrays.npz')
    priv = z['privileged'].astype(np.float64); rel = priv[:, 21:24]
    xy = np.linalg.norm(rel[:, 0:2], axis=1) * 1000; zz = rel[:, 2] * 1000
    act = z['action'].astype(np.float64); raw = z['action_raw'].astype(np.float64)
    exp = z['expert_action'].astype(np.float64); hid = z['hidden']
    flags = z['is_takeover'].astype(np.float64) if 'is_takeover' in z else None
    K = int(m.get('l1_step', -1))
    arm = m.get('arm', d.parents[1].name); group = d.parents[0].name
    e = {'arm': arm, 'group': group, 'seed': int(m['seed']), 'steps': int(m['steps']),
         'l1_step': K, 'success': bool(m['success']), 'reward': float(m['reward_sum']),
         'ppo_steps_executed': int(np.nansum(flags)) if flags is not None else 0,
         'triggered': K >= 0,
         'sat_at_l1': float(np.mean(np.abs(act[K]) > 0.999)) if K >= 0 else None,
         'act_mag_at_l1': float(np.linalg.norm(act[K])) if K >= 0 else None,
         'bc_ppo_diff_raw': float(np.abs(raw[K] - exp[K]).max()) if K >= 0 else None,
         'xy_trig': float(xy[K]) if K >= 0 else None, 'z_trig': float(zz[K]) if K >= 0 else None,
         'xy_end': float(xy[-1]), 'z_end': float(zz[-1]),
         'hidden_updated': bool(np.abs(np.diff(hid[:K + 16], axis=0)).max() > 1e-9) if K >= 0 else None}
    for h in REL:
        idx = min(K + h, len(xy) - 1) if K >= 0 else None
        e['xy_+%d' % h] = float(xy[idx]) if idx is not None else None
        e['z_+%d' % h] = float(zz[idx]) if idx is not None else None
        e['valid_+%d' % h] = bool(idx is not None and idx == K + h)
    eps.append(e)
print('FORMAL EPISODES', len(eps))
arm_seeds = {}
for arm in ('control', 'treatment'):
    arm_seeds[arm] = {int(s) for s in assign.get('scenes', {}).get('xy00mm_tilt00deg', {}).get(arm, [])} if False else set()
for e in eps:
    arm_seeds.setdefault(e['arm'], set())
found = {a: sorted({e['seed'] for e in eps if e['arm'] == a}) for a in {e['arm'] for e in eps}}
print('SEEDS BY ARM', json.dumps(found))
overlap = set(found.get('control', [])) & set(found.get('treatment', []))
print('CONTROL/TREATMENT SEED OVERLAP', len(overlap))

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)

def fisher(a, b, c, d, two_sided=True):
    from math import comb
    n = a + b + c + d; r1 = a + b; c1 = a + c
    def pr(x):
        if x > r1 or (c1 - x) > (c + d) or x < 0:
            return 0.0
        return comb(r1, x) * comb(n - r1, c1 - x) / comb(n, c1)
    p0 = pr(a)
    if two_sided:
        return sum(pr(x) for x in range(0, min(r1, c1) + 1) if pr(x) <= p0 + 1e-12)
    return sum(pr(x) for x in range(a, min(r1, c1) + 1))

def newcombe(k1, n1, k2, n2):
    p1, l1, u1 = wilson(k1, n1); p2, l2, u2 = wilson(k2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return d, lo, hi

stats, tests = {}, {}
for g in sorted({e['group'] for e in eps}):
    for arm in ('control', 'treatment'):
        sub = [e for e in eps if e['group'] == g and e['arm'] == arm]
        k = sum(e['success'] for e in sub); p, lo, hi = wilson(k, len(sub))
        trig = [e for e in sub if e['triggered']]
        stats['%s/%s' % (g, arm)] = {
            'n': len(sub), 'success': k, 'rate': round(p, 4), 'ci95': [round(lo, 4), round(hi, 4)],
            'mean_reward': round(float(np.mean([e['reward'] for e in sub])), 1),
            'l1_triggered': len(trig),
            'ppo_steps_full15': sum(1 for e in trig if e['ppo_steps_executed'] == 15),
            'ppo_steps_lt15': sum(1 for e in trig if e['ppo_steps_executed'] < 15)}
    c = [e for e in eps if e['group'] == g and e['arm'] == 'control']
    t = [e for e in eps if e['group'] == g and e['arm'] == 'treatment']
    kc, kt = sum(e['success'] for e in c), sum(e['success'] for e in t)
    d, lo, hi = newcombe(kt, len(t), kc, len(c))
    tests[g] = {'treatment': '%d/%d' % (kt, len(t)), 'control': '%d/%d' % (kc, len(c)),
                'diff_pp': round(d * 100, 1), 'diff_ci95_pp': [round(lo * 100, 1), round(hi * 100, 1)],
                'fisher_two_sided_p': round(fisher(kt, len(t) - kt, kc, len(c) - kc, True), 4),
                'fisher_one_sided_p': round(fisher(kt, len(t) - kt, kc, len(c) - kc, False), 4),
                'test_used_in_report': 'two-sided Fisher (no pre-registered one-sided hypothesis)',
                'design': 'independent samples, disjoint seeds, no pairing'}
proc = {}
for g in sorted({e['group'] for e in eps}):
    for arm in ('control', 'treatment'):
        sub = [e for e in eps if e['group'] == g and e['arm'] == arm and e['triggered']]
        if not sub:
            continue
        b = {}
        for h in REL:
            vals = [e['xy_+%d' % h] for e in sub if e['valid_+%d' % h]]
            zs = [e['z_+%d' % h] for e in sub if e['valid_+%d' % h]]
            b['xy_median_+%d' % h] = round(float(np.median(vals)), 2) if vals else None
            b['z_median_+%d' % h] = round(float(np.median(zs)), 2) if zs else None
            b['n_valid_+%d' % h] = len(vals)
        b['sat_at_l1_median'] = round(float(np.median([e['sat_at_l1'] for e in sub])), 3)
        b['act_mag_at_l1_median'] = round(float(np.median([e['act_mag_at_l1'] for e in sub])), 3)
        b['bc_ppo_raw_diff_median'] = round(float(np.median([e['bc_ppo_diff_raw'] for e in sub])), 3)
        b['hidden_updated_all'] = all(e['hidden_updated'] for e in sub)
        proc['%s/%s' % (g, arm)] = b
fail = {}
for e in eps:
    if e['success']:
        continue
    reason = ('z_advance_insufficient' if e['xy_end'] <= 3.0 and (e['z_trig'] - e['z_end']) < 5 else
              'alignment_failed' if e['xy_end'] > 3.0 and (e['z_trig'] - e['z_end']) < 5 else
              'overshoot_or_pushthrough' if e['z_end'] < -5 else 'other')
    fail.setdefault('%s/%s' % (e['group'], e['arm']), []).append(reason)
summary = {'episodes': len(eps), 'formal_only': True, 'pilot_excluded': True,
           'stats': stats, 'tests': tests, 'process': proc,
           'failure_modes_exploratory': {k: {r: v.count(r) for r in set(v)} for k, v in fail.items()},
           'seed_overlap_control_treatment': len(overlap),
           'statistics_note': ('controls and treatments use disjoint seed sets, so all tests are '
                               'independent-sample; no paired test is legitimate. Fisher p-values '
                               'are two-sided because no directional hypothesis was pre-registered.')}
(RES / 'formal_only_summary.json').write_text(json.dumps(summary, indent=1))
(RES / 'statistical_tests.json').write_text(json.dumps({'tests': tests, 'stats': stats}, indent=1))
with open(RES / 'formal_only_episodes.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(eps[0].keys())); w.writeheader(); [w.writerow(e) for e in eps]
with open(RES / 'sha256_manifest.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['arm', 'group', 'seed', 'arrays_sha16', 'meta_sha16', 'visual_sha16'])
    for d in sorted(glob.glob(str(DATA / 'raw' / 'm361_formal' / '*' / '*' / 'seed_*'))):
        d = Path(d)
        h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16] if Path(p).is_file() else ''
        m = json.loads((d / 'meta.json').read_text())
        w.writerow([m.get('arm', d.parents[1].name), d.parents[0].name, m['seed'],
                    h(d / 'arrays.npz'), h(d / 'meta.json'), h(d / 'visual.npz')])
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, g in zip(axes, sorted({e['group'] for e in eps})):
        for arm, col in (('control', '#4C78A8'), ('treatment', '#F58518')):
            sub = [e for e in eps if e['group'] == g and e['arm'] == arm and e['triggered']]
            ys = [np.median([e['xy_+%d' % h] for e in sub if e['valid_+%d' % h]]) for h in REL]
            ax.plot(REL, ys, marker='o', color=col, label=arm)
        ax.set_title('%s: median XY error vs L1+steps' % g); ax.set_xlabel('steps after L1'); ax.set_ylabel('XY (mm)'); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(PLOTS / 'xy_vs_l1_offset.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    labels, vals, errs = [], [], []
    for g in sorted({e['group'] for e in eps}):
        for arm in ('control', 'treatment'):
            s = stats['%s/%s' % (g, arm)]; labels.append('%s\n%s' % (g, arm))
            vals.append(s['rate'] * 100); errs.append([(s['rate'] - s['ci95'][0]) * 100, (s['ci95'][1] - s['rate']) * 100])
    ax.bar(range(len(vals)), vals, yerr=np.array(errs).T, capsize=4, color='#4C78A8')
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7); ax.set_ylabel('success %')
    ax.set_title('M3.6.1 formal 40 episodes (Wilson 95% CI)'); ax.grid(axis='y', alpha=.3)
    fig.tight_layout(); fig.savefig(PLOTS / 'success_rates.png', dpi=150); plt.close(fig)
except Exception as exc:
    print('plot skipped', exc)
print(json.dumps({'stats': stats}, indent=1))
print(json.dumps({'tests': tests}, indent=1))
print(json.dumps({'process': proc}, indent=1))
print(json.dumps({'failures': summary['failure_modes_exploratory']}, indent=1))
print('WROTE', RES)
