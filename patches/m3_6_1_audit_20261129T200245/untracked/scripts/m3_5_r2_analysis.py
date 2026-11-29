import glob, json, os, numpy as np
from pathlib import Path
ROOT = Path('/home/student4/adaptive_vla_assembly')
rows = []
for tag in sorted(glob.glob(str(ROOT / 'data/m3_5/raw/m35r2_*'))):
    for d in sorted(glob.glob(tag + '/bc/*/seed_*')):
        d = Path(d); m = json.loads((d / 'meta.json').read_text()); z = np.load(d / 'arrays.npz')
        K = int(m.get('takeover_step', -1)); L1 = int(m.get('l1_step', -1))
        priv = z['privileged'].astype(np.float64); rel = priv[:, 21:24]
        xy = np.linalg.norm(rel[:, 0:2], axis=1); zz = rel[:, 2]
        act = z['action']; raw = z['action_raw'] if 'action_raw' in z else None
        exp = z['expert_action'] if 'expert_action' in z else None
        r = {'tag': Path(tag).name, 'group': 'xy%02d_tilt%02d' % (int(m['xy_mm']), int(m['tilt_deg'])),
             'seed': int(m['seed']), 'l1_step': L1, 'l2_step': K, 'steps': int(m['steps']),
             'success': bool(m['success']), 'reward': round(float(m['reward_sum']), 2)}
        for name, k in (('l1', L1), ('l2', K)):
            if k >= 0:
                k15 = min(k + 15, len(xy) - 1)
                r[name + '_xy_trig_mm'] = float(xy[k] * 1000)
                r[name + '_xy15_mm'] = float(xy[k15] * 1000)
                r[name + '_xy_end_mm'] = float(xy[-1] * 1000)
                r[name + '_z_prog_mm'] = float((zz[k] - zz[-1]) * 1000)
                if exp is not None:
                    bc_a = act[k].copy(); pp_a = exp[k].copy()
                    sat = float(np.mean(np.abs(bc_a) > 0.999))
                    r[name + '_bc_ppo_act_maxdiff'] = float(np.abs(bc_a - pp_a).max())
                    r[name + '_bc_saturated_frac'] = sat
                    if raw is not None:
                        r[name + '_bc_raw_ppo_maxdiff'] = float(np.abs(raw[k] - pp_a).max())
                        r[name + '_class'] = ('raw_diff_clip_same' if (r[name + '_bc_raw_ppo_maxdiff'] > 1e-3 and
                                                                     r[name + '_bc_ppo_act_maxdiff'] < 1e-3)
                                              else 'raw_identical' if r[name + '_bc_raw_ppo_maxdiff'] < 1e-3
                                              else 'diff_and_not_saturated')
        rows.append(r)
l1 = [r for r in rows if r['l1_step'] >= 0]
l2 = [r for r in rows if r['l2_step'] >= 0]
def blk(sub, key):
    if not sub: return {'n': 0}
    return {'n': len(sub), 'success': int(sum(r['success'] for r in sub)),
            'xy_trig_median': float(np.median([r[key + '_xy_trig_mm'] for r in sub])),
            'xy15_median': float(np.median([r[key + '_xy15_mm'] for r in sub])),
            'xy_end_median': float(np.median([r[key + '_xy_end_mm'] for r in sub])),
            'z_prog_median': float(np.median([r[key + '_z_prog_mm'] for r in sub])),
            'bc_sat_median': float(np.median([r.get(key + '_bc_saturated_frac', np.nan) for r in sub])),
            'bc_ppo_act_maxdiff_median': float(np.median([r.get(key + '_bc_ppo_act_maxdiff', np.nan) for r in sub])),
            'classes': {c: sum(1 for r in sub if r.get(key + '_class') == c)
                        for c in ('raw_diff_clip_same', 'raw_identical', 'diff_and_not_saturated')}}
out = {'episodes': len(rows), 'l1': blk(l1, 'l1'), 'l2': blk(l2, 'l2'),
       'l1_trigger_rate': len(l1) / len(rows) if rows else None,
       'per_group': {g: {'episodes': sum(1 for r in rows if r['group'] == g),
                         'l1': sum(1 for r in l1 if r['group'] == g),
                         'l2': sum(1 for r in l2 if r['group'] == g),
                         'l1_success': sum(1 for r in l1 if r['group'] == g and r['success']),
                         'l2_success': sum(1 for r in l2 if r['group'] == g and r['success'])}
                     for g in sorted({r['group'] for r in rows})},
       'rows': rows}
o = ROOT / 'data/m3_5_single_pass'; o.mkdir(parents=True, exist_ok=True)
(o / 'l1_l2_analysis.json').write_text(json.dumps(out, indent=1, default=str))
print(json.dumps({k: out[k] for k in ('episodes', 'l1_trigger_rate')}, default=str))
print('L1', json.dumps(out['l1'], default=str))
print('L2', json.dumps(out['l2'], default=str))
for g, v in out['per_group'].items(): print(g, json.dumps(v, default=str))
for r in rows: print(json.dumps(r, default=str))
print('WROTE', o / 'l1_l2_analysis.json')
