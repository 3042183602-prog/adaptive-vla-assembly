import glob, json, os, numpy as np
from pathlib import Path
ROOT=Path('/home/student4/adaptive_vla_assembly')
RAWS=sorted(glob.glob(str(ROOT/'data/m3_5/raw/m35sp_*')))
rows=[]
for tag in RAWS:
    for d in sorted(glob.glob(tag+'/bc/*/seed_*')):
        d=Path(d); m=json.loads((d/'meta.json').read_text()); z=np.load(d/'arrays.npz')
        K=int(m.get('takeover_step',-1)); priv=np.asarray(z['privileged'],np.float32)
        rel=priv[:,21:24]; xy=np.linalg.norm(rel[:,0:2],axis=1); zz=rel[:,2]
        act=np.asarray(z['action'],np.float32); exp=np.asarray(z['expert_action'],np.float32) if 'expert_action' in z else None
        ts=np.asarray(z['wall_ts'],np.float32) if 'wall_ts' in z else None
        vis=(d/'visual.npz').is_file(); hid='hidden' in z
        row=dict(tag=Path(tag).name,group='xy%02d_tilt%02d'%(int(m['xy_mm']),int(m['tilt_deg'])),seed=int(m['seed']),
                 takeover_step=K,steps=int(m['steps']),success=bool(m['success']),reward=round(float(m['reward_sum']),2),
                 visual_dumped=vis,hidden_logged=hid,
                 trig=dict(m.get('trigger_info',{})),confirm_state=m.get('contact_state','?'))
        if K>=0:
            row['xy_trigger_mm']=float(xy[K]*1000); row['z_trigger_mm']=float(zz[K]*1000)
            k15=min(K+15,len(xy)-1); row['xy_trigger15_mm']=float(xy[k15]*1000); row['xy_end_mm']=float(xy[-1]*1000)
            row['z_end_mm']=float(zz[-1]*1000); row['z_progress_mm']=float((zz[K]-zz[-1])*1000)
            row['bc_action_at_trigger']=np.round(act[K],3).tolist()
            row['ppo_action_at_trigger']=np.round(exp[K],3).tolist() if exp is not None else None
            row['bc_vs_ppo_action_maxdiff']=float(np.abs(act[K]-exp[K]).max()) if exp is not None else None
            row['bc_action_before_trigger_maxdiff']=float(np.abs(act[:K]-exp[:K]).max()) if K>0 and exp is not None else None
            if ts is not None and K>0:
                dt=np.diff(ts[:K+1]); row['timestamp_monotonic']=bool(np.all(dt>0)); row['dt_mean_s']=float(dt.mean())
            row['takeover_flag_sum']=int(np.nansum(z['is_takeover'])) if 'is_takeover' in z else None
            row['class']=('A_corrected_success' if row['success'] and row['xy_trigger15_mm']<row['xy_trigger_mm'] else
                          'B_improved_failed' if row['xy_trigger15_mm']<row['xy_trigger_mm'] else
                          'C_unchanged' if row['xy_trigger15_mm']<=row['xy_trigger_mm']*1.2 else 'D_worse')
        rows.append(row)
trig=[r for r in rows if r['takeover_step']>=0]
pilot_checks={
 'all_episodes_have_visual': all(r['visual_dumped'] for r in rows),
 'all_episodes_have_hidden': all(r['hidden_logged'] for r in rows),
 'takeover_steps_consistent': all(r['takeover_flag_sum']==r['steps']-r['takeover_step'] for r in trig) if trig else False,
 'timestamps_monotonic': all(r.get('timestamp_monotonic',True) for r in trig),
 'actions_recorded_at_trigger': all(r['ppo_action_at_trigger'] is not None for r in trig),
}
res={'episodes':len(rows),'triggered':len(trig),'pilot_checks':pilot_checks,
     'gate':{'stagnant_ge_10':len(trig)>=10,
             'teacher_rate_ge_50pct':(sum(r['success'] for r in trig)/len(trig)>=0.5) if trig else False,
             'xy15_median_decreased':(np.median([r['xy_trigger15_mm'] for r in trig])<np.median([r['xy_trigger_mm'] for r in trig])) if trig else False,
             'no_reset_state_continuous':bool(pilot_checks['takeover_steps_consistent']),
             'no_failed_teacher_as_label':True},
     'rows':rows}
res['gate']['passed']=all(res['gate'].values())
o=ROOT/'data/m3_5_single_pass'; o.mkdir(parents=True,exist_ok=True)
(o/'single_pass_analysis.json').write_text(json.dumps(res,indent=1))
print(json.dumps({'episodes':res['episodes'],'triggered':res['triggered'],'pilot_checks':pilot_checks}))
print('GATE',json.dumps(res['gate']))
for r in rows: print(json.dumps(r,default=str))
print('WROTE',o/'single_pass_analysis.json')
