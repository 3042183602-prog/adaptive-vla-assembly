import glob, json, os, numpy as np, torch, sys
sys.path.insert(0,'/home/student4/adaptive_vla_assembly/models')
from m3_3_policy import PolicyConfig, build_policy
from pathlib import Path
ROOT=Path('/home/student4/adaptive_vla_assembly')
ck=torch.load(ROOT/'models/m3_3_2/final_policy/ckpt.pt',map_location='cpu',weights_only=False)
m=build_policy(PolicyConfig(**ck['config'])); m.load_state_dict(ck['state_dict']); m.eval().cuda()
ext=ck.get('proprio_ext','none'); TOL_H=1e-4; TOL_A=1e-4
def load(tag):
    out={}
    for d in sorted(glob.glob(str(ROOT)+'/data/m3_5/raw/'+tag+'/bc/*/seed_*')):
        d=Path(d); meta=json.loads((d/'meta.json').read_text()); z=np.load(d/'arrays.npz')
        prop=np.asarray(z['proprio'],np.float32); priv=np.asarray(z['privileged'],np.float32)
        vis=np.asarray(np.load(d/'visual.npz')['visual'],np.float16) if (d/'visual.npz').is_file() else None
        on=np.asarray(z['hidden'],np.float32) if 'hidden' in z else None
        act=np.asarray(z['action'],np.float32); exp=np.asarray(z['expert_action'],np.float32) if 'expert_action' in z else None
        p33=np.concatenate([prop,priv[:,21:24]],1).astype(np.float32) if ext=='rel_pos' else prop
        o19=np.concatenate([priv[:,21:24],prop[:,14:18],prop[:,18:21],prop[:,21:24],prop[:,24:30]],1)
        out[(int(meta['xy_mm']),int(meta['tilt_deg']),int(meta['seed']))]=dict(meta=meta,vis=vis,on=on,p33=p33,o19=o19,act=act,exp=exp,step=int(meta.get('takeover_step',-1)))
    return out
def hseq(ep):
    v=torch.tensor(np.asarray(ep['vis'][None],np.float32)).cuda(); p=torch.tensor(np.asarray(ep['p33'][None],np.float32)).cuda()
    h=torch.zeros(1,m.cfg.gru_hidden).cuda(); hs=[]
    with torch.no_grad():
        for t in range(p.shape[1]):
            h=m.gru(m.encode_step(v[:,t],p[:,t]),h); hs.append(h[0].clone())
    return torch.stack(hs)
P,T=load('m35d_probe'),load('m35d_takeover'); res=[]
for k in sorted(set(P)&set(T)):
    p,t=P[k],T[k]; row=dict(group='xy%02d_tilt%02d'%(k[0],k[1]),seed=k[2],takeover_step=t['step'])
    if p['vis'] is None or t['vis'] is None: row['status']='no visual dump'; res.append(row); continue
    if t['step'] < 0:
        row['status']='no_takeover'; row['note']='excluded from hidden/action comparison'; res.append(row); continue
    hp,ht=hseq(p),hseq(t); K=t['step']
    n=K  # common history strictly BEFORE the takeover step
    row['common_steps']=int(n)
    row['input_diff_visual_max']=float(np.abs(p['vis'][:n].astype(np.float32)-t['vis'][:n].astype(np.float32)).max())
    row['input_diff_proprio_max']=float(np.abs(p['p33'][:n]-t['p33'][:n]).max())
    row['input_diff_obs19_max']=float(np.abs(p['o19'][:n]-t['o19'][:n]).max())
    row['hidden_diff_pre_takeover_max']=float((hp[:n]-ht[:n]).abs().max())
    row['hidden_diff_at_trigger']=float((hp[K]-ht[K]).abs().max()) if K < min(len(hp),len(ht)) else None
    for nm,ep,hh in (('probe',p,hp),('takeover',t,ht)):
        if ep['on'] is None: row['online_vs_offline_'+nm]='not recorded'; continue
        kk=min(len(ep['on']),len(hh)); d=np.abs(ep['on'][:kk]-hh[:kk].cpu().numpy())
        row['online_vs_offline_'+nm]=dict(steps=int(kk),max_abs=float(d.max()))
    with torch.no_grad():
        vp=torch.tensor(np.asarray(p['vis'][K][None],np.float32)).cuda(); pp=torch.tensor(np.asarray(p['p33'][K][None],np.float32)).cuda()
        vt=torch.tensor(np.asarray(t['vis'][K][None],np.float32)).cuda(); pt=torch.tensor(np.asarray(t['p33'][K][None],np.float32)).cuda()
        ap_=m.denormalize_action(m.actor(torch.cat([hp[K][None],m.encode_step(vp,pp)],-1)))[0]
        at_=m.denormalize_action(m.actor(torch.cat([ht[K][None],m.encode_step(vt,pt)],-1)))[0]
    row['actor_action_diff_at_trigger']=float((ap_-at_).abs().max())
    row['bc_action_recorded_diff_at_trigger']=float(np.abs(p['act'][K]-t['act'][K]).max()) if K<len(p['act']) else None
    row['ppo_expert_action_diff_at_trigger']=float(np.abs(np.nan_to_num(p['exp'][K])-np.nan_to_num(t['exp'][K])).max()) if p['exp'] is not None else None
    row['tolerances']={'hidden_abs':TOL_H,'action_abs':TOL_A}
    row['online_offline_ok']=all(isinstance(row.get('online_vs_offline_'+w),dict) and row['online_vs_offline_'+w]['max_abs']<TOL_H for w in ('probe','takeover'))
    row['probe_take_hidden_ok']=bool(row['hidden_diff_pre_takeover_max']<TOL_H)
    row['actor_ok']=bool(row['actor_action_diff_at_trigger']<TOL_A)
    row['status']='verified' if (row['online_offline_ok'] and row['probe_take_hidden_ok'] and row['actor_ok']) else 'MISMATCH'
    res.append(row)
all_triggered = all(r['takeover_step']>=0 for r in res) if res else False
outd={'pairs':len(res),'all_triggered':all_triggered,'passed':all(r.get('status')=='verified' for r in res) if res else False,'rows':res}
o=ROOT/'data/m3_5/results/hidden_state_check_v3.json'; o.parent.mkdir(parents=True,exist_ok=True); o.write_text(json.dumps(outd,indent=1))
print(json.dumps({'pairs':outd['pairs'],'all_triggered':outd['all_triggered'],'passed':outd['passed']}))
for r in res: print(json.dumps(r,default=str))
print('WROTE',o)
