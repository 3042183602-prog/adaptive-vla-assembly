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
        p33=np.concatenate([prop,priv[:,21:24]],1).astype(np.float32) if ext=='rel_pos' else prop
        out[(int(meta['xy_mm']),int(meta['tilt_deg']),int(meta['seed']))]=dict(meta=meta,vis=vis,on=on,p33=p33,step=int(meta.get('takeover_step',-1)))
    return out
def hseq(ep):
    v=torch.tensor(ep['vis'][None].float()).cuda(); p=torch.tensor(ep['p33'][None]).cuda()
    h=torch.zeros(1,m.cfg.gru_hidden).cuda(); hs=[]
    with torch.no_grad():
        for t in range(p.shape[1]):
            h=m.gru(m.encode_step(v[:,t],p[:,t]),h); hs.append(h[0].clone())
    return torch.stack(hs)
P,T=load('m35h_probe'),load('m35h_takeover'); res=[]
for k in sorted(set(P)&set(T)):
    p,t=P[k],T[k]; row=dict(group='xy%02d_tilt%02d'%(k[0],k[1]),seed=k[2],takeover_step=t['step'],
        vis_probe=p['vis'] is not None, vis_take=t['vis'] is not None)
    if p['vis'] is None or t['vis'] is None:
        row['status']='IMPOSSIBLE: visual tokens missing'; res.append(row); continue
    hp,ht=hseq(p),hseq(t)
    for nm,ep,hh in (('probe',p,hp),('takeover',t,ht)):
        if ep['on'] is None: row['online_vs_offline_'+nm]='online hidden not recorded'; continue
        n=min(len(ep['on']),len(hh)); d=np.abs(ep['on'][:n]-hh[:n].cpu().numpy())
        row['online_vs_offline_'+nm]=dict(steps=int(n),max_abs=float(d.max()),max_rel=float(d.max()/(np.abs(ep['on'][:n]).max()+1e-12)))
    n=min(len(hp),len(ht),(t['step']+1) if t['step']>=0 else len(hp))
    d=(hp[:n]-ht[:n]).abs(); row['probe_vs_take_hidden_max_abs']=float(d.max()); row['steps_compared']=int(n)
    if t['step']>=0:
        k2=t['step']
        with torch.no_grad():
            xp=m.encode_step(torch.tensor(p['vis'][k2][None].float()).cuda(),torch.tensor(p['p33'][k2][None]).cuda())
            xt=m.encode_step(torch.tensor(t['vis'][k2][None].float()).cuda(),torch.tensor(t['p33'][k2][None]).cuda())
            ap_=m.denormalize_action(m.actor(torch.cat([hp[k2][None],xp],-1)))[0]
            at_=m.denormalize_action(m.actor(torch.cat([ht[k2][None],xt],-1)))[0]
        row['actor_action_max_abs_diff']=float((ap_-at_).abs().max())
    on_ok=all(isinstance(row.get('online_vs_offline_'+w),dict) and row['online_vs_offline_'+w]['max_abs']<TOL_H for w in ('probe','takeover'))
    row['tolerances']={'hidden_abs':TOL_H,'action_abs':TOL_A}
    row['online_offline_ok']=bool(on_ok); row['probe_take_ok']=bool(row['probe_vs_take_hidden_max_abs']<TOL_H)
    row['action_ok']=bool(row.get('actor_action_max_abs_diff',0.0)<TOL_A)
    row['status']='verified' if (on_ok and row['probe_take_ok'] and row['action_ok']) else 'MISMATCH'
    res.append(row)
res_all={'pairs':len(res),'passed':all(r.get('status')=='verified' for r in res) if res else False,'rows':res}
out=ROOT/'data/m3_5/results/hidden_state_check.json'; out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(res_all,indent=1))
print(json.dumps({'pairs':res_all['pairs'],'passed':res_all['passed']}))
for r in res: print(json.dumps(r,default=str))
print('WROTE',out)
