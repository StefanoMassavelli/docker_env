"""Does a trained v4.5 robot use its task? S5 reward with its own task, a random one and none (paper ladder, January 2027).

Usage: python3 -B scripts/oneoff/plan_follow_test.py tr_A_v45:1001 tr_A_v45:1005   (from the project root, CPU)
"""
import sys; sys.path.insert(0,'/root/marl-copa')
import torch, numpy as np
from dycon45.install import install; install()
from pathlib import Path
from dycon import config as C
from dycon.env.scenario import load_set
from dycon.env.vec_env import VecEnv
from dycon.methods import build, dims_from_obs
from dycon45.agent import GAINS, NO, N_TASK
idx=torch.arange(6); EP=100
print('%-22s %-7s %7s %9s %9s %8s %8s'%('run','task','reward','takes one','greedy chg','Q gap','Q spread'))
for tag,seed in [a.split(':') for a in sys.argv[1:]]:
    run=Path('results/2027-01-01_paper-ladder/data')/tag/'dycon'/('seed'+seed)
    cfg=C.load_run_config(run/'effective_config.yaml'); cfg.device='cpu'; sc=load_set('S5')[:EP]
    for mode in ('own','random','none'):
        torch.manual_seed(0)
        venv=VecEnv(cfg,EP,1,in_process=True); obs=venv.reset(sc)
        m=build(cfg,dims_from_obs(obs,cfg),train=False); m.load_for_eval(run/'best_val'); m.policy.reset(obs); ag=m.agent
        op=ag.plan
        def plan(T,known,age,gp,vp,row,old,delay,_o=op):
            r=_o(T,known,age,gp,vp,row,old,delay); task=r['task'].clone(); ok=row[...,GAINS]>NO/2
            if mode=='none': mine=torch.full_like(task[:,idx,idx],-1)
            elif mode=='random':
                u=torch.rand(ok.shape).masked_fill(~ok,-1); mine=torch.where(ok.any(-1),u.argmax(-1),torch.full_like(task[:,idx,idx],-1))
            else: return r
            task[:,idx,idx]=mine; r['task']=task; return r
        ag.plan=plan
        # Q of every option of the own robot, from the inputs of the head
        seen=[]
        hk=ag.q_head.register_forward_hook(lambda mod,i,o: seen.append((i[0],o)))
        R=np.zeros(EP); tk=[]; chg=[]; gap=[]; spr=[]
        for t in range(145):
            seen.clear(); al=torch.as_tensor(obs['alive'])>0
            a,rec=m.policy.act(obs,0.0,0.3); task=torch.as_tensor(rec['aux']['task']); has=(task>=0)&al; tk.append(has[al].float())
            x,q=seen[0]; h=x[...,:ag.hidden]
            with torch.no_grad():   # same robot and memory, task inputs of another robot of the batch
                hk.remove(); p=torch.randperm(x.shape[0]); y=torch.cat([h,x[p][...,ag.hidden:]],-1); q2=ag.q_head(y); hk=ag.q_head.register_forward_hook(lambda mod,i,o: seen.append((i[0],o)))
            sel=(al&al[p]); chg.append((q.argmax(-1)!=q2.argmax(-1))[sel].float()); gap.append((q.max(-1)[0]-q2.max(-1)[0]).abs()[sel]); spr.append((q.max(-1)[0]-q.min(-1)[0])[sel])
            obs,r=venv.step(a)[:2]; R+=np.asarray(r,dtype=float).reshape(EP,-1)[:,0]
        c=torch.cat
        print('%-22s %-7s %7.1f %9.3f %9.3f %8.3f %8.3f'%(tag+':'+seed,mode,R.mean(),c(tk).mean(),c(chg).mean(),c(gap).mean(),c(spr).mean()),flush=True)
