"""Does v42's public decoder send different jobs to the same target? (2026-12-13)

Greedy replays as dycon42.homogeneity (first 10 S5 scenarios, best_val). Per step, for every free agent
(alive, not carrying), the decoder's map job -> map entry for all m jobs is captured from own_decode.
"""
import json, sys
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
import torch
from dycon42.install import install
install()
from dycon import paths  # noqa: E402
paths.setup()
from dycon.config import load_run_config
from dycon.env.dynamic_env import DynamicResourceEnv
from dycon.env.scenario import load_set
from dycon.env.vec_env import stack
from dycon.methods import build, dims_from_obs
from dycon.rollout import DyConPolicy
from dycon.strategy import isolated_rng

KIND = lambda s: 'home' if s == 0 else ('invader' if s == 7 else 'resource')


def seed(run_dir, n_ep=10):
    ck = Path(run_dir) / 'best_val'
    cfg = load_run_config(ck / 'effective_config.yaml'); cfg.device = 'cpu'
    env = DynamicResourceEnv(cfg)
    method = build(cfg, dims_from_obs(stack([env.reset()]), cfg), train=False)
    method.load_for_eval(ck)
    ag = method.agent
    cap = []
    orig = ag.own_decode
    def hook(M, own, hold):
        out = orig(M, own, hold); cap.append(out[3].clone()); return out
    ag.own_decode = hook
    m = cfg.model.n_roles
    c = Counter()
    nslots, allsame, near = [], [], []
    job_kind = np.zeros((m, 3))
    with isolated_rng(), torch.no_grad():
        for sc in load_set('S5')[:n_ep]:
            env = DynamicResourceEnv(cfg)
            obs1 = env.reset(sc)
            pol = DyConPolicy(ag, cfg.obs.mode, torch.device('cpu'), cfg)
            obs = stack([obs1]); pol.reset(obs)
            for _ in range(cfg.env.max_steps):
                cap.clear()
                actions, rec = pol.act(obs, 0.0, cfg.consensus.T_r_end)
                slots = cap[-1][0].numpy()                       # [N, m]
                job = np.asarray(rec['aux']['job'])[0]
                tgt = np.asarray(rec['aux']['target'])[0]
                free = [i for i in range(len(job)) if obs1['alive'][i] > 0 and job[i] >= 0
                        and int(env.world.agents[i].hold) == 0]
                for i in free:
                    s = slots[i]
                    nslots.append(len(set(s.tolist()))); allsame.append(float(len(set(s.tolist())) == 1))
                    k = KIND(int(s[job[i]])); job_kind[job[i], ['home', 'resource', 'invader'].index(k)] += 1
                for a, b in combinations(free, 2):
                    st = np.linalg.norm(tgt[a] - tgt[b]) < 0.05
                    sj = job[a] == job[b]
                    c['pairs'] += 1
                    c['same_target'] += st
                    c['same_target_same_job'] += st and sj
                    c['same_target_diff_job'] += st and not sj
                    c['diff_job'] += not sj
                    if st:
                        c['st_' + KIND(int(slots[a][job[a]]))] += 1
                        # could b have avoided it? some other job of b decodes to another entry
                        c['st_avoidable'] += int(any(slots[b][t] != slots[a][job[a]] for t in range(m)))
                obs1, _, _, _ = env.step(actions[0])
                obs = stack([obs1])
    P = c['pairs']
    return dict(
        target_pair_same=c['same_target'] / P,
        share_same_target_with_diff_jobs=c['same_target_diff_job'] / max(c['same_target'], 1),
        p_same_target_given_diff_job=c['same_target_diff_job'] / max(c['diff_job'], 1),
        p_same_target_given_same_job=c['same_target_same_job'] / max(P - c['diff_job'], 1),
        distinct_entries_of_5_jobs=float(np.mean(nslots)), all_5_jobs_same_entry=float(np.mean(allsame)),
        same_target_kind={k: c['st_' + k] / max(c['same_target'], 1) for k in ('home', 'resource', 'invader')},
        same_target_avoidable=c['st_avoidable'] / max(c['same_target'], 1),
        job_to_kind=(job_kind / np.maximum(job_kind.sum(1, keepdims=True), 1)).round(2).tolist(),
        job_use=(job_kind.sum(1) / job_kind.sum()).round(2).tolist())


if __name__ == '__main__':
    res = {}
    for s in sys.argv[1:]:
        res[s] = seed(paths.ROOT / 'results_v42/tr_A_v42_latent/dycon' / s)
        print(s, json.dumps(res[s]), flush=True)
    Path('r_evals/v42_latent_decoder_20261213/decoder_check.json').write_text(json.dumps(res, indent=1))
