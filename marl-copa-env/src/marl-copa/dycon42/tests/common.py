"""Shared helpers of the DyCon v4.2 tests (from the archived test_v42_latent.py / dycon5 tests, user 2026-12-17)."""
import torch

N = 6
DIMS = dict(observation_dim=14, attribute_dim=4, entity_dim=7, n_actions=5)


def env_obs(cfg, steps=5, B=2):
    """Local observations of B real environments after ``steps`` random actions."""
    from dycon.env.vec_env import VecEnv
    from dycon.rollout import local_view, to_torch
    venv = VecEnv(cfg, B, 0, in_process=True)
    obs = venv.reset()
    for _ in range(steps):
        obs, _, _, _ = venv.step(torch.randint(0, 5, (B, N)).numpy())
    venv.close()
    return local_view(to_torch(obs, 'cpu'), cfg.obs.mode)


def linked(obs, delay=0):
    """The observation with every radio link up and no delay (deterministic consensus tests)."""
    o = dict(obs)
    o['links'] = torch.ones_like(obs['links']) * obs['alive'].view(obs['alive'].shape[0], 1, 1, -1) * \
        obs['alive'].view(obs['alive'].shape[0], 1, -1, 1)
    o['delay'] = torch.full_like(obs['delay'], delay)
    return o


def run(ag, obs, steps=3, T_r=0.5):
    st, hist, aux = ag.init_state(obs['alive']), [], None
    for _ in range(steps):
        q, st, msgs, aux = ag.forward_step(obs, st, hist, T_r)
        hist = (hist + [msgs])[-2:]
    return q, st, aux
