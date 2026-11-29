"""Author entry point of COPA (coach-player multi-agent RL) on the MPE84 task.

``run()`` trains one method with value-based multi-agent Q-learning:
parallel rollouts collect transitions with epsilon-greedy agents, the replay
buffer stores short windows of ``centralized_every + 1`` steps, and
:class:`QLearner` performs the updates. The other functions are the author's
evaluation, rendering and baseline helpers.

Array shapes returned by the wrappers (B = parallel envs, N = max agents,
K = all entities = agents + landmarks):
    o   [B, N, observation_dim]  per-agent own observation
    e   [B, K, entity_dim]       entity features (resources, home, invader, ...)
    c   [B, N, attribute_dim]    agent attributes (skills, speed)
    m   [B, N, K]                partial observability mask (what agent i sees)
    ms  [B, N, K]                full mask (which entities exist / are active)

In this project, support/runtime.py imports this module unchanged and swaps a
few hooks (Config, prerun, SummaryWriter, QLearner, make_parallel_env).
"""
import collections
import environment
import gym
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
import time
import torch
import torch.distributions as D
import yaml

from cv2 import VideoWriter, VideoWriter_fourcc

from config.config import Config
from environment.env_wrappers import SubprocVecEnv, DummyVecEnv
from environment.mpe84 import make_env
from modules.agent import Agent
from modules.q_learner import QLearner
from pathlib import Path
from torchvision.utils import save_image
from tqdm import tqdm
from tensorboardX import SummaryWriter

################################################################################
#
# utils functions
#
################################################################################

def make_parallel_env(n_rollout_threads, seed):
    """Create ``n_rollout_threads`` MPE84 environments.

    Worker ``rank`` seeds numpy with ``seed + 1000 * rank`` before building its
    environment, so every worker samples different tasks.

    Args:
        n_rollout_threads: Number of environments; 1 runs in-process.
        seed: Base seed of the run.

    Returns:
        A ``DummyVecEnv`` (1 env) or ``SubprocVecEnv`` (one process per env).
    """
    def get_env_fn(rank):
        """Return the factory function of environment worker ``rank``."""
        def init_env():
            """Seed numpy for this worker and build its environment."""
            np.random.seed(seed + rank * 1000)
            env = make_env()
            return env
        return init_env
    if n_rollout_threads == 1:
        return DummyVecEnv([get_env_fn(0)])
    else:
        return SubprocVecEnv([get_env_fn(i) for i in range(n_rollout_threads)])

def prerun(config):
    """Create the output directories of a run.

    Layout: ``./results/mpe/<method>+ctr<centralized_every>[+vi<lambda>]/run<seed>/logs``.

    Returns:
        ``(run_dir, log_dir)``.
    """
    suffix = f"{config.method}+ctr{config.centralized_every}"
    if "vi" in config.method:
        suffix = suffix + f"+vi{config.vi_lambda}"

    model_dir = Path('./results') / "mpe" / suffix
    run_num = config.seed
    curr_run = 'run%i' % run_num
    run_dir = model_dir / curr_run
    log_dir = run_dir / 'logs'
    os.makedirs(log_dir)
    return run_dir, log_dir

def reset_wrapper(env):
    """Reset all environments and return the first observation tuple.

    Returns:
        ``(o, e, c, mo, ms)``: observations, entities, attributes, partial mask
        and full mask (see module docstring for shapes). The environment returns
        both masks concatenated in its last dimension; they are split here.
    """
    o = env.reset()
    c = env.get_attributes()
    e = env.get_entities()
    m = env.get_observability()
    split = m.shape[-1] // 2
    mo, ms = m[..., :split], m[...,split:]
    return o, e, c, mo, ms

def step_wrapper(env, actions):
    """Step all environments with one action per agent.

    Args:
        env: Vectorised environment.
        actions: Integer actions of shape [B, N] (0..4, see MPE84 actions).

    Returns:
        ``(o, e, mo, ms, r, d)``: next observations, entities, partial mask,
        full mask, team reward per env (per-agent rewards summed) and done flags.
        Attributes do not change within an episode, so they are not returned.
    """
    no, r, d, _ = env.step(actions)
    ne = env.get_entities()
    m = env.get_observability()
    split = m.shape[-1] // 2
    mo, ms = m[..., :split], m[...,split:]
    return no, ne, mo, ms, r.sum(-1), d

def update_config(env, config):
    """Store the environment's input sizes on ``config`` for building the networks."""
    o = env.reset()
    c = env.get_attributes()
    e = env.get_entities()
    config.observation_dim = o.shape[-1]
    config.attribute_dim = c.shape[-1]
    config.entity_dim = e.shape[-1]
    # Actions: 0 no-op, 1 move -x, 2 move +x, 3 move -y, 4 move +y (multiagent/environment.py).
    config.n_actions = 5

################################################################################
#
# human expert trial
#
################################################################################

def approach(env, i, delta):
    """Teleport agent ``i`` a bounded step towards ``delta`` (scripted expert helper)."""
    agent = env.envs[0].agents[i]
    # normal max speed is divided by 10, consider speeding up and slowing down
    # to reach an object, it equals to use an average of half speed.
    max_v = agent.attribute[-1] / 20
    step = np.array([max_v, max_v])
    step = np.minimum(step, np.abs(delta))
    agent.state.p_pos = agent.state.p_pos + delta / np.sqrt(np.square(delta).sum()) * step

def expert():
    """Hand-written baseline policy: reports mean/std reward over 100 episodes.

    One agent chases the invader; the others fetch the resource matching their
    best skill and carry it home.
    """
    config = Config()
    env = make_parallel_env(1, config.seed)

    all_rewards = []
    for it in tqdm(range(100)):
        o, e, c, m, ms = reset_wrapper(env)
        max_n_agents = o.shape[1]
        n_agents = int((m.sum(-1) > 0).sum())
        n_entities = e.shape[1] - 1
        episode_reward = 0
        for t in range(config.max_steps):
            #frame = env.envs[0].render(mode="rgb_array")[0]
            catch_invade_i = -1
            if ms[0, 0, -1] == 1:
                invader_pos = e[0,-1,:2].reshape(1, 2)
                pos = o[0,:n_agents,2:4]
                delta = np.sqrt(np.square(pos - invader_pos).sum(-1))
                catch_invade_i = np.argmin(delta)
                approach(env, catch_invade_i, invader_pos.reshape(2) - pos[catch_invade_i])
            for i in range(n_agents):
                if i == catch_invade_i:
                    continue
                if o[0,i,5:8].sum() > 0: # hold something, go home
                    approach(env, i, e[0,0,:2] - o[0,i,2:4])
                else:
                    agent_specialty = np.argmax(c[0,i,:3])
                    targets = []
                    for j in range(n_entities):
                        if e[0,j,3+agent_specialty] == 1:
                            targets.append(j)
                    pos = np.array([e[0,j,:2] for j in targets])
                    delta = pos - o[0,i,2:4].reshape(1,2)
                    to = np.square(delta).sum(-1).argmin()
                    approach(env, i, pos[to] - o[0,i,2:4])

            actions = np.zeros((max_n_agents,))
            o, e, m, ms, r, d = step_wrapper(env, actions.reshape(1, -1))
            episode_reward += r.sum()
        all_rewards.append(episode_reward)
    all_rewards = np.array(all_rewards)
    print(f"mean reward {all_rewards.mean()} | std reward {all_rewards.std()}")
    return all_rewards.mean()

################################################################################
#
# train/test functions
#
################################################################################

def render_episodes():
    """Save per-step JPEG frames of 20 greedy episodes of a trained model to ``imgs/``.

    ``model_path`` below must be edited to point at a trained run.
    """
    from PIL import Image
    config = Config()
    n = 1
    env = make_parallel_env(n, 9999)
    update_config(env, config)

    model_path = "./results/mpe/{}/run0" # this is the path to your model

    # setup modules
    mac = Agent(config) # policy
    qlearner = QLearner(mac, config)
    qlearner.load_models(model_path)
    qlearner.cuda()

    all_rewards = []

    for it in range(20):
        save_path = f"imgs/{config.method}/it{it}/"
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        #fourcc = VideoWriter_fourcc(*'MP4V')
        #video = VideoWriter(f"{save_path}/epi{it+1}.mp4", fourcc, float(12), (700,700))
        o, e, c, m, ms = reset_wrapper(env)
        prev_a = torch.zeros(o.shape[0], o.shape[1]).long().to(config.device)
        rnn_hidden = mac.init_hidden(o.shape[0], o.shape[1])
        prev_z = torch.zeros(o.shape[0], o.shape[1], config.coach_hidden_dim).to(config.device)

        episode_reward = 0
        for t in range(config.max_steps):
            if "full" in config.method:
                m = ms
            o_, e_, c_, m_, ms_ = mac.tensorize(o, e, c, m, ms)
            if config.has_coach and t % config.centralized_every == 0:
               z_team, _, _ = qlearner.coach(o_, e_, c_, ms_)
               mac.set_team_strategy(z_team)

            frame = env.envs[0].render(mode="rgb_array")[0]
            #video.write(np.uint8(frame))
            #if t == 10:
                #print(o[0,:4])
            im = Image.fromarray(frame)
            im.save(f"{save_path}t{t}.jpg")

            actions, rnn_hidden = mac.step(o_, e_, c_, m_, ms_, rnn_hidden, prev_a, epsilon=0.)
            prev_a = torch.LongTensor(actions).to(config.device)
            o, e, m, ms, r, d = step_wrapper(env, actions)
            episode_reward += r.sum()

            #if (t+1) % config.centralized_every == 0 and config.has_coach:
            #    prev_z = z

        all_rewards.append(episode_reward)
        #video.release()
    all_rewards = np.array(all_rewards)
    print(f"mean reward {all_rewards.mean()} | std reward {all_rewards.std()}")
    return all_rewards.mean()

def test_training():
    """Evaluate a trained model with partial strategy broadcasting.

    The coach's new strategy is only sent to agents whose strategy changed by
    more than an L2 distance of 5; prints the resulting broadcast rate and the
    mean/std reward over 100 episodes.
    """
    config = Config()
    n = 1
    env = make_parallel_env(n, 100000)
    update_config(env, config)

    model_path = "./results/mpe/{}/run0" # this is the path to your model

    # setup modules
    mac = Agent(config) # policy
    qlearner = QLearner(mac, config)
    qlearner.load_models(model_path)
    qlearner.cuda()

    all_rewards = []

    #orders = tt_orders = 0
    orders = 0
    tt_orders = 1e-12
    for it in tqdm(range(100)):
        o, e, c, m, ms = reset_wrapper(env)
        rnn_hidden = mac.init_hidden(o.shape[0], o.shape[1])

        episode_reward = 0
        prev_z = None
        for t in range(config.max_steps):
            o_, e_, c_, m_, ms_ = mac.tensorize(o, e, c, m, ms)
            if config.has_coach and t % config.centralized_every == 0:
                _, z_team, logvar = qlearner.coach(o_, e_, c_, ms_)
                if prev_z is None:
                    mac.set_team_strategy(z_team)
                    prev_z = z_team
                else:
                    bs, n = z_team.shape[:2]
                    mask = ms_.sum(-1).gt(0).float()
                    #normal = D.Normal(z_team, (0.5*logvar).exp())
                    #logprob = normal.log_prob(prev_z).sum(-1)
                    #prob = logprob.exp()
                    #broadcast = (prob > 0.001).float()
                    #import pdb; pdb.set_trace()
                    l2 = (z_team - prev_z).pow(2).sum(-1).sqrt()
                    broadcast = (l2 > 5).float()
                    mac.set_part_team_strategy(z_team, broadcast)
                    #import pdb; pdb.set_trace()
                    orders += (broadcast * mask).sum()
                    tt_orders += mask.sum()
                    prev_z = mac.z_team.clone()

            actions, rnn_hidden = mac.step(o_, e_, c_, m_, ms_, rnn_hidden, epsilon=0.)
            o, e, m, ms, r, d = step_wrapper(env, actions)
            episode_reward += r.sum()

        all_rewards.append(episode_reward)
    all_rewards = np.array(all_rewards)
    print(f"broadcast rate {orders/tt_orders}")
    print(f"mean reward {all_rewards.mean()} | std reward {all_rewards.std()}")
    return all_rewards.mean()

def random():
    """Uniform random policy baseline: mean/std team reward over 100 episodes."""
    config = Config()
    n = 8
    env = make_parallel_env(n, 10000)

    all_rewards = []
    for it in tqdm(range(100)):
        episode_reward = 0.
        env.reset()
        for t in range(config.max_steps):
            #frame = env.envs[0].render(mode="rgb_array")[0]
            actions = np.random.randint(5, size=(n, 6))
            _, r, _, _ = env.step(actions)
            #if r.sum() > 0:
            #print(o[0,:,2:4].max(), o[0,:,2:4].min())
            #print(r[0])
            #import pdb; pdb.set_trace()
            episode_reward += r.sum(-1)
        all_rewards.append(episode_reward)
    all_rewards = np.array(all_rewards)
    print(f"mean reward {all_rewards.mean()} | std reward {all_rewards.std()}")
    return all_rewards.mean()

def run():
    """Train one method for ``config.total_steps`` environment steps.

    Per iteration (one episode in each of the parallel environments):
      * epsilon decays exponentially from 1.0 to 0.05 over all iterations;
      * every ``centralized_every`` steps the coach (if any) computes a team
        strategy from the full state and broadcasts it to the agents;
      * windows of ``centralized_every + 1`` consecutive transitions are pushed
        to the replay buffer, one per environment;
      * a learner update happens every ``update_every`` environment steps;
      * every 100 iterations the stats and model checkpoints are saved.
    """
    config = Config()
    run_dir, log_dir = prerun(config)

    env = make_parallel_env(config.n_rollout_threads, config.seed)
    update_config(env, config)

    config.pprint()

    # setup modules
    mac = Agent(config) # policy
    qlearner = QLearner(mac, config)
    if config.device == "cuda":
        qlearner.cuda()

    train_stats = {
        "reward": [],
    }

    step = 0
    reward_buffer = collections.deque(maxlen=100)

    use_tqdm = True
    # Iterations = episodes per environment; each one is max_steps long in every env.
    n_iters = config.total_steps // config.max_steps // config.n_rollout_threads

    if use_tqdm:
        pbar = tqdm(total=n_iters)

    prev_update_step = 0

    start_epsilon = 1.0
    end_epsilon = 0.05

    # Decay rate so that exp(-delta * n_iters) == end_epsilon.
    delta = -np.log(end_epsilon) / n_iters

    logger = SummaryWriter(log_dir)

    for it in range(n_iters):
        o, e, c, m, ms = reset_wrapper(env)
        prev_a = torch.zeros(o.shape[0], o.shape[1]).long().to(config.device)

        # Sliding window holding the last centralized_every + 1 transitions.
        temporal_buffer = collections.deque(maxlen=config.centralized_every+1) # record t=0,1,...T

        episode_reward = 0.
        epsilon = min(start_epsilon, max(end_epsilon, np.exp(-it * delta)))

        rnn_hidden = mac.init_hidden(o.shape[0], o.shape[1])

        for t in range(config.max_steps):
            step += config.n_rollout_threads

            # "full" sees everything always; "interval" sees everything at coach steps.
            if "full" in config.method:
                m = ms
            if "interval" in config.method and t % config.centralized_every == 0:
                m = ms

            o_, e_, c_, m_, ms_ = mac.tensorize(o, e, c, m, ms)

            # Coach step: compute and broadcast a new team strategy (no gradients here).
            if config.has_coach and t % config.centralized_every == 0:
                with torch.no_grad():
                    z_team, _, _ = qlearner.coach(o_, e_, c_, ms_)
                    mac.set_team_strategy(z_team)

            actions, rnn_hidden = mac.step(o_, e_, c_, m_, ms_, rnn_hidden, prev_a, epsilon) # [n_agents,]
            prev_a = torch.LongTensor(actions).to(config.device)

            no, ne, nm, nms, r, d = step_wrapper(env, actions)

            temporal_buffer.append((o, e, c, m, ms, actions, r))
            episode_reward += r

            # Every centralized_every steps, store the window as one training sample per env.
            if t % config.centralized_every == 0 and t > 0:
                O, E, C, M, MS, A, R = map(np.stack, zip(*temporal_buffer))
                for j in range(config.n_rollout_threads):
                    qlearner.buffer.push(O[:,j], E[:,j], C[:,j],
                                         M[:,j], MS[:,j], A[:,j], R[:,j])

            if (step - prev_update_step) >= config.update_every:
                prev_update_step = step
                qlearner.update(logger, step)

            o = no; e = ne; m = nm; ms = nms

        # Logged reward = mean of the last 100 episode returns (across envs).
        reward_buffer.extend(episode_reward)
        pbar.update(1)
        running_reward_mean = np.array(reward_buffer).mean()
        train_stats["reward"].append((step, running_reward_mean))
        logger.add_scalar("reward", running_reward_mean, step)
        pbar.set_description(f"ep {it:10d} | {running_reward_mean:8.4f} |")

        if (it+1) % 100 == 0 or (it+1 == n_iters):
            with open(f"{log_dir}/stats.npy", 'wb') as f:
                np.save(f, train_stats)
            f.close()
            qlearner.save_models(f"{run_dir}")

    if use_tqdm:
        pbar.close()
    env.close()

if __name__ == "__main__":
    #test()
    run()
    #expert()
    #random()
