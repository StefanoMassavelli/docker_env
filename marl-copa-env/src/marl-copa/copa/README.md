# COach-PlAyer (COPA) MARL

## In short

Author code of COPA (Liu et al., ICML 2021; commit `b7c4d19`, `UPSTREAM.json`). The project uses it for two **baselines**,
**A-QMIX** (attention QMIX, no communication) and **COPA** (A-QMIX + an omniscient coach), built from these modules by
`dycon/baselines.py:1-8` on the project's harvest + defend environment (`docs/TECHNICAL_REPORT.md`, Research log §4.4 in Appendix A; old line 334); `main.py` is the
author's own loop on `environment/mpe84.py`. `modules/consensus.py` is a project addition, not author code; files that
differ from the author's show it in `UPSTREAM.json` (`source_sha256` vs `upstream_source_sha256`).

### What it does
- **Agent** (one network shared by all agents, `modules/agent.py`): embeds its observation, attributes and previous action,
  attends (masked multi-head attention, `modules/attention.py`) over the entities it sees, updates a GRU and outputs one
  Q-value per action (no-op + 4 moves, `main.py:140`); epsilon-greedy (`modules/agent.py:253-272`).
- **A-QMIX**: a monotonic QMIX mixer (`modules/mixer.py`) turns the agents' Q-values into a team value Q_tot, with weights
  from attention hypernetworks over the full state. WHY monotonic: each agent can act greedily on its own Q while the
  team value is what is trained (`modules/mixer.py:8-10`).
- **COPA**: a **coach** (`modules/coach.py`) sees the full state and every `centralized_every` = 4 steps gives each agent a
  Gaussian strategy z (128 numbers), appended to the GRU state before the Q-head (`modules/agent.py:160-166`). The VI term
  makes z recoverable from the agent's later trajectory, so z must shape behaviour (`modules/coach.py:1-7`).
- Methods (`config/config.py:47-50`; project names `support/common.py:12-14`): `aqmix`, `aqmix+full` (every agent sees
  everything, an oracle, `main.py:429-430`), `aqmix+coach` (COPA w/o VI), `aqmix+coach+vi` (COPA), `consensus` (project).

### What it needs (inputs)
- **Observations** (shapes `main.py:9-15`): `o` own velocity, position, held colour, last touch (14 numbers,
  `environment/mpe84.py:379-388`); `e` entity position + type (7); `c` 3 colour skills + speed (`environment/mpe84.py:161`);
  `m` partial mask (radius 0.2, `environment/mpe84.py:41`); `ms` full "exists" mask; team reward = sum (`main.py:129`).
- **Messages**: A-QMIX none; COPA a coach -> agents downlink of z every 4 steps (`main.py:437-440`), computed from the full
  state, i.e. omniscient by design (`dycon/baselines.py:6-8`). **Training only**: mixer and VI read the full state and all
  actions; the replay buffer holds windows of `centralized_every + 1` steps (`main.py:418-455`; 100000, `config/default.yaml:2`).
- **Config**: `config/default.yaml` + flags (`config/config.py:21-50`); coach methods scale the batch by `8 / centralized_every`
  (`config/config.py:47-48`). In this project the values come from `inherited_from_copa` (`dycon/config/dycon.yaml:196-204`)
  via `copa_namespace` (`dycon/learner.py:184-210`). **Data**: `test.npy` (attributes of the 5/6-agent tests `mpe84_5/6.py`).

### Where the learning is
One RMSprop step on `td_error + elbo` (`modules/q_learner.py:245`); TD target r_t + 0.99 max Q_tot_target(t+1), no terminal
mask (`modules/q_learner.py:188-191`); target networks copied every 200 updates (`modules/q_learner.py:259-260`). The
imaginary TD term (A-IQMIX, `modules/q_learner.py:199-223`) runs only for methods containing `aiqmix`, never here.

| Learned module | Trained by | Where |
|---|---|---|
| Agent: encoders, attention, MLP, GRU, Q-head | TD loss (MSE) | `modules/agent.py:67-93`, `modules/q_learner.py:190-191` |
| Mixer: 4 attention hypernets (A-QMIX) or 4 MLPs on coach features (COPA) | same TD loss | `modules/mixer.py:72-97` |
| Coach: encoder, attention, mean / log-variance heads | TD loss (z recomputed with gradient, `q_learner.py:134-138`) + `vi_lambda` x VI - `vi_lambda`/10 x entropy | `modules/coach.py:34-40`, `modules/q_learner.py:230-236` |
| VI posterior q(z given own trajectory) | negative log-likelihood of the coach's z | `modules/coach.py:113-125`, `:168-169` |
| Consensus net (project addition) | TD loss through the Q-head | `modules/consensus.py:15`, `:48`; `modules/agent.py:48` |

### What it achieves
Test set S5 (5 agents, unseen characteristics, 1000 stored episodes, `docs/TECHNICAL_REPORT.md`, Research log §0; old line 34), 12 seeds,
mean +/- std over seeds, Welch t-test vs COPA. Source: `results/2026-12-16_v42-seeds12/data/v42_12_compare_S5.txt` (was
`results_v42/v42_12_compare_S5.txt`), section "All seeds, Welch vs +COPA_std". This code produced ranks 1 and 7.

| Rank | Run | Method | Reward | vs COPA |
|---|---|---|---|---|
| 1 | `+COPA_std` | **COPA (this code)** | 164.9 +/- 14.6 | - |
| 2 | `+mag1A` | Mag1 (archived, record only) | 153.0 +/- 11.6 | -11.8 (p = 0.039) |
| 3 | `+v42A` | DyCon v4.2 | 144.6 +/- 10.2 | -20.3 (p = 0.001) |
| 4 | `+v5A_fl` | v5 FL (archived) | 140.2 +/- 15.4 | -24.7 (p = 0.001) |
| 5 | `+v4A_std` | DyCon v4 | 134.1 +/- 14.7 | -30.8 (p = 0.000) |
| 6 | `+AQMIX_memComm` | A-QMIX + carried memory (`dycon4/aqmix_comm.py`, not this code) | 125.3 +/- 6.7 | -39.6 (p = 0.000) |
| 7 | `+AQMIX_std` | **A-QMIX (this code)** | 113.0 +/- 13.0 | -51.9 (p = 0.000) |

With the 2 seeds farthest from the median removed (same file, first section): COPA 169.4 +/- 10.7, A-QMIX 108.3 +/- 7.0.
WHY COPA is on top: its coach sees the whole map, so it is an upper reference, not a decentralised competitor; the gap to
it is an information gap (`docs/TECHNICAL_REPORT.md`, Research log §0 finding 3; old lines 55-58).

## Original author README (unchanged)

This is the implementation for [Coach-Player Multi-Agent Reinforcement Learning
for Dynamic Team Composition](https://arxiv.org/pdf/2105.08692.pdf) **(ICML 2021)**

 <img src="https://github.com/Cranial-XIX/marl-copa/blob/master/misc/copa.png" width="500" height="225">

## Dependency
Install the multiagent-particle-envs:
```
pip install -e multiagent-particle-envs/
```

## Experiment 
Please see run.sh for examples of running the code
```
./run.sh
```

## Citation
If you find this work interesting or the repo useful, please consider citing [this paper](https://arxiv.org/pdf/2105.08692.pdf):
```
@InProceedings{pmlr-v139-liu21m,
  title = 	 {Coach-Player Multi-agent Reinforcement Learning for Dynamic Team Composition},
  author =       {Liu, Bo and Liu, Qiang and Stone, Peter and Garg, Animesh and Zhu, Yuke and Anandkumar, Anima},
  booktitle = 	 {Proceedings of the 38th International Conference on Machine Learning},
  pages = 	 {6860--6870},
  year = 	 {2021},
  editor = 	 {Meila, Marina and Zhang, Tong},
  volume = 	 {139},
  series = 	 {Proceedings of Machine Learning Research},
  month = 	 {18--24 Jul},
  publisher =    {PMLR},
  pdf = 	 {http://proceedings.mlr.press/v139/liu21m/liu21m.pdf},
  url = 	 {https://proceedings.mlr.press/v139/liu21m.html},
  abstract = 	 {In real-world multi-agent systems, agents with different capabilities may join or leave without altering the team’s overarching goals. Coordinating teams with such dynamic composition is challenging: the optimal team strategy varies with the composition. We propose COPA, a coach-player framework to tackle this problem. We assume the coach has a global view of the environment and coordinates the players, who only have partial views, by distributing individual strategies. Specifically, we 1) adopt the attention mechanism for both the coach and the players; 2) propose a variational objective to regularize learning; and 3) design an adaptive communication method to let the coach decide when to communicate with the players. We validate our methods on a resource collection task, a rescue game, and the StarCraft micromanagement tasks. We demonstrate zero-shot generalization to new team compositions. Our method achieves comparable or better performance than the setting where all players have a full view of the environment. Moreover, we see that the performance remains high even when the coach communicates as little as 13% of the time using the adaptive communication strategy.}
}

```
