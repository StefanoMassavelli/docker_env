#!/usr/bin/env python3
"""Export trained MARL / Consensus policy to ONNX and TorchScript for Unitree Go2 ROS2 deployment."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import yaml

# Make the author code (copa/) importable: modules.agent, modules.consensus, ...
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'copa'))

# Training shapes of MPE84: 6 agent slots and 8 landmarks (home, 6 resources, invader).
N_AGENTS, N_LANDMARKS = 6, 8
# Observation range of MPE84 agents, in MPE units (world.observable_range).
OBSERVABLE_RANGE = 0.2


def create_export_wrapper(mac, config):
    """Wrap a trained Agent so that one call computes the action of agent slot 0.

    Args:
        mac: Trained :class:`Agent` (on CPU, in eval mode).
        config: Its configuration (method, sizes).

    Returns:
        A ``Go2DeployablePolicy`` module (see its forward docstring).

    Raises:
        ValueError: For coach methods, whose strategy needs the centralised coach.
    """
    import torch
    import torch.nn as nn

    if getattr(config, 'has_coach', False):
        raise ValueError('Coach methods need the centralised coach and cannot run on one robot')

    class Go2DeployablePolicy(nn.Module):
        """Greedy policy over the full MPE84 input layout; returns results for slot 0.

        Peers fill agent slots 1..5, so the consensus network runs locally over
        this robot and its neighbours exactly as during training.
        """
        def __init__(self, agent_model):
            """Keep the trained agent network."""
            super().__init__()
            self.agent = agent_model
            self.strategy_dim = int(getattr(agent_model, 'consensus_dim', 0))

        def forward(self, o, e, c, m, ms, rnn_hidden, prev_a):
            """Run one decision step.

            Args:
                o: Observations [1, N, observation_dim].
                e: Landmark features [1, L, entity_dim].
                c: Raw agent attributes [1, N, attribute_dim] (shifted by -0.5 here,
                   as ``Agent.tensorize`` does).
                m: Partial visibility mask [1, N, N + L].
                ms: Full (existence) mask [1, N, N + L].
                rnn_hidden: GRU states [1, N, hidden_dim].
                prev_a: Previous actions [1, N] (int64).

            Returns:
                ``(action, q_values, next_rnn_hidden, z_consensus)``: greedy action of
                slot 0 (int64 scalar), its Q-values [5], the next "hidden state" of
                all slots [N, hidden_dim] (as in training, these are the agent's
                attention features; see Agent.q) and slot 0's consensus strategy [strategy_dim]
                (empty for methods without consensus).
            """
            qa, _, _, next_rnn = self.agent(o, e, c - 0.5, m, ms, rnn_hidden, prev_a)
            q0 = qa[0, 0]
            action = torch.argmax(q0, dim=-1)
            if self.strategy_dim:
                z = self.agent.z_team[0, 0]
            else:
                z = torch.zeros(0)
            return action, q0, next_rnn, z

    return Go2DeployablePolicy(mac)


def load_agent(checkpoint_dir):
    """Rebuild the trained Agent on the CPU from ``mac.th`` and ``config.yaml``.

    Returns:
        ``(agent, config)``.
    """
    import torch
    from modules.agent import Agent
    checkpoint_dir = Path(checkpoint_dir).resolve()
    config_path, weights_path = checkpoint_dir / 'config.yaml', checkpoint_dir / 'mac.th'
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.yaml at {checkpoint_dir}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing mac.th weights at {checkpoint_dir}")
    # The saved run configuration is complete; no author Config() (it parses sys.argv).
    config = SimpleNamespace(**yaml.safe_load(config_path.read_text()))
    config.device = 'cpu'
    agent = Agent(config)
    agent.load_state_dict(torch.load(weights_path, map_location='cpu'), strict=True)
    agent.eval()
    return agent, config


def dummy_inputs(config):
    """Zero inputs with the training shapes, used for tracing."""
    import torch
    n_all = N_AGENTS + N_LANDMARKS
    ms = torch.zeros(1, N_AGENTS, n_all)
    ms[0, 0, 0] = 1.0  # slot 0 exists and sees itself
    return (torch.zeros(1, N_AGENTS, config.observation_dim),
            torch.zeros(1, N_LANDMARKS, config.entity_dim),
            torch.zeros(1, N_AGENTS, config.attribute_dim),
            ms.clone(), ms,
            torch.zeros(1, N_AGENTS, config.agent_hidden_dim),
            torch.zeros(1, N_AGENTS, dtype=torch.long))


def export_policy(checkpoint_dir, output_dir, formats=('onnx', 'torchscript')):
    """Export a checkpoint as TorchScript and/or ONNX plus a metadata.json.

    Args:
        checkpoint_dir: Directory with ``mac.th`` and ``config.yaml``.
        output_dir: Destination directory (created if needed).
        formats: Any of 'onnx', 'torchscript' or 'both'.

    Returns:
        The metadata dictionary that was written.

    Raises:
        FileNotFoundError: If the weights or the config are missing.
        ValueError: For coach methods.
    """
    import torch
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    agent, config = load_agent(checkpoint_dir)
    deploy_model = create_export_wrapper(agent, config)
    deploy_model.eval()
    inputs = dummy_inputs(config)

    if 'torchscript' in formats or 'both' in formats:
        ts_path = output_dir / 'policy_go2.pt'
        with torch.no_grad():
            traced = torch.jit.trace(deploy_model, inputs, check_trace=False)
        traced.save(str(ts_path))
        print(f"✅ Exported TorchScript model to: {ts_path}")

    if 'onnx' in formats or 'both' in formats:
        onnx_path = output_dir / 'policy_go2.onnx'
        torch.onnx.export(
            deploy_model, inputs, str(onnx_path),
            input_names=['observation', 'entities', 'attributes', 'local_mask', 'full_mask',
                         'rnn_hidden', 'prev_action'],
            output_names=['action', 'q_values', 'next_rnn_hidden', 'z_consensus'],
            opset_version=14)
        print(f"✅ Exported ONNX model to: {onnx_path}")

    # Everything the robot side (ros2_go2/policy_io.py) needs to rebuild the inputs.
    metadata = {
        'model_name': 'Go2 MARL Decentralized Policy',
        'method': getattr(config, 'method', 'consensus'),
        'n_agents': N_AGENTS,
        'n_landmarks': N_LANDMARKS,
        'observation_dim': config.observation_dim,
        'attribute_dim': config.attribute_dim,
        'entity_dim': config.entity_dim,
        'hidden_dim': config.agent_hidden_dim,
        'comm_range': getattr(config, 'comm_range', 0.5),
        'consensus_rounds': getattr(config, 'consensus_rounds', 2),
        'observable_range': OBSERVABLE_RANGE,
        'units': 'positions in MPE units; the robot divides metres by world_scale_m',
        'action_mapping': {0: 'STAY', 1: 'WORLD_-X', 2: 'WORLD_+X', 3: 'WORLD_-Y', 4: 'WORLD_+Y'},
        'ros2': {
            'odom_topic': '/<robot_id>/odom',
            'cmd_vel_topic': '/<robot_id>/cmd_vel',
            'consensus_topic': '/swarm/consensus',
            'target_rate_hz': 10
        }
    }
    meta_path = output_dir / 'metadata.json'
    meta_path.write_text(json.dumps(metadata, indent=2) + '\n')
    print(f"✅ Exported deployment metadata to: {meta_path}")
    return metadata


def main():
    """Command-line entry point: ``scripts/export_policy.py --experiment DIR [--method M --seed S]``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, help='Path to directory containing mac.th and config.yaml')
    parser.add_argument('--experiment', type=Path, help='Experiment path (e.g. results/comparison)')
    parser.add_argument('--method', type=str, default='consensus')
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--output', type=Path, default=Path('export/go2'))
    parser.add_argument('--format', choices=['onnx', 'torchscript', 'both'], default='both')

    args = parser.parse_args()

    checkpoint_dir = args.checkpoint
    if not checkpoint_dir:
        if not args.experiment:
            parser.error("Specify either --checkpoint or --experiment")
        checkpoint_dir = Path(args.experiment) / 'runs' / args.method / f'seed{args.seed}' / 'checkpoints'

    export_policy(checkpoint_dir, args.output, formats=[args.format])


if __name__ == '__main__':
    main()
