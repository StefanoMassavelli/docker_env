"""Author configuration: ``config/default.yaml`` plus a few command-line flags."""
import argparse
import yaml

class Config:
    """All hyperparameters of a run as attributes.

    Values come from ``config/default.yaml`` (relative to the working
    directory), then selected command-line flags override them. Coach methods
    enlarge the batch by ``8 / centralized_every``.
    """
    def __init__(self):
        """Load default.yaml, set every key as an attribute, then parse flags."""
        with open("config/default.yaml", 'r') as f:
            config = yaml.safe_load(f)
        for key, value in config.items():
            setattr(self, key, value)
        self.has_coach = False
        self.init_args()

    def init_args(self):
        """Apply command-line flags (method, seed, VI weight, consensus settings, ...)."""
        parser = argparse.ArgumentParser()
        parser.add_argument('--method')
        parser.add_argument('--centralized_every', type=int)
        parser.add_argument('--seed', type=int)
        parser.add_argument('--vi_lambda', type=float, default=0.001)
        parser.add_argument('--agent_hidden_dim', type=int, default=128)
        parser.add_argument('--env_name', type=str, default="mpe84")
        parser.add_argument('--comm_range', type=float, default=0.5)
        parser.add_argument('--consensus_rounds', type=int, default=2)
        parser.add_argument('--consensus_hidden_dim', type=int, default=32)

        args = parser.parse_args()
        if args.method:
            self.method = args.method
        if args.centralized_every:
            self.centralized_every = args.centralized_every
        if args.seed:
            self.seed = args.seed
        self.vi_lambda = args.vi_lambda
        self.env_name = args.env_name
        self.agent_hidden_dim = args.agent_hidden_dim
        self.comm_range = args.comm_range
        self.consensus_rounds = args.consensus_rounds
        self.consensus_hidden_dim = args.consensus_hidden_dim
        if "coach" in self.method:
            self.batch_size = int(self.batch_size * 8 / self.centralized_every)
        self.has_coach = "coach" in self.method
        self.has_consensus = "consensus" in self.method

    def pprint(self):
        """Print every setting as an aligned table."""
        print("="*80)
        for k, v in self.__dict__.items():
            print(f"{str(k):20s}: {str(v):20s}")
        print("="*80)
