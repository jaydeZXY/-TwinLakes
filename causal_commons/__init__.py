"""Causal Commons — a minimal multi-agent LLM commons simulation with a
randomized-intervention layer.

The point is not the game; it is the *method*: run a reproducible baseline, then
a paired counterfactual that perturbs a single factor from a chosen round, and
read the causal effect at both the aggregate and the individual-agent level.
"""

from .environment import EnvConfig
from .scenario import Scenario
from .simulation import run_episode, Trajectory
from .counterfactual import paired_run
from .metrics import aggregate_effect, individual_effect, harvest_share_effect, bootstrap_ci
from .llm import make_brain, DEFAULT_MODEL

__all__ = [
    "EnvConfig", "Scenario", "run_episode", "Trajectory", "paired_run",
    "aggregate_effect", "individual_effect", "harvest_share_effect", "bootstrap_ci",
    "make_brain", "DEFAULT_MODEL",
]
