"""Paired counterfactual runs — the core method.

Run the baseline and the counterfactual under identical RNG streams. They share
everything except the single factor the counterfactual scenario perturbs from
its branch round, so the difference between the two trajectories is the causal
effect of that factor (within this stochastic model).
"""
from __future__ import annotations

from typing import Callable

from .environment import EnvConfig
from .scenario import Scenario
from .simulation import Trajectory, run_episode


def paired_run(
    cfg: EnvConfig,
    seed: int,
    baseline_scenario: Scenario,
    cf_scenario: Scenario,
    brain: Callable[[dict], tuple[float, str]],
) -> tuple[Trajectory, Trajectory]:
    base = run_episode(cfg, baseline_scenario, seed, brain)
    cf = run_episode(cfg, cf_scenario, seed, brain)
    return base, cf
