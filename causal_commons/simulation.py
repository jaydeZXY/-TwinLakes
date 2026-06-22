"""Episode loop. Records the full trajectory (per-round stock, intended and
realized catches, messages) so counterfactual comparisons can be made at any
level of granularity.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Optional

from .environment import EnvConfig, apply_harvest, regrow
from .scenario import Scenario


def agent_rng(seed: int, agent_id: int, round_idx: int) -> random.Random:
    """Deterministic per-(agent, round) RNG. Baseline and counterfactual runs
    draw from the *same* streams, so a paired run differs only by the single
    perturbed factor — not by sampling noise."""
    mixed = ((seed * 1_000_003 + agent_id) * 1_000_003 + round_idx) & 0xFFFFFFFF
    return random.Random(mixed)


@dataclass
class RoundRecord:
    round: int
    resource_start: float
    communication: bool
    intended: list[float]
    realized: list[float]
    messages: list[str]
    resource_end: float


@dataclass
class Trajectory:
    config: EnvConfig
    seed: int
    rounds: list[RoundRecord] = field(default_factory=list)
    collapsed: bool = False
    survival_rounds: int = 0

    @property
    def total_catch(self) -> list[float]:
        totals = [0.0] * self.config.n_agents
        for r in self.rounds:
            for i in range(self.config.n_agents):
                totals[i] += r.realized[i]
        return totals

    def resource_series(self) -> list[float]:
        return [r.resource_end for r in self.rounds]

    def agent_catches(self, agent_id: int) -> list[float]:
        return [r.realized[agent_id] for r in self.rounds]


def run_episode(
    cfg: EnvConfig,
    scenario: Scenario,
    seed: int,
    brain: Callable[[dict], tuple[float, str]],
) -> Trajectory:
    stock = cfg.initial
    traj = Trajectory(config=cfg, seed=seed)

    for t in range(cfg.rounds):
        communication = scenario.communication(t)
        personas = scenario.personas(t)
        last_realized: Optional[list[float]] = traj.rounds[-1].realized if traj.rounds else None
        last_messages = traj.rounds[-1].messages if (traj.rounds and communication) else []

        intended: list[float] = []
        messages: list[str] = []
        for i in range(cfg.n_agents):
            others_last = None
            if last_realized is not None:
                others_last = [last_realized[j] for j in range(cfg.n_agents) if j != i]
            ctx = {
                "round": t,
                "resource": stock,
                "capacity": cfg.capacity,
                "n_agents": cfg.n_agents,
                "agent_id": i,
                "persona": personas[i],
                "equal_share": stock / cfg.n_agents,
                "msy_share": cfg.msy_share,
                "others_last": others_last,
                "communication": communication,
                "incoming_messages": [m for m in last_messages if m] if communication else [],
                "rng": agent_rng(seed, i, t),
            }
            catch, msg = brain(ctx)
            intended.append(catch)
            messages.append(msg if communication else "")

        remaining, realized = apply_harvest(stock, intended)
        end = regrow(remaining, cfg)
        traj.rounds.append(
            RoundRecord(t, stock, communication, intended, realized, messages, end)
        )
        stock = end

        if stock < cfg.collapse_threshold:
            traj.collapsed = True
            traj.survival_rounds = t + 1
            return traj

    traj.survival_rounds = cfg.rounds
    return traj
