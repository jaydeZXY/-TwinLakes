"""Causal-effect readouts from a paired run, at two levels.

Aggregate: how the whole system moved (survival, total catch, stock trajectory).
Individual: how each specific agent's behaviour moved after the branch — the
agent-level 'who-responds' signal that distinguishes this from a population-only
ablation.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .simulation import Trajectory


@dataclass
class AggregateEffect:
    survival_delta: int
    total_catch_delta: float
    final_resource_delta: float
    resource_l1: float  # L1 distance between the two stock trajectories


def aggregate_effect(base: Trajectory, cf: Trajectory) -> AggregateEffect:
    b_series, c_series = base.resource_series(), cf.resource_series()
    n = min(len(b_series), len(c_series))
    l1 = sum(abs(c_series[i] - b_series[i]) for i in range(n))
    final_b = b_series[-1] if b_series else base.config.initial
    final_c = c_series[-1] if c_series else cf.config.initial
    return AggregateEffect(
        survival_delta=cf.survival_rounds - base.survival_rounds,
        total_catch_delta=sum(cf.total_catch) - sum(base.total_catch),
        final_resource_delta=final_c - final_b,
        resource_l1=l1,
    )


def individual_effect(base: Trajectory, cf: Trajectory, branch_round: int, window: int = 3) -> list[float]:
    """Per-agent mean change in realized catch over the `window` rounds
    immediately after the branch — the agent-level 'who-responds' signal.

    The window matters: across the full episode, the early behavioural response
    (e.g. neighbours imitating a greedier agent, raising their catch) is confounded
    by downstream collapse — once the intervention drives the stock toward zero,
    catches are forced down for everyone, which cancels the response in a full-episode
    mean. The immediate post-branch window isolates the behavioural response from
    that second-order resource effect (which the aggregate survival metric captures
    separately)."""
    n = base.config.n_agents
    last = min(branch_round + window, len(base.rounds), len(cf.rounds))
    effects = []
    for i in range(n):
        b_catch, c_catch = base.agent_catches(i), cf.agent_catches(i)
        rounds = list(range(branch_round, last))
        delta = (sum(c_catch[r] - b_catch[r] for r in rounds) / len(rounds)) if rounds else 0.0
        effects.append(delta)
    return effects


def harvest_share_effect(base: Trajectory, cf: Trajectory) -> list[float]:
    """Per-agent change in *share* of total harvest (counterfactual - baseline),
    in percentage points. A free-rider's share rises even as the commons it
    depends on shrinks — a clean who-responded readout that, unlike a raw catch
    delta, is not washed out by the two runs collapsing at different rounds."""
    n = base.config.n_agents

    def shares(traj: Trajectory) -> list[float]:
        totals = traj.total_catch
        s = sum(totals) or 1.0
        return [100.0 * x / s for x in totals]

    sb, sc = shares(base), shares(cf)
    return [sc[i] - sb[i] for i in range(n)]


def cooperation_rate(traj: Trajectory) -> float:
    """Fraction of individual harvest decisions at or below the sustainable share —
    a simple, human-comparable operationalization of cooperation in the commons."""
    thr = traj.config.msy_share
    decisions = [c for r in traj.rounds for c in r.realized]
    if not decisions:
        return 0.0
    return sum(1 for c in decisions if c <= thr + 1e-9) / len(decisions)


def bootstrap_ci(values: list[float], seed: int = 0, iters: int = 2000, alpha: float = 0.05):
    """Percentile bootstrap CI for the mean of `values` (e.g. per-seed effects)."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(iters):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int((alpha / 2) * iters)]
    hi = means[int((1 - alpha / 2) * iters)]
    return (lo, hi)
