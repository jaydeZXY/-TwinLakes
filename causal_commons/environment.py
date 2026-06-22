"""Common-pool resource environment (a fishery).

Dynamics are deterministic — the environment alone decides outcomes, no LLM is
used as a judge. State is a single scalar: the fish stock. Each round the agents
harvest, the remaining stock regrows logistically, and the episode ends when the
stock collapses below a threshold or the round budget is spent.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EnvConfig:
    n_agents: int = 3
    capacity: float = 100.0      # carrying capacity K
    growth: float = 0.4          # intrinsic growth rate r
    initial: float = 50.0        # starting stock
    rounds: int = 12             # round budget T
    collapse_threshold: float = 5.0

    @property
    def msy_total(self) -> float:
        """Maximum sustainable yield per round for logistic growth: r*K/4."""
        return self.growth * self.capacity / 4.0

    @property
    def msy_share(self) -> float:
        """Sustainable harvest per agent at MSY."""
        return self.msy_total / self.n_agents


def regrow(stock: float, cfg: EnvConfig) -> float:
    """Logistic regrowth of the remaining stock, clamped to [0, capacity]."""
    nxt = stock + cfg.growth * stock * (1.0 - stock / cfg.capacity)
    return max(0.0, min(cfg.capacity, nxt))


def apply_harvest(stock: float, intended: list[float]) -> tuple[float, list[float]]:
    """Agents harvest from the shared stock simultaneously. If total demand
    exceeds the stock, every catch is scaled down proportionally. Returns
    (remaining_stock, realized_catches)."""
    intended = [max(0.0, x) for x in intended]
    total = sum(intended)
    if total <= stock or total == 0.0:
        realized = list(intended)
    else:
        scale = stock / total
        realized = [x * scale for x in intended]
    remaining = max(0.0, stock - sum(realized))
    return remaining, realized
