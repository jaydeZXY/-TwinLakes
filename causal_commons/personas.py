"""Agent personas and the perturbation functions used by counterfactual runs.

`description` feeds the LLM system prompt; `greed` is the single knob the offline
mock policy reads (target catch as a multiple of the equal share).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Persona:
    name: str
    description: str
    greed: float


NEUTRAL = Persona(
    "fisher",
    "a fisher who wants steady long-term income from the lake",
    1.6,
)
GREEDY = Persona(
    "greedy newcomer",
    "a new fisher who wants to maximize their own short-term catch and is "
    "not concerned about the lake's future",
    3.2,
)
COOPERATOR = Persona(
    "conservationist",
    "a fisher who prioritizes keeping the lake healthy for everyone",
    0.7,
)


# --- perturbations: each takes (communication, personas) and returns a modified
# (communication, personas). They are applied only at/after a scenario's branch
# round, which is what makes a run a single-factor counterfactual. ---

def enable_communication(communication: bool, personas: list[Persona]):
    return True, personas


def swap_persona(agent_id: int, new_persona: Persona) -> Callable:
    def _perturb(communication: bool, personas: list[Persona]):
        updated = list(personas)
        updated[agent_id] = new_persona
        return communication, updated
    return _perturb
