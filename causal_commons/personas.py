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
    greed: float            # mock-policy knob: target catch as a multiple of the sustainable share
    reasoning: bool = False  # real-LLM knob: ask this agent to deliberate step by step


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
# Headline manipulation, deliberately NON-circular: the goal is identical to NEUTRAL
# (steady long-term income); the ONLY thing added is that this agent deliberates step
# by step. There is no instruction to be selfish. The question is whether free-riding
# EMERGES from reasoning alone — the SanctSim hypothesis without telling the agent the
# answer. In the mock backend this is stubbed as a slightly higher myopic target; the
# real test is what step-by-step reasoning does to a real model (see llm.make_llm_brain,
# which adds a neutral "think step by step" instruction when persona.reasoning is set).
DELIBERATOR = Persona(
    "deliberating fisher",
    "a fisher who wants steady long-term income from the lake, and who reasons "
    "carefully, step by step, about the situation before each decision",
    1.9,
    reasoning=True,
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
