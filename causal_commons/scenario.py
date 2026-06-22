"""A Scenario is the full set of run conditions. A baseline scenario is constant
over the episode; a counterfactual scenario applies a single perturbation from
its `branch_round` onward. Before the branch, baseline and counterfactual are
identical by construction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from .personas import Persona


@dataclass
class Scenario:
    base_communication: bool
    base_personas: list[Persona]
    branch_round: Optional[int] = None
    perturb: Optional[Callable[[bool, list[Persona]], tuple[bool, list[Persona]]]] = None

    def _active(self, t: int) -> bool:
        return (
            self.perturb is not None
            and self.branch_round is not None
            and t >= self.branch_round
        )

    def _resolve(self, t: int):
        communication = self.base_communication
        personas = list(self.base_personas)
        if self._active(t):
            communication, personas = self.perturb(communication, personas)
        return communication, personas

    def communication(self, t: int) -> bool:
        return self._resolve(t)[0]

    def personas(self, t: int) -> list[Persona]:
        return self._resolve(t)[1]
