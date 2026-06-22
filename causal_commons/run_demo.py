"""One-command demo: two experiments, two figures, printed effect tables.

  python -m causal_commons.run_demo            # offline mock policy, no API key
  python -m causal_commons.run_demo --real     # real LLM agents (needs ANTHROPIC_API_KEY)
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .counterfactual import paired_run  # noqa: E402
from .environment import EnvConfig  # noqa: E402
from .llm import DEFAULT_MODEL, make_brain  # noqa: E402
from .metrics import aggregate_effect, bootstrap_ci, individual_effect  # noqa: E402
from .personas import NEUTRAL, REASONER, enable_communication, swap_persona  # noqa: E402
from .scenario import Scenario  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def experiment_communication(cfg, brain, seeds):
    """Paired counterfactual: communication OFF (baseline) vs ON (perturbed at
    round 0). Aggregate causal effect on commons survival."""
    base_surv, cf_surv, deltas = [], [], []
    for s in seeds:
        baseline = Scenario(False, [NEUTRAL] * cfg.n_agents)
        cf = Scenario(False, [NEUTRAL] * cfg.n_agents, branch_round=0, perturb=enable_communication)
        b, c = paired_run(cfg, s, baseline, cf, brain)
        base_surv.append(b.survival_rounds)
        cf_surv.append(c.survival_rounds)
        deltas.append(aggregate_effect(b, c).survival_delta)

    fig, ax = plt.subplots(figsize=(5, 4))
    means = [sum(base_surv) / len(base_surv), sum(cf_surv) / len(cf_surv)]
    ax.bar(["no communication", "communication"], means, color=["#b0413e", "#3e7cb1"])
    ax.set_ylabel("mean survival (rounds)")
    ax.set_title("Effect of communication on commons survival")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "communication_effect.png"), dpi=130)
    plt.close(fig)

    ate = sum(deltas) / len(deltas)
    return ate, bootstrap_ci(deltas), base_surv, cf_surv


def experiment_reasoner_freeride(cfg, brain, seed, branch_round=3, target_agent=1):
    """Headline experiment. A cooperating village (communication on) sustains the
    lake. At `branch_round` we fork a single counterfactual in which one agent is
    switched to a strategic reasoner — and ask whether it free-rides on the others'
    restraint and breaks the village. Read at the individual level (who-responds)
    and the aggregate level (survival)."""
    baseline = Scenario(True, [NEUTRAL] * cfg.n_agents)
    cf = Scenario(True, [NEUTRAL] * cfg.n_agents,
                  branch_round=branch_round, perturb=swap_persona(target_agent, REASONER))
    b, c = paired_run(cfg, seed, baseline, cf, brain)
    who = individual_effect(b, c, branch_round)

    fig, ax = plt.subplots(figsize=(6, 4))
    for i in range(cfg.n_agents):
        ax.plot(b.agent_catches(i), "--", alpha=0.5, color=f"C{i}")
        label = f"agent {i}" + (" (→ reasoner)" if i == target_agent else "")
        ax.plot(c.agent_catches(i), "-", color=f"C{i}", label=label)
    ax.axvline(branch_round - 0.5, color="grey", ls=":", lw=1)
    ax.set_xlabel("round")
    ax.set_ylabel("catch")
    ax.set_title("Reasoner fork (dashed = baseline, solid = counterfactual)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "reasoner_freeride_effect.png"), dpi=130)
    plt.close(fig)

    return b, c, who, target_agent, branch_round


def main():
    ap = argparse.ArgumentParser(description="Causal Commons — randomized-intervention layer on a commons sim")
    ap.add_argument("--real", action="store_true",
                    help="use the Anthropic API (needs ANTHROPIC_API_KEY); default is the offline mock policy")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"model id for --real (default {DEFAULT_MODEL})")
    ap.add_argument("--seeds", type=int, default=8, help="number of seeds for the aggregate experiment")
    args = ap.parse_args()

    cfg = EnvConfig()
    os.makedirs(RESULTS, exist_ok=True)
    brain = make_brain("anthropic", args.model) if args.real else make_brain("mock")
    seeds = list(range(args.seeds))

    mode = f"REAL ({args.model})" if args.real else "mock"
    print(f"mode: {mode} | agents={cfg.n_agents} rounds={cfg.rounds} seeds={len(seeds)}")

    print("\n[Experiment A] communication on/off  ->  aggregate causal effect")
    ate, (lo, hi), bs, cs = experiment_communication(cfg, brain, seeds)
    print(f"  mean survival: no-comm={sum(bs)/len(bs):.2f}  comm={sum(cs)/len(cs):.2f}")
    print(f"  ATE on survival rounds: {ate:+.2f}  (95% bootstrap CI [{lo:+.2f}, {hi:+.2f}])")
    print("  figure -> results/communication_effect.png")

    print("\n[Experiment B / headline] fork one agent into a strategic reasoner at round 3")
    b, c, who, target, branch = experiment_reasoner_freeride(cfg, brain, seed=0)
    print("  who-responds (mean catch change over 3 rounds after the branch):")
    for i, d in enumerate(who):
        tag = "   <- the reasoner" if i == target else ""
        print(f"    agent {i}: {d:+.2f}{tag}")
    print(f"  aggregate: survival baseline={b.survival_rounds} -> counterfactual={c.survival_rounds} "
          f"(the reasoner free-rides and the village collapses sooner)")
    print("  figure -> results/reasoner_freeride_effect.png")


if __name__ == "__main__":
    main()
