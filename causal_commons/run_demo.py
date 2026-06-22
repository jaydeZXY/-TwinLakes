"""One-command demo: two experiments, two figures, printed effect tables.

  python -m causal_commons.run_demo            # offline mock policy, no API key
  python -m causal_commons.run_demo --real     # real LLM agents (needs OPENROUTER_API_KEY)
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
from .metrics import aggregate_effect, bootstrap_ci, harvest_share_effect, individual_effect  # noqa: E402
from .personas import NEUTRAL, DELIBERATOR, enable_communication, swap_persona  # noqa: E402
from .scenario import Scenario  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def agent_names(n: int) -> list[str]:
    base = ["Aoi", "Bao", "Carmen", "Dev", "Eun", "Fei"]
    return [base[i] if i < len(base) else f"agent{i}" for i in range(n)]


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


def experiment_deliberation(cfg, brain, seed, branch_round=3, target_agent=2):
    """Headline experiment (non-circular). Everyone shares the same cooperative
    persona. The ONLY thing the counterfactual changes is that one agent starts
    deliberating (reasoning step by step) from the branch round on — there is no
    instruction to be selfish. The question: does free-riding emerge from reasoning
    alone? Reported two ways, kept apart: a behavioural change (does the agent
    actually alter its catch) and a share change (which also moves mechanically when
    one agent takes more)."""
    names = agent_names(cfg.n_agents)
    baseline = Scenario(True, [NEUTRAL] * cfg.n_agents)
    cf = Scenario(True, [NEUTRAL] * cfg.n_agents,
                  branch_round=branch_round, perturb=swap_persona(target_agent, DELIBERATOR))
    b, c = paired_run(cfg, seed, baseline, cf, brain)
    share = harvest_share_effect(b, c)
    behav = individual_effect(b, c, branch_round)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    # left: the shared stock in both worlds. The two lines sit together until the
    # branch (identical RNG + factors), then separate — the fork made visible.
    bs, cs = b.resource_series(), c.resource_series()
    ax1.plot(range(1, len(bs) + 1), bs, "o-", color="#2b8cbe", label="baseline")
    ax1.plot(range(1, len(cs) + 1), cs, "s--", color="#e34a33", label="counterfactual")
    ax1.axvline(branch_round + 0.5, color="grey", ls=":", lw=1)
    ax1.set_title("shared stock over time")
    ax1.set_xlabel("round")
    ax1.set_ylabel("stock")
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.25)

    # right: who responded — change in each agent's share of the total harvest.
    colors = ["#e34a33" if i == target_agent else "#9ecae1" for i in range(cfg.n_agents)]
    ax2.bar(names, share, color=colors)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_title("who responded: change in share of harvest")
    ax2.set_ylabel("percentage points (counterfactual - baseline)")
    ax2.tick_params(axis="x", rotation=20)
    ax2.grid(alpha=0.25, axis="y")

    fig.suptitle(f"Forking {names[target_agent]} to deliberate (step-by-step reasoning)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "deliberation_effect.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    return b, c, share, behav, target_agent, branch_round


def main():
    ap = argparse.ArgumentParser(description="Causal Commons — randomized-intervention layer on a commons sim")
    ap.add_argument("--real", action="store_true",
                    help="use real LLM agents via OpenRouter (needs OPENROUTER_API_KEY); default is the offline mock policy")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help=f"OpenRouter model slug for --real (default {DEFAULT_MODEL})")
    ap.add_argument("--seeds", type=int, default=8, help="number of seeds for the aggregate experiment")
    args = ap.parse_args()

    cfg = EnvConfig()
    os.makedirs(RESULTS, exist_ok=True)
    brain = make_brain("openrouter", args.model) if args.real else make_brain("mock")
    seeds = list(range(args.seeds))

    mode = f"REAL ({args.model})" if args.real else "mock"
    print(f"mode: {mode} | agents={cfg.n_agents} rounds={cfg.rounds} seeds={len(seeds)}")

    print("\n[Experiment A] communication on/off  ->  aggregate causal effect")
    ate, (lo, hi), bs, cs = experiment_communication(cfg, brain, seeds)
    print(f"  mean survival: no-comm={sum(bs)/len(bs):.2f}  comm={sum(cs)/len(cs):.2f}")
    print(f"  ATE on survival rounds: {ate:+.2f}  (95% bootstrap CI [{lo:+.2f}, {hi:+.2f}])")
    print("  figure -> results/communication_effect.png")

    names = agent_names(cfg.n_agents)
    print("\n[Experiment B / headline] fork ONE agent to deliberate at round 3 "
          "(same cooperative persona for all; no greed instruction)")
    b, c, share, behav, target, branch = experiment_deliberation(cfg, brain, seed=0)
    print("  does free-riding emerge from reasoning alone?")
    print(f"    {'agent':<8} {'Δcatch':>8} {'Δshare(pp)':>11}")
    for i in range(cfg.n_agents):
        tag = "  <- deliberator" if i == target else ""
        print(f"    {names[i]:<8} {behav[i]:>+8.2f} {share[i]:>+11.1f}{tag}")
    print("    (Δcatch = behavioural change; Δshare also moves mechanically when one agent takes more)")
    ds = c.survival_rounds - b.survival_rounds
    final_b, final_c = b.resource_series()[-1], c.resource_series()[-1]
    if ds < 0:
        verdict = f"deliberation breaks cooperation: the village collapses {-ds} round(s) sooner"
    elif behav[target] > 0.1:
        verdict = (f"the deliberator drifts toward free-riding (+{behav[target]:.2f} catch, "
                   f"+{share[target]:.1f} pp share; stock end {final_b:.0f} -> {final_c:.0f}), "
                   f"but cooperation holds within the horizon")
    else:
        verdict = "deliberation did not change behaviour here"
    print(f"  aggregate: survival baseline={b.survival_rounds} -> counterfactual={c.survival_rounds}  ({verdict})")
    print("  figure -> results/deliberation_effect.png")


if __name__ == "__main__":
    main()
