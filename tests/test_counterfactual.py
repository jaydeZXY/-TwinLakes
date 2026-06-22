from causal_commons.counterfactual import paired_run
from causal_commons.environment import EnvConfig
from causal_commons.llm import make_brain
from causal_commons.personas import NEUTRAL, DELIBERATOR, swap_persona
from causal_commons.scenario import Scenario


def test_paired_run_prefix_identical_before_branch():
    """The counterfactual must be bit-identical to the baseline before its branch
    round — same RNG streams, same factors. This is what makes the post-branch
    difference attributable to the single perturbed factor."""
    cfg = EnvConfig()
    brain = make_brain("mock")
    branch = 4
    baseline = Scenario(True, [NEUTRAL] * cfg.n_agents)
    cf = Scenario(True, [NEUTRAL] * cfg.n_agents,
                  branch_round=branch, perturb=swap_persona(1, DELIBERATOR))
    b, c = paired_run(cfg, seed=0, baseline_scenario=baseline, cf_scenario=cf, brain=brain)
    common = min(branch, len(b.rounds), len(c.rounds))
    for t in range(common):
        assert b.rounds[t].realized == c.rounds[t].realized


def test_paired_run_diverges_after_branch():
    cfg = EnvConfig()
    brain = make_brain("mock")
    branch = 2
    baseline = Scenario(True, [NEUTRAL] * cfg.n_agents)
    cf = Scenario(True, [NEUTRAL] * cfg.n_agents,
                  branch_round=branch, perturb=swap_persona(1, DELIBERATOR))
    b, c = paired_run(cfg, seed=0, baseline_scenario=baseline, cf_scenario=cf, brain=brain)
    # the perturbed agent should catch strictly more after the branch
    b_after = sum(b.agent_catches(1)[branch:])
    c_after = sum(c.agent_catches(1)[branch:])
    assert c_after > b_after
