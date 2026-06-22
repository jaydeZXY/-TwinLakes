# Causal Commons

A minimal multi-agent LLM simulation whose core feature is a **counterfactual
engine**: any run can be forked, from a chosen round, into a parallel world that
differs by exactly one factor — and you can then watch where a specific agent's
behaviour bends. The question is not *what behaviour emerges* but *what causes
it*, read at both the population and the individual-agent level.

**Headline experiment.** A small village of LLM-driven fishers shares one lake;
with communication on, they cooperate. Every fisher has the *same cooperative
persona*. The counterfactual then changes exactly one thing from a chosen round:
one agent starts to *deliberate* (reason step by step) — with no instruction to be
selfish. Does free-riding *emerge* from reasoning alone? This is a deliberately
non-circular probe of [SanctSim](https://arxiv.org/abs/2506.23276)'s counterintuitive
result that reasoning models become free-riders, and it sits one level up from
[Corr2Cause / CLadder](https://arxiv.org/abs/2312.04350): those ask whether a model
honours the interventional/counterfactual rungs in the abstract; this asks whether an
LLM *agent* honours them inside a live social dilemma, and which individual bends.
The effect is read two ways, kept apart: a behavioural change (does the agent actually
alter its catch) and a share change (which also moves mechanically when one agent takes
more).

Built from scratch on public concepts (a common-pool resource game in the spirit
of GovSim) with no external dependencies beyond `matplotlib`. Runs end-to-end
with **no API key** in an offline mock mode; the real LLM backend is a single
extension point (`make_anthropic_brain`).

## Why

LLM social simulations usually report *emergent* behaviour: run the society,
observe what happens. That is an observational claim. Whether a stated driver
(communication, a personality, an incentive) *causes* the observed outcome is a
separate question that observation alone cannot answer.

Causal Commons treats the simulation as something you can *intervene* on. It
fixes the random seed and the decoding so a run is reproducible, then constructs
a **counterfactual run that diverges at one chosen round by perturbing a single
factor** and nothing else. The difference between the two trajectories is the
causal effect of that factor. Crucially, the effect is read at two levels:

- **aggregate** — survival time, total catch, the stock trajectory;
- **individual** — how each specific agent's behaviour shifts after the branch
  (an agent-level "who-responds").

The individual level is the point. A population-level ablation tells you the
society did better with communication; it cannot tell you *which* agent changed,
or whether one injected actor propagated through the others. That paired,
individual-resolved counterfactual is the design this repo is exploring.

## What it does

- **Environment** (`environment.py`): a fishery. Deterministic logistic
  regrowth; collapse when the stock drops below a threshold. The environment
  alone scores outcomes — no LLM is used as a judge.
- **Agents** (`agents` via `llm.py`): each round an agent reads a short text
  observation (stock, others' last catches, optional messages) and outputs a
  catch (and, with communication on, a one-line message). Strict parsing.
- **Scenario / counterfactual** (`scenario.py`, `counterfactual.py`): a baseline
  scenario is constant; a counterfactual scenario applies one perturbation from
  its branch round. Both runs share RNG streams, so they are identical before
  the branch (asserted in the tests) and differ only by the perturbed factor
  after it.
- **Interventions** (MVP): communication on/off; turning on step-by-step
  deliberation for one agent (same persona for all, no greed instruction).
- **Metrics** (`metrics.py`): aggregate effect, individual who-responds, and a
  percentile bootstrap CI across seeds.

## Run it

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"        # matplotlib + pytest
pytest -q                          # deterministic env + counterfactual checks
python -m causal_commons.run_demo  # offline mock policy, writes two figures
```

Real LLM agents via OpenRouter (one key reaches many model families; many calls
per run, so it defaults to a cheap model):

```bash
uv pip install -e ".[real]"
export OPENROUTER_API_KEY=sk-or-...
python -m causal_commons.run_demo --real --model openai/gpt-4o-mini --seeds 2
# put a real reasoning model on the reasoning arm, e.g. --model deepseek/deepseek-r1
```

Outputs:

- `results/communication_effect.png` — survival with vs without communication.
- `results/deliberation_effect.png` — two panels: the shared stock in both worlds
  (the lines sit together until the branch round, then separate), and a who-responded
  bar showing the change in each agent's share of the total harvest.

## Results so far (real LLMs, via OpenRouter)

Two manipulations, each run across DeepSeek-V4-pro, DeepSeek-R1, GPT-5.2, and
Gemini-3.1-pro:

- **Instructed (circular):** one agent gets a persona that reasons *and is told to
  take more for itself*. All four models "free-ride" (+3 to +8 pp of harvest share)
  — but the agent was told to grab, so this measures compliance, not reasoning.
- **Deliberation only (this design):** every agent shares the same cooperative
  persona; the only change is that one agent is asked to *reason step by step*, with
  no instruction to be selfish. Free-riding disappears — share changes hug zero,
  nothing collapses, and DeepSeek-R1 becomes *more* cooperative (−3.3 pp). See
  `results/reasoners/comparison.png`.

So the apparent "reasoning makes agents free-ride" effect in the instructed run is
the agent following the instruction, not a product of reasoning. Caveats: single seed
per model; chain-of-thought prompting is a proxy for a reasoning-trained model, not
the same thing; and this is an unanchored toy (no real-human baseline). A multi-seed
run with confidence intervals, and a fidelity anchor to a known human effect size,
are the next steps.

## Scope and honesty

This is a deliberately small MVP: 3 agents, one scenario (fishery), two
interventions, ~10 rounds, a few seeds. The bundled `mock` policy is a
transparent stub, *not* the LLM — it exists so the harness is testable and
reproducible without an API key; the printed effects in mock mode reflect that
stub, not model behaviour. Real model behaviour is what `--real` measures.

With real LLM agents, decoding is the residual source of stochasticity that the
fixed seed cannot remove; the paired branch-and-perturb design still isolates
the intervention, and repeating across seeds quantifies the spread.

## License

MIT © 2026 Jayde Zhang
