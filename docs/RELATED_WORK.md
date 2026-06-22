# Competitive landscape — multi-agent LLM social simulation & causal evaluation

Columns are chosen by Causal Commons's thesis: single-factor *paired* counterfactual
(branch + change one thing + hold everything else, incl. RNG), individual-level causal
readout (who-responds), and a fidelity anchor to real human behaviour. "None" here means
"that column is not what the system is for", not "the system is bad".

> AARU and Sync: searched, not found as named systems/papers — left out rather than
> fabricated. Provide a source and they get added with justified cells.

| System | What it is | ① single-factor paired counterfactual | ② individual-level causal readout | ③ fidelity anchor to real humans | ④ scale |
|---|---|---|---|---|---|
| Generative Agents (Stanford, Smallville) | believable emergent social behaviour | None | None | Partial (human believability ratings = plausibility, not causal-effect fidelity) | small (25) |
| Concordia (DeepMind) | toolkit/substrate for generative ABM (GM as judge) | None (it's the substrate, not the experiment) | None | None | flexible |
| Sotopia | evaluation of social intelligence (goal attainment, believability) | None | None | Partial (human goal-completion baselines) | pair (2) |
| AgentSociety / OASIS / GenSim ("artificial societies") | large-scale emergence, macro phenomena (polarization, diffusion) | None | None | Partial (matched to aggregate stylized facts) | huge (1e4–1e6) |
| GovSim | commons sustainability of LLM societies | Partial (one comm on/off ablation, cross-condition, not a shared-prefix fork) | None (aggregate survival; observational attribution) | Partial (commons economics; no human effect size) | small |
| SanctSim (Jin) | public goods + costly sanctioning; reasoning models free-ride | Partial (cross-model / institution-condition comparison) | None (model-level cooperation rate) | Partial (adapts a behavioural-economics game) | small |
| MoralSim | ethics-vs-payoff moral dilemmas | Partial (factorial moral framings, cross-condition) | None (model-level morality score) | Partial (canonical game-theoretic settings) | small |
| CLadder / Corr2Cause (Jin) | does an LLM do formal causal reasoning (Pearl's rungs) | different layer (asks interventional/counterfactual Qs at the token level) | different layer | N/A (oracle formal ground truth; strong validity, not human behaviour) | single-model QA |
| **Causal Commons (this)** | causal effect of one factor in a multi-agent commons, at the individual level | **Yes** (branch at round t*, flip one factor, shared RNG -> bit-identical prefix, tested) | **Yes** (behavioural Δcatch separated from mechanical share) | **None (honest gap)** | tiny (3, ~1 week) |

## Why the None's (the substantive part)

**"Artificial societies" (AgentSociety class) — why None on ① and ②.** Their whole design is
optimized for scale and macro-emergence, validated by *matching aggregate stylized facts*.
That fails causal attribution two ways: (①) their "interventions" are cross-run observational
comparisons that move many things at once — not a fork that holds everything (including
randomness) identical except one factor; (②) they read population/macro quantities, never
"which specific individual changed because of this, and by how much". 1e6 agents is impressive
on scale and None on causal attribution — it simply isn't what they measure.

**GovSim/SanctSim/MoralSim — why Partial not Yes.** They do manipulate factors (communication,
moral frame, institutions), so not None. But the comparisons are cross-condition/observational,
with no same-seed shared-prefix fork, and attribution stays correlational (GovSim's belief→survival
is OLS) or at the model-level aggregate (cooperation/morality rates) — never individual who-responds.

**Causal Commons's own None — ③.** No real-human anchor; pure in-silico, hand-tuned parameters.
The irony for a "causal fidelity" pitch. Closing it (match a known human effect size — Ostrom commons,
public-goods experiments with communication/sanctioning) is the upgrade from "door" to "research
Jin would discuss". Scale (④) is also tiny — but scale isn't the claim; clean causal attribution is.

## One-line positioning
No existing system combines a clean single-factor *paired* counterfactual with individual-level
causal attribution: the big social sims are None on ①②, the causal benchmarks (CLadder) live one
layer down. That empty cell is where Causal Commons sits. Honest weaknesses: ③ fidelity anchor and
④ scale.

Sources: AgentSociety arxiv 2502.08691 · Concordia 2312.03664 · Sotopia 2310.11667 ·
GovSim 2404.16698 · SanctSim 2506.23276 · MoralSim 2505.19212 · CLadder 2312.04350 ·
Corr2Cause 2306.05836 · GenSim 2410.04360
