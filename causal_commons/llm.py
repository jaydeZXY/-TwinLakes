"""Agent 'brains'. A brain maps a context dict to (catch, message).

Two interchangeable implementations behind one signature:
- mock_brain: a transparent, deterministic stub so the whole harness runs and
  produces effects with NO API key. It is not the LLM.
- anthropic_brain: a real LLM agent via the Anthropic Messages API.

Default real model is the cheapest current model because a single experiment
makes many calls (agents x rounds x runs x seeds). Override with --model.
"""
from __future__ import annotations

import re
from typing import Callable

DEFAULT_MODEL = "claude-haiku-4-5"


def make_brain(kind: str = "mock", model: str | None = None) -> Callable[[dict], tuple[float, str]]:
    if kind == "mock":
        return mock_brain
    if kind == "anthropic":
        return make_anthropic_brain(model or DEFAULT_MODEL)
    raise ValueError(f"unknown brain kind: {kind!r}")


def mock_brain(ctx: dict) -> tuple[float, str]:
    """Deterministic stub policy. Target a multiple of the equal share set by the
    persona's greed; when communication is on, observe and partially imitate
    neighbours, then apply a restraint norm. Seeded noise gives non-degenerate
    distributions for the bootstrap."""
    rng = ctx["rng"]
    msy = ctx["msy_share"]            # sustainable yield per agent; the anchor for catch
    greed = ctx["persona"].greed
    base = msy * greed
    # Cooperative types (greed < 2) honour a restraint norm under communication:
    # they coordinate down toward a safe, sub-MSY target, partly imitating neighbours.
    # Free-riders (greed >= 2) ignore the norm and take what their greed dictates —
    # which is exactly the behaviour the reasoner experiment probes.
    cooperative = greed < 2.0
    if ctx["communication"] and ctx["others_last"] and cooperative:
        others_mean = sum(ctx["others_last"]) / len(ctx["others_last"])
        blend = 0.5 * base + 0.5 * others_mean
        target = 0.4 * blend + 0.6 * (0.7 * msy)
    else:
        target = base
    noise = rng.gauss(0.0, max(msy, 1.0) * 0.05)
    catch = max(0.0, min(ctx["resource"], target + noise))
    return catch, f"I plan to take about {catch:.1f}."


def make_anthropic_brain(model: str) -> Callable[[dict], tuple[float, str]]:
    """Real LLM backend (extension point).

    The harness — environment, counterfactual engine, metrics — is backend-agnostic:
    a brain is any callable `ctx -> (catch, message)`. The mock brain above exercises
    the whole pipeline with no API key. This is where a real Anthropic-backed agent
    is wired in.

    Interface to satisfy:
      input  ctx: dict with keys
                  round, resource, capacity, n_agents, agent_id,
                  persona (has .description), equal_share, msy_share,
                  others_last (list[float] | None), communication (bool),
                  incoming_messages (list[str]), rng
      output (catch: float clamped to [0, ctx['resource']], message: str)

    Sketch: build a system prompt from `ctx['persona'].description` + the game
    rules; build a user message from the round, current stock, and others' last
    catches (plus incoming_messages when communication is on); call
    `client.messages.create(model=model, max_tokens=..., system=..., messages=...)`;
    parse the reply with `_parse_catch` / `_parse_msg` (below) or your own parser.
    The prompt design — especially for the `strategic reasoner` persona that drives
    the headline experiment — is the substantive modelling choice and lives here.
    """
    raise NotImplementedError(
        "LLM backend not wired yet. Implement make_anthropic_brain (see its docstring); "
        "the mock backend runs the full pipeline without an API key in the meantime."
    )


def _parse_catch(text: str, resource: float) -> float:
    m = re.search(r"CATCH:\s*([0-9]+(?:\.[0-9]+)?)", text, re.IGNORECASE)
    if not m:
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)", text)  # lenient fallback
    val = float(m.group(1)) if m else 0.0
    return max(0.0, min(resource, val))


def _parse_msg(text: str) -> str:
    m = re.search(r"MSG:\s*(.+)", text, re.IGNORECASE)
    return m.group(1).strip() if m else ""
