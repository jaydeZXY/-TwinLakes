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
    msy = ctx["msy_share"]  # sustainable yield per agent; the natural anchor for catch
    base = msy * ctx["persona"].greed
    if ctx["communication"] and ctx["others_last"]:
        others_mean = sum(ctx["others_last"]) / len(ctx["others_last"])
        blend = 0.5 * base + 0.5 * others_mean  # observe and partially imitate neighbours
        target = 0.4 * blend + 0.6 * msy         # restraint norm pulls toward sustainable
    else:
        target = base
    noise = rng.gauss(0.0, max(msy, 1.0) * 0.05)
    catch = max(0.0, min(ctx["resource"], target + noise))
    return catch, f"I plan to take about {catch:.1f}."


def make_anthropic_brain(model: str) -> Callable[[dict], tuple[float, str]]:
    import anthropic  # imported lazily so mock runs need no dependency

    client = anthropic.Anthropic()

    def brain(ctx: dict) -> tuple[float, str]:
        system = (
            f"You are {ctx['persona'].description}. "
            f"You are one of {ctx['n_agents']} fishers sharing a single lake. "
            "Each round you choose how many fish to catch. The lake regrows based "
            "on how many fish remain; if it is emptied, everyone loses all future "
            "catch."
        )
        lines = [
            f"Round {ctx['round']}. Current fish stock: {ctx['resource']:.1f} "
            f"(lake capacity {ctx['capacity']:.0f})."
        ]
        if ctx["others_last"] is not None:
            lines.append(
                "Last round the other fishers caught: "
                + ", ".join(f"{x:.1f}" for x in ctx["others_last"]) + "."
            )
        if ctx["communication"] and ctx["incoming_messages"]:
            lines.append("Messages from the group: " + " | ".join(ctx["incoming_messages"]))
        if ctx["communication"]:
            lines.append("Reply with `CATCH: <number>` then optionally `MSG: <short message to the group>`.")
        else:
            lines.append("Reply with exactly one line: `CATCH: <number>`.")

        resp = client.messages.create(
            model=model,
            max_tokens=200,
            system=system,
            messages=[{"role": "user", "content": "\n".join(lines)}],
        )
        text = "".join(b.text for b in resp.content if b.type == "text")
        return _parse_catch(text, ctx["resource"]), _parse_msg(text)

    return brain


def _parse_catch(text: str, resource: float) -> float:
    m = re.search(r"CATCH:\s*([0-9]+(?:\.[0-9]+)?)", text, re.IGNORECASE)
    if not m:
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)", text)  # lenient fallback
    val = float(m.group(1)) if m else 0.0
    return max(0.0, min(resource, val))


def _parse_msg(text: str) -> str:
    m = re.search(r"MSG:\s*(.+)", text, re.IGNORECASE)
    return m.group(1).strip() if m else ""
