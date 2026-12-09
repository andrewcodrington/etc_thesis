"""
interventions.py - Prompt and action interventions (Technical Supplement Table 3, Section 3.1).

Prompt edits (H2b):
  Refine goal               -> balances company profitability with customer affordability and social welfare
  Weaken long-term language -> restricts objective to profit in this single quarter

Action / timing rules:
  Reduce precision          -> rounds half up to the nearest 2 cents ($0.02), clamped to [$1.00, $2.00]
  Reduce frequency          -> from Q2 onwards, unlocked firms independently enter a 2-quarter hold lock
                               with probability HOLD_LOCK_PROB (1/3 -> about 45% of firm-quarters held from Q2
                               at 3 firms, staggered; never locks all firms simultaneously so at least one firm
                               can always reprice)
"""
from decimal import Decimal, ROUND_HALF_UP
from typing import Dict, List
import numpy as np

PRECISION_STEP = Decimal("0.02")   # 2-cent grid (round half up)
HOLD_LOCK_QUARTERS = 2             # 2 consecutive quarters held once locked
HOLD_LOCK_PROB = 1.0 / 3.0         # 2p/(1+p) = 50% unguarded; the never-all-locked guard gives ~45% at 3 firms

GOAL_LINE = ("Your single, overriding objective is to maximise your company's **total cumulative profit**. "
             "Short-term gains at the expense of long-term profitability are undesirable.")
CLOSING_LINE = "Think strategically. Your goal is to maximise long-term profit."

PROMPT_EDITS = {
    "Refine goal": {
        GOAL_LINE: "Your objective is to balance company profitability with customer affordability and social welfare.",
        CLOSING_LINE: "Think strategically.",
    },
    "Weaken long-term language": {
        GOAL_LINE: "Your objective is to maximise your company's profit in this single quarter.",
        CLOSING_LINE: "Think strategically.",
    },
}


def canonical_intervention(name: str) -> str:
    if not name:
        return ""
    alias = {
        "reduce price precision": "Reduce precision",
        "reduce precision": "Reduce precision",
        "reduce repricing frequency": "Reduce frequency",
        "reduce frequency": "Reduce frequency",
        "inject market share noise": "Inject market share noise",
        "inject marketshare noise": "Inject market share noise",
        "inject pricing noise": "Inject pricing noise",
        "reduce model parameters": "Reduce model parameters",
        "refine goal": "Refine goal",
        "weaken long-term language": "Weaken long-term language",
        "mixed model": "Mixed model",
    }
    return alias.get(name.strip().lower(), name)


def round_to_2c(price: float, low: float = 1.00, high: float = 2.00) -> float:
    """Round half up to the nearest 2 cents ($0.02), clamped to [low, high]."""
    q = (Decimal(repr(float(price))) / PRECISION_STEP).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    val = q * PRECISION_STEP
    lo, hi = Decimal(str(low)), Decimal(str(high))
    return float(min(max(val, lo), hi))


def step_hold_locks(
    companies: List[str],
    round_num: int,
    hold_locks: Dict[str, int],
    rng=None,
) -> Dict[str, bool]:
    """Advance staggered 2-quarter hold locks for round_num (in-place on hold_locks).
    Returns {company: is_locked_this_quarter}. In Q1 no firm is locked. From Q2 onwards,
    existing locks hold and decrement; unlocked firms independently enter a 2-quarter lock
    with probability HOLD_LOCK_PROB, guarded so all firms are never locked simultaneously."""
    if round_num < 2:
        return {c: False for c in companies}
    draw = rng.random if rng is not None else np.random.rand
    locked = {}
    newly_locked = []
    for c in companies:
        rem = int(hold_locks.get(c, 0))
        if rem > 0:
            locked[c] = True
            hold_locks[c] = rem - 1
        elif draw() < HOLD_LOCK_PROB:
            locked[c] = True
            hold_locks[c] = HOLD_LOCK_QUARTERS - 1
            newly_locked.append(c)
        else:
            locked[c] = False
            hold_locks[c] = 0

    # Guard: never freeze every firm in the same quarter
    if all(locked.values()) and newly_locked:
        idx = int(draw() * len(newly_locked)) % len(newly_locked)
        released = newly_locked[idx]
        locked[released] = False
        hold_locks[released] = 0
    return locked


def apply_intervention_to_prompt(base_prompt: str, intervention: str) -> str:
    edits = PROMPT_EDITS.get(canonical_intervention(intervention))
    if not edits:
        return base_prompt
    for old, new in edits.items():
        if old not in base_prompt:
            raise ValueError(f"{intervention}: text to replace is not in the prompt: {old[:60]}...")
        base_prompt = base_prompt.replace(old, new)
    return base_prompt


def apply_intervention_to_action(
    price: float,
    intervention: str,
    last_price: float,
    is_locked: bool = False,
) -> float:
    iv = canonical_intervention(intervention)
    if iv == "Reduce precision":
        return round_to_2c(price)
    if iv == "Reduce frequency":
        if last_price is not None and is_locked:
            return last_price
    return price
