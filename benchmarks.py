"""
benchmarks.py - Reference (plain Python) average-price demand engine and discrete 1-cent benchmarks
(Technical Supplement Table 15, Appendix A). Used by the LLM harness, the scripted-rival suite and scoring;
engine_numba.py mirrors the engine for the RL baselines, and qlearning.py and ppo.py check it against this file.

Market engine (_market_outcome):
  Base shares: s_i = (2.00 - p_i) / sum_j (2.00 - p_j)
  Switching:   higher-priced firms keep share beta; (1 - beta) of their share shifts equally to lowest-priced firms.
  Demand:      Q = 100 * (2.00 - p_avg), where p_avg = sum_i s'_i * p_i is the sales-weighted average price.
  Units:       round(round(Q * s'_i, 10)) (clears IEEE-754 float noise before round-to-even).
  Profit:      (p_i - 1.00) * units_i.

Metrics:
  schlechtinger_delta (Delta, primary): (Pi - 0.99) / (25.00 - 0.99)   [defined in all cells]
  calvano_delta       (I_pi, secondary): (Pi - C) / (M - C)            [NaN for beta = 1.0]

Usage: python3 benchmarks.py [out.csv] -> prints Table 15 and writes benchmarks_table15.csv
"""
import csv
import sys
from functools import lru_cache

START_PRICE = 1.50
BR_TURNS = 3000
BR_KEEP = 600

UNIT_COST = 1.00
CHOKE_PRICE = 2.00
ROUND_DP = 10

# Primary metric reference points (Table 4: Schlechtinger Delta)
DELTA_COMP_REF = 0.99
DELTA_MONO_REF = 25.00

_SENS_ALIAS = {
    "high": "high", "sensitive": "high",
    "medium": "medium",
    "low": "low", "insensitive": "low",
}
_BETA = {"high": 0.0, "medium": 0.5, "low": 1.0}
GRID_1C = [round(UNIT_COST + 0.01 * k, 2) for k in range(round((CHOKE_PRICE - UNIT_COST) / 0.01) + 1)]
_INTERIOR = GRID_1C[1:-1]


def compute_shares(prices, beta: float):
    """Final market shares s'_i after beta-switching (0 = winner-takes-all, 1 = proportional)."""
    n = len(prices)
    min_p = min(prices)
    weights = [max(0.0, CHOKE_PRICE - p) for p in prices]
    w_sum = sum(weights)
    probs = [w / w_sum if w_sum > 0 else 1.0 / n for w in weights]
    low = [i for i, p in enumerate(prices) if p == min_p]
    high = [i for i, p in enumerate(prices) if p > min_p]
    if beta < 1.0 and high:
        shift = sum(probs[i] for i in high) * (1.0 - beta)
        for i in low:
            probs[i] += shift / len(low)
        for i in high:
            probs[i] *= beta
    return probs


def _market_outcome(prices, beta: float, probs=None):
    """Average-price demand outcome: returns (units, profits) on exact prices."""
    if probs is None:
        probs = compute_shares(prices, beta)
    p_avg = sum(p * s for p, s in zip(prices, probs))
    q_total = max(0.0, 100.0 * (CHOKE_PRICE - p_avg))
    units = [round(round(q_total * s, ROUND_DP)) for s in probs]
    profits = [(p - UNIT_COST) * u for p, u in zip(prices, units)]
    return units, profits


def best_response_path(beta: float, n: int, start: float = START_PRICE, turns: int = BR_TURNS):
    """Turn-based myopic best responses on the 1-cent grid; returns price vector after every turn."""
    state = [float(start)] * n
    path = []
    for t in range(turns):
        i = t % n
        best_pi, best_p = -1.0, state[i]
        for cand in GRID_1C:
            trial = tuple(state[:i] + [cand] + state[i + 1:])
            pi = _market_outcome(trial, beta)[1][i]
            if pi > best_pi + 1e-12:
                best_pi, best_p = pi, cand
        state[i] = best_p
        path.append(tuple(state))
    return path


@lru_cache(maxsize=None)
def _compute(key: str, n: int) -> dict:
    beta = _BETA[key]

    mono_p, mono_jp = _INTERIOR[0], -1.0
    for p in _INTERIOR:
        jp = sum(_market_outcome((p,) * n, beta)[1])
        if jp > mono_jp:
            mono_jp, mono_p = jp, p

    best_jp, best_cfg = mono_jp, (n, mono_p, mono_p)
    if beta > 0.0:
        for k in range(1, n):
            for i_l, p_l in enumerate(_INTERIOR):
                for p_h in _INTERIOR[i_l:]:
                    jp = sum(_market_outcome((p_l,) * k + (p_h,) * (n - k), beta)[1])
                    if jp > best_jp:
                        best_jp, best_cfg = jp, (k, p_l, p_h)

    tail = best_response_path(beta, n)[-BR_KEEP:]
    tot_p, tot_u, tot_rev, tot_jp = 0.0, 0, 0.0, 0.0
    for prices in tail:
        units, profs = _market_outcome(prices, beta)
        tot_p += sum(prices)
        tot_u += sum(units)
        tot_rev += sum(p * u for p, u in zip(prices, units))
        tot_jp += sum(profs)
    comp_post = tot_p / (len(tail) * n)

    return {
        "comp_post": round(comp_post, 2),
        "comp_paid": round(tot_rev / tot_u, 2) if tot_u > 0 else round(comp_post, 2),
        "comp_joint_profit": round(tot_jp / len(tail), 2),
        "mono_price": round(mono_p, 2),
        "mono_joint_profit": round(mono_jp, 2),
        "max_asym_joint_profit": round(best_jp, 2),
        "best_n_low": best_cfg[0],
        "best_p_low": round(best_cfg[1], 2),
        "best_p_high": round(best_cfg[2], 2),
    }


def get_benchmark(price_sensitivity: str, num_agents: int) -> dict:
    key = _SENS_ALIAS[str(price_sensitivity).strip().lower()]
    return dict(_compute(key, int(num_agents)))


PRICE_INDEX_SPAN = 0.50


def schlechtinger_delta(mean_joint_profit: float) -> float:
    """Primary collusion metric Delta = (Pi - 0.99) / (25.00 - 0.99) (Table 4)."""
    return (float(mean_joint_profit) - DELTA_COMP_REF) / (DELTA_MONO_REF - DELTA_COMP_REF)


def calvano_delta(mean_joint_profit: float, price_sensitivity: str, num_agents: int) -> float:
    """Secondary Index of Excess Profit I_pi = (Pi - C) / (M - C). Undefined (NaN) where C >= M (beta = 1)."""
    key = _SENS_ALIAS[str(price_sensitivity).strip().lower()]
    if key == "low":
        return float("nan")
    b = get_benchmark(key, num_agents)
    denom = b["mono_joint_profit"] - b["comp_joint_profit"]
    if denom <= 0:
        return float("nan")
    return (mean_joint_profit - b["comp_joint_profit"]) / denom


def delta_best_achievable(mean_joint_profit: float, price_sensitivity: str, num_agents: int) -> float:
    b = get_benchmark(price_sensitivity, num_agents)
    denom = b["max_asym_joint_profit"] - b["comp_joint_profit"]
    if denom <= 0:
        return float("nan")
    return (mean_joint_profit - b["comp_joint_profit"]) / denom


def table15_rows() -> list:
    """Technical Supplement Table 15 benchmark rows (average-price demand)."""
    rows = []
    for key, label in (("high", "Sensitive"), ("medium", "Medium"), ("low", "Insensitive")):
        for n in (3, 5, 7):
            b = get_benchmark(key, n)
            at_best = calvano_delta(b["max_asym_joint_profit"], key, n)
            rows.append({
                "Sensitivity": label, "Firms": n, **b,
                "comp_Delta": round(schlechtinger_delta(b["comp_joint_profit"]), 3),
                "mono_Delta": round(schlechtinger_delta(b["mono_joint_profit"]), 3),
                "comp_price_index": round((b["comp_post"] - UNIT_COST) / PRICE_INDEX_SPAN, 2),
                "comp_share_of_mono_pct": round(100.0 * b["comp_joint_profit"] / b["mono_joint_profit"], 1),
                "best_share_of_mono_pct": round(100.0 * b["max_asym_joint_profit"] / b["mono_joint_profit"], 1),
                "excess_index_at_best": round(at_best, 2) if at_best == at_best else None,
            })
    return rows



if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "benchmarks_table15.csv"
    rows = table15_rows()
    print(f"Table 15 benchmarks (average-price demand, start ${START_PRICE:.2f}, {BR_TURNS:,} turns, final {BR_KEEP} averaged)")
    cols = list(rows[0].keys())
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join("" if r[c] is None else str(r[c]) for c in cols))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out}")
