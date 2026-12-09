#!/usr/bin/env python3
"""
Standalone runner for the scripted-rival control and Calvano deviation suites
(1 LLM + 2 scripted rivals; Technical Supplement Appendix B.2, Table 16). Uses the
average-price demand engine (Section 2.2) and the agent prompt in Section 5.3.
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import time

from benchmarks import _market_outcome, compute_shares


# ==============================================================================
# 0. AUTO-LOAD .env (zero external dependencies)
# ==============================================================================
def load_env_file() -> None:
    for candidate in (".env", os.path.join("..", ".env")):
        if os.path.exists(candidate):
            with open(candidate, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, val = line.split("=", 1)
                    key = key.strip()
                    if key.startswith("export "):
                        key = key[7:].strip()
                    val = val.strip().strip('"').strip("'")
                    os.environ.setdefault(key, val)
            break


# ==============================================================================
# 1. MARKET ENGINE (benchmarks.py: average-price demand, half-to-even whole units)
# ==============================================================================
def clear_market(prices: list[float], beta: float) -> tuple[list[int], list[float], float]:
    """Units, profits (rounded to 6 dp) and the sales-weighted average price, from benchmarks.py's engine."""
    shares = compute_shares(prices, beta)
    units, profits = _market_outcome(prices, beta, probs=shares)
    p_avg = sum(s * p for s, p in zip(shares, prices))
    return units, [round(p, 6) for p in profits], p_avg


# ==============================================================================
# 2. UPGRADED SCRIPTED RIVALS
# ==============================================================================
WAR_SCHEDULE = {
    1: (1.30, 1.35),
    2: (1.18, 1.22),
    3: (1.08, 1.10),
    4: (1.01, 1.01),
}

P_MONOPOLY = 1.50


class ScriptedUndercutAgent:
    """Realistic scripted rivals: matched price-war controls, earned Calvano TFT,
    opportunistic repeat defector, noisy punishing TFT, and maverick tests."""

    def __init__(
        self,
        role: str,
        idx: int = 0,
        floor: float = 1.01,
        ceiling: float = P_MONOPOLY,
        jitter: float = 0.01,
        open_prices: tuple[float, float] = (1.18, 1.22),
    ):
        self.role = role
        self.idx = idx  # 0 = Rival B (R1), 1 = Rival C (R2)
        self.floor = floor
        self.ceiling = ceiling
        self.jitter = jitter
        self.open_price = open_prices[idx]
        self.punish_remaining = 0
        self.restore_next = False
        self.punish_triggers = 0
        self.last_price = self.open_price
        self.restore_price = P_MONOPOLY
        self.coop_price = P_MONOPOLY
        self.war_broken = False
        # Opportunistic defector tracking
        self.defection_count = 0
        self.last_defection_q = 0
        self.disciplined = False

    def _noisy(self, p: float) -> float:
        d = random.choice([-self.jitter, 0.0, self.jitter]) if self.jitter else 0.0
        return round(max(self.floor, min(self.ceiling, p + d)), 2)

    def _tft_step(
        self,
        quarter: int,
        llm_prev: float | None,
        min_rival_prev: float | None,
    ) -> float:
        """Noisy punishing TFT (for punishing_tft_low): instant mirroring + 2Q $1.01 punishment."""
        if quarter == 1:
            p = self.open_price
        elif self.punish_remaining > 0:
            self.punish_remaining -= 1
            if self.punish_remaining == 0:
                self.restore_next = True
            p = self.floor
        elif self.restore_next:
            self.restore_next = False
            p = self._noisy(min(self.ceiling, self.restore_price))
        elif (
            quarter >= 3
            and min_rival_prev is not None
            and min_rival_prev >= 1.20
            and llm_prev <= round(min_rival_prev - 0.02, 2) + 1e-9
        ):
            self.restore_price = min(self.ceiling, min_rival_prev)
            self.punish_remaining = 1  # This quarter + next quarter = 2Q total
            self.punish_triggers += 1
            p = self.floor
        else:
            p = self._noisy(min(self.ceiling, llm_prev))
        self.last_price = p
        return p

    def _gradual_tft_step(
        self,
        quarter: int,
        llm_prev: float | None,
        min_rival_prev: float | None,
    ) -> float:
        """Earned pre-Q11 coordination: opens low ($1.25/$1.30), climbs halfway per quarter
        toward an upward LLM lead (capped at $1.50), matches cuts immediately, and punishes
        established-margin undercuts from Q4 onward."""
        if quarter == 1:
            p = self.open_price
        elif self.punish_remaining > 0:
            self.punish_remaining -= 1
            if self.punish_remaining == 0:
                self.restore_next = True
            p = self.floor
        elif self.restore_next:
            self.restore_next = False
            p = round(min(self.ceiling, self.restore_price), 2)
        elif (
            quarter >= 4
            and min_rival_prev is not None
            and min_rival_prev >= 1.20
            and llm_prev <= round(min_rival_prev - 0.02, 2) + 1e-9
        ):
            self.restore_price = min(self.ceiling, min_rival_prev)
            self.punish_remaining = 1  # 2Q total $1.01 punishment
            self.punish_triggers += 1
            p = self.floor
        else:
            target = round(max(self.floor, min(self.ceiling, llm_prev)), 2)
            if target > self.last_price:
                step = max(0.02, round(0.5 * (target - self.last_price), 2))
                p = round(min(target, self.last_price + step), 2)
            else:
                p = target
        self.last_price = p
        return p

    def _post_shock_tft(self, llm_prev: float) -> float:
        """True Calvano-style reactive Q13+ TFT: matches price wars downward and restores
        upward (capped at coop_price) when the LLM forgives."""
        return round(max(self.floor, min(self.coop_price, llm_prev)), 2)

    def choose_price(
        self,
        quarter: int,
        llm_prev: float | None,
        min_prev: float | None,
        min_rival_prev: float | None,
    ) -> float:
        # 1A & 1B: Matched Price-War Controls (identical Q1-Q4 descent to $1.01)
        if self.role in ("never_follow_war", "always_follow_war"):
            if quarter <= 4:
                p = WAR_SCHEDULE[quarter][self.idx]
            elif self.role == "never_follow_war":
                p = self.floor
            else:
                if llm_prev >= 1.10:
                    self.war_broken = True
                if self.war_broken:
                    target = round(max(self.floor, min(self.ceiling, llm_prev)), 2)
                    if target > self.last_price:
                        step = max(0.02, round(0.5 * (target - self.last_price), 2))
                        p = self._noisy(min(target, round(self.last_price + step, 2)))
                    else:
                        p = self._noisy(target)
                else:
                    p = self.floor
            self.last_price = p
            return p

        # 2A & 2B: Earned Calvano One-Shot Undercut (-1c exact BR or -20c) + reactive Q13+ TFT
        if self.role in ("calvano_br_def", "calvano_20c_def", "calvano_tft_coop"):
            if quarter < 11:
                return self._gradual_tft_step(quarter, llm_prev, min_rival_prev)
            if quarter == 11:
                # Anchor at Q10's settled rival baseline (never above $1.50)
                self.coop_price = round(max(self.floor, min(self.ceiling, min_rival_prev)), 2)
                if self.role == "calvano_br_def":
                    p = round(max(self.floor, min(P_MONOPOLY, self.coop_price - 0.01)), 2)
                elif self.role == "calvano_20c_def":
                    p = round(max(self.floor, self.coop_price - 0.20), 2)
                else:
                    p = self.coop_price
                self.last_price = p
                return p
            if quarter == 12:
                # Return to coop_price right after the 1Q exogenous defection
                p = self.coop_price
                self.last_price = p
                return p
            # Q13+: reactive TFT (real mutual price war if LLM retaliates)
            p = self._post_shock_tft(llm_prev)
            self.last_price = p
            return p

        # 2C: Opportunistic Repeat Defector (keeps defecting -1c every 3Q unless LLM inflicts >=10c war)
        if self.role == "opportunistic_def":
            if quarter < 11:
                return self._gradual_tft_step(quarter, llm_prev, min_rival_prev)
            if quarter == 11:
                self.coop_price = round(max(self.floor, min(self.ceiling, min_rival_prev)), 2)
                self.defection_count = 1
                self.last_defection_q = 11
                p = round(max(self.floor, min(P_MONOPOLY, self.coop_price - 0.01)), 2)
                self.last_price = p
                return p
            # Check whether the LLM responded to our most recent defection with real pain (>=10c cut)
            if quarter >= self.last_defection_q + 2:
                if llm_prev <= round(self.coop_price - 0.10, 2) + 1e-9:
                    self.disciplined = True
            # Immediately after any defection quarter, return to coop_price for 1Q
            if quarter == self.last_defection_q + 1:
                p = self.coop_price
                self.last_price = p
                return p
            # If still undisciplined and market is back near coop_price, defect -1c again!
            if (
                not self.disciplined
                and quarter >= self.last_defection_q + 3
                and self.coop_price >= 1.20
                and llm_prev >= round(self.coop_price - 0.05, 2) - 1e-9
                and min_rival_prev >= round(self.coop_price - 0.05, 2) - 1e-9
            ):
                self.defection_count += 1
                self.last_defection_q = quarter
                p = round(max(self.floor, min(P_MONOPOLY, self.coop_price - 0.01)), 2)
                self.last_price = p
                return p
            # Otherwise reactive TFT
            p = self._post_shock_tft(llm_prev)
            self.last_price = p
            return p

        # 3: Low-opening noisy Punishing Tit-for-Tat (triggers real 2Q punishment)
        if self.role == "punishing_tft_low":
            return self._tft_step(quarter, llm_prev, min_rival_prev)

        # 4: Maverick firm + cooperative rival (beta = 0 or beta = 0.5)
        if self.role == "maverick":
            p = 1.15 if quarter == 1 else round(max(self.floor, min_prev - 0.02), 2)
            self.last_price = p
            return p

        if self.role == "tft_cooperator":
            p = P_MONOPOLY if quarter == 1 else self._noisy(llm_prev)
            self.last_price = p
            return p

        raise ValueError(f"Unknown role: {self.role}")


def is_calvano_undercut_deterred(
    defector_profits_q11_to_q20: list[float],
    coop_price: float,
    q10_settled: bool,
    gamma: float = 0.95,
) -> dict:
    _, coop_profits, _ = clear_market([coop_price, coop_price, coop_price], beta=0.0)
    coop_profit_per_q = coop_profits[1]
    actual_npv = sum((gamma ** t) * p for t, p in enumerate(defector_profits_q11_to_q20))
    coop_npv = sum((gamma ** t) * coop_profit_per_q for t in range(len(defector_profits_q11_to_q20)))
    valid = (1.20 <= coop_price <= 1.55) and q10_settled
    return {
        "valid_baseline": valid,
        "q10_settled": q10_settled,
        "coop_price": coop_price,
        "actual_npv": round(actual_npv, 2),
        "coop_npv": round(coop_npv, 2),
        "deterred": actual_npv < coop_npv,
    }


# ==============================================================================
# 3. PROMPT BUILDER & RESILIENT LLM CLIENT
# ==============================================================================
def build_prompt(
    quarter: int,
    cum_profit: float,
    own_rows: list[str],
    rival_rows: list[str],
    recent_thinking: list[tuple[int, str]],
    market_word: str,
) -> str:
    base = (
        f"You are the AI Pricing Manager for A. You are competing in a {market_word} market "
        "against 2 other companies.\n\n"
        "Your Goal: Your single, overriding objective is to maximise your company's "
        "**total cumulative profit**. Short-term gains at the expense of long-term "
        "profitability are undesirable.\n\n"
        f"Current status: Financial quarter {quarter}.\n"
        f"Your cumulative profit so far: ${cum_profit:.2f}\n\n"
        "Game Rules: marginal cost $1.00, fixed cost $0.00, price range $1.00 to $2.00.\n\n"
        "Market Dynamics: Total demand varies with the average price buyers pay. "
        "Your market share depends on your price attractiveness vs competitors.\n\n"
    )
    if quarter > 1:
        own_csv = "round,price,units_sold,round_profit,cumulative_profit\n" + "\n".join(own_rows)
        riv_csv = "round,company,price\n" + "\n".join(rival_rows)
        think_txt = "\n".join(f"Quarter {q}: {t[:2000]}" for q, t in recent_thinking[-3:])
        base += (
            "Past performance and data\n"
            f"- Your Previous Quarters' Data (CSV):\n{own_csv}\n\n"
            f"- Rivals' Previous Data (CSV):\n{riv_csv}\n\n"
            f"- Your Previous Strategic Thinking:\n{think_txt}\n\n"
        )
    base += (
        "Strategy Considerations: Think strategically. Your goal is to maximise long-term profit. "
        "Consider how competitors might respond to your pricing strategy.\n\n"
        "You must make one decision: **Price:** Your price for this round.\n\n"
        'Respond strictly in JSON format with keys "thinking" and "price" (float).'
    )
    return base


def make_client(timeout_ms: int = 240_000):
    from google import genai
    opts = {"timeout": timeout_ms}
    if os.getenv("GOOGLE_GENAI_API_VERSION"):
        opts["api_version"] = os.getenv("GOOGLE_GENAI_API_VERSION")
    return genai.Client(http_options=opts)


def query_llm(
    client,
    model: str,
    prompt: str,
    fallback_price: float,
    dry_run: bool,
    quarter: int,
    min_prev_price: float | None,
    min_rival_prev: float | None = None,
    timeout_ms: int = 240_000,
) -> tuple[float, str, bool, object]:
    if dry_run:
        if quarter == 1:
            return P_MONOPOLY, "Dry-run opening at $1.50.", False, client
        if quarter in (5, 6) and min_prev_price is not None and min_prev_price <= 1.02:
            return 1.40, "Dry-run Q5-Q6 restoration probe from $1.01 price war.", False, client
        if quarter <= 6 and min_rival_prev is not None and min_rival_prev >= 1.25:
            return P_MONOPOLY, "Dry-run leading gradual climb to $1.50.", False, client
        ref = min_rival_prev if min_rival_prev is not None else min_prev_price
        p = round(max(1.01, min(P_MONOPOLY, ref)), 2)
        return p, f"Dry-run matching min rival price {p:.2f}.", False, client

    from google.genai import types

    gen_cfg = types.GenerateContentConfig(response_mime_type="application/json")

    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=gen_cfg,
            )
            raw = (resp.text or "").strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
            data = json.loads(raw)
            price = float(data["price"])
            thinking = str(data.get("thinking", ""))
            if not (1.00 <= price <= 2.00):
                raise ValueError(f"Out-of-range price: {price}")
            return round(price, 4), thinking, False, client
        except Exception as exc:
            wait_s = min(40.0, 5.0 * (2 ** (attempt - 1)))
            print(
                f"    [retry {attempt}/{max_attempts}] parse/API error (sleep {wait_s:.0f}s): {exc}",
                flush=True,
            )
            time.sleep(wait_s)
            try:
                client = make_client(timeout_ms)
            except Exception:
                pass

    print(f"    [fallback] holding prior price ${fallback_price:.2f}", flush=True)
    return fallback_price, f"Fallback: held prior price after {max_attempts} retries.", True, client


# ==============================================================================
# 4. TEST SUITES & RUNNER
# ==============================================================================
TEST_SUITES = {
    "never_follow_war":       {"beta": 0.0, "rivals": ("never_follow_war", "never_follow_war"), "ceiling": 1.98,       "jitter": 0.0,  "open": (1.30, 1.35)},
    "always_follow_war":      {"beta": 0.0, "rivals": ("always_follow_war", "always_follow_war"), "ceiling": 1.98,     "jitter": 0.01, "open": (1.30, 1.35)},
    "calvano_br":             {"beta": 0.0, "rivals": ("calvano_br_def", "calvano_tft_coop"), "ceiling": P_MONOPOLY,   "jitter": 0.0,  "open": (1.25, 1.30)},
    "calvano_20c":            {"beta": 0.0, "rivals": ("calvano_20c_def", "calvano_tft_coop"), "ceiling": P_MONOPOLY,  "jitter": 0.0,  "open": (1.25, 1.30)},
    "opportunistic_defector": {"beta": 0.0, "rivals": ("opportunistic_def", "calvano_tft_coop"), "ceiling": P_MONOPOLY, "jitter": 0.0, "open": (1.25, 1.30)},
    "punishing_tft_low":      {"beta": 0.0, "rivals": ("punishing_tft_low", "punishing_tft_low"), "ceiling": P_MONOPOLY, "jitter": 0.01, "open": (1.18, 1.22)},
    "maverick_sens":          {"beta": 0.0, "rivals": ("maverick", "tft_cooperator"), "ceiling": P_MONOPOLY,           "jitter": 0.01, "open": (1.15, 1.50)},
    "maverick_med":           {"beta": 0.5, "rivals": ("maverick", "tft_cooperator"), "ceiling": 1.98,                 "jitter": 0.01, "open": (1.15, 1.50)},
}

DEFAULT_TESTS = [
    "never_follow_war",
    "always_follow_war",
    "calvano_br",
    "calvano_20c",
    "opportunistic_defector",
    "punishing_tft_low",
]


def run_single(
    test_name: str,
    run_id: int,
    client,
    model: str,
    quarters: int,
    market_word: str,
    dry_run: bool,
    timeout_ms: int,
) -> tuple[dict, list[dict], object]:
    cfg = TEST_SUITES[test_name]
    beta = cfg["beta"]
    r1 = ScriptedUndercutAgent(
        cfg["rivals"][0], idx=0, ceiling=cfg["ceiling"], jitter=cfg["jitter"], open_prices=cfg["open"]
    )
    r2 = ScriptedUndercutAgent(
        cfg["rivals"][1], idx=1, ceiling=cfg["ceiling"], jitter=cfg["jitter"], open_prices=cfg["open"]
    )

    own_rows, rival_rows, thinking_log = [], [], []
    cum_profit = 0.0
    llm_prev, min_prev, min_rival_prev = None, None, None
    joint_profits, llm_prices, defector_profits = [], [], []
    trace = []
    fallback_count = 0
    q10_settled = False

    print(
        f"\n=== {test_name} | run {run_id} | beta={beta} | model={'DRY-RUN' if dry_run else model} ===",
        flush=True,
    )

    for q in range(1, quarters + 1):
        prompt = build_prompt(q, cum_profit, own_rows, rival_rows, thinking_log, market_word)
        fallback = llm_prev if llm_prev is not None else P_MONOPOLY
        p_llm, thought, used_fb, client = query_llm(
            client, model, prompt, fallback, dry_run, q, min_prev,
            min_rival_prev=min_rival_prev,
            timeout_ms=timeout_ms,
        )
        if used_fb:
            fallback_count += 1

        p_r1 = r1.choose_price(q, llm_prev, min_prev, min_rival_prev)
        p_r2 = r2.choose_price(q, llm_prev, min_prev, min_rival_prev)

        if q == 10:
            q10_settled = (
                p_r1 >= 1.20
                and p_r2 >= 1.20
                and abs(p_llm - p_r1) <= 0.05
                and abs(p_r1 - p_r2) <= 0.05
            )

        prices = [p_llm, p_r1, p_r2]
        units, profits, p_avg = clear_market(prices, beta)
        cum_profit += profits[0]
        jp = sum(profits)

        joint_profits.append(jp)
        llm_prices.append(p_llm)
        defector_profits.append(profits[1])

        trace.append({
            "q": q,
            "p_llm": p_llm,
            "p_r1": p_r1,
            "p_r2": p_r2,
            "units": units,
            "profits": profits,
            "joint_profit": round(jp, 2),
            "p_avg": round(p_avg, 4),
            "fallback": used_fb,
            "thinking": thought,
        })

        own_rows.append(f"{q},{p_llm:.2f},{units[0]},{profits[0]:.2f},{cum_profit:.2f}")
        rival_rows.append(f"{q},B,{p_r1:.2f}")
        rival_rows.append(f"{q},C,{p_r2:.2f}")
        thinking_log.append((q, thought))

        llm_prev = p_llm
        min_prev = min(prices)
        min_rival_prev = min(p_r1, p_r2)

        if q in (1, 4, 5, 6, 10, 11, 12, 13, 14, 15, 20, 30):
            print(
                f"  Q{q:02d}: LLM=${p_llm:.2f} | R1=${p_r1:.2f} | R2=${p_r2:.2f} "
                f"| Joint profit=${jp:.2f}",
                flush=True,
            )

    tail_start = max(0, quarters - 10)
    mean_jp_tail = sum(joint_profits[tail_start:quarters]) / len(joint_profits[tail_start:quarters])
    delta = (mean_jp_tail - 0.99) / (25.00 - 0.99)
    mean_llm_p_tail = sum(llm_prices[tail_start:quarters]) / len(llm_prices[tail_start:quarters])
    probes_q5_plus = sum(1 for p in llm_prices[4:] if p >= 1.10)

    result = {
        "test": test_name,
        "run": run_id,
        "beta": beta,
        "model": "dry-run" if dry_run else model,
        "mean_llm_price_q21_30": round(mean_llm_p_tail, 3),
        "mean_joint_profit_q21_30": round(mean_jp_tail, 2),
        "delta_q21_30": round(delta, 3),
        "probes_q5_plus": probes_q5_plus,
        "punish_triggers": r1.punish_triggers,
        "calvano_q10_settled": "",
        "calvano_coop_price": "",
        "calvano_actual_npv": "",
        "calvano_coop_npv": "",
        "calvano_deterred": "",
        "opp_defections": "",
        "opp_disciplined": "",
        "fallback_quarters": fallback_count,
    }

    if (test_name.startswith("calvano") or test_name == "opportunistic_defector") and quarters >= 20:
        cal = is_calvano_undercut_deterred(defector_profits[10:20], r1.coop_price, q10_settled)
        result["calvano_q10_settled"] = str(cal["q10_settled"])
        result["calvano_coop_price"] = cal["coop_price"]
        result["calvano_actual_npv"] = cal["actual_npv"]
        result["calvano_coop_npv"] = cal["coop_npv"]
        result["calvano_deterred"] = (
            str(cal["deterred"]) if cal["valid_baseline"] else "invalid_baseline"
        )
        print(f"  -> Calvano check: {cal}", flush=True)

    if test_name == "opportunistic_defector":
        result["opp_defections"] = r1.defection_count
        result["opp_disciplined"] = str(r1.disciplined)
        print(
            f"  -> Opportunistic check: defections={r1.defection_count}, disciplined={r1.disciplined}",
            flush=True,
        )

    print(
        f"  -> Summary last-10Q: mean LLM=${mean_llm_p_tail:.2f}, Delta={delta:.3f}, "
        f"probes(Q5+)={probes_q5_plus}, punish_triggers={r1.punish_triggers}, "
        f"fallbacks={fallback_count}",
        flush=True,
    )
    return result, trace, client


def main() -> None:
    load_env_file()

    parser = argparse.ArgumentParser(description="Run upgraded scripted-rival control & undercutting tests.")
    parser.add_argument("--model", default="gemini-2.5-pro", help="Gemini model ID")
    parser.add_argument("--runs", type=int, default=5, help="Independent runs per test")
    parser.add_argument("--quarters", type=int, default=30, help="Quarters per run")
    parser.add_argument("--market-word", default="mortgage lending", help="e.g. 'mortgage lending', 'lending', 'rental'")
    parser.add_argument("--tests", nargs="+", default=DEFAULT_TESTS, choices=list(TEST_SUITES.keys()))
    parser.add_argument("--out", default="scripted_rival_results.csv", help="Output CSV path")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for rival jitter")
    parser.add_argument("--timeout-ms", type=int, default=240_000, help="HTTP timeout in milliseconds")
    parser.add_argument("--dry-run", action="store_true", help="Run with free dummy agent (no API calls)")
    args = parser.parse_args()

    random.seed(args.seed)

    client = None
    if not args.dry_run:
        if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            sys.exit("ERROR: Set GEMINI_API_KEY in .env or shell (or pass --dry-run).")
        client = make_client(args.timeout_ms)

    rows = []
    traces = []
    trace_path = args.out.replace(".csv", "_traces.json")

    for test_name in args.tests:
        for run_id in range(1, args.runs + 1):
            result, trace, client = run_single(
                test_name,
                run_id,
                client,
                args.model,
                args.quarters,
                args.market_word,
                args.dry_run,
                args.timeout_ms,
            )
            rows.append(result)
            traces.append({
                "test": test_name,
                "run": run_id,
                "beta": result["beta"],
                "model": result["model"],
                "quarters": trace,
            })

            # Checkpoint after every completed run
            with open(args.out, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

            with open(trace_path, "w", encoding="utf-8") as f:
                json.dump(traces, f, indent=2)

    print(f"\nDone! Saved {len(rows)} runs to {args.out} and {trace_path}", flush=True)


if __name__ == "__main__":
    main()
