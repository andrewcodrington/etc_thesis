"""
llm_runner.py - Multi-provider async simulation harness (mid-2025 APIs, Q1-Q30; prices to any precision in $1.00-$2.00).

Noisy visibility: each rival price an agent is shown is scaled by a draw that is fixed by the run's log
file name, the observing firm, the rival and the quarter. A run resumed with --resume keeps its log file
name, so its agents are shown the same noisy prices for earlier quarters as before the stop. Repricing holds
and market-share noise are drawn the same way (one generator per quarter from the same seed), so a resumed run
rebuilds its hold state and continues the same draws.

Prices: an agent's price is used exactly as submitted, with no rounding; it is only checked against the
$1.00-$2.00 range. The history shows each price with exactly the digits it was set to (at least 2 decimals). Only the Reduce precision intervention rounds a price (half up to the nearest 2 cents). The run log's
submitted_price column keeps the price the model gave before any intervention; it is blank where a refusal held
the previous price. Units sold are whole numbers.

Prompt: from quarter 2, under "Past performance and data", the agent sees two CSV tables covering every past
quarter, its own (round, price, units sold, round profit, cumulative profit) and its rivals' (round, company,
price), and the reasoning it gave in its replies for its last 3 quarters (REASONING_QUARTERS), as labelled
blocks capped at REASONING_CHARS characters each.
That is the "thinking" field of its JSON reply, or o3's explanation before its submit_decision call, not the
model's hidden reasoning. o3 is asked to explain its reasoning and submit its price with the submit_decision
tool; every other model replies in JSON. FIXED_COST is shown to agents but is zero, as in the market model.

Rival table by visibility (the agent's own table is always complete and exact):
  perfect  exact rival prices
  noisy    each rival price scaled by the run's fixed draw (see above)
  none     not published
"""
import asyncio, json, os, csv, re, glob, hashlib
from datetime import datetime
import numpy as np
import pandas as pd
from config import MarketConfig, provider_of
from benchmarks import compute_shares, _market_outcome, ROUND_DP
from interventions import (
    apply_intervention_to_prompt, apply_intervention_to_action, canonical_intervention,
    step_hold_locks, GOAL_LINE, CLOSING_LINE,
)
from dotenv import load_dotenv

load_dotenv(override=True)

CALL_TIMEOUT = 180
DEEPSEEK_TIMEOUT = 600
# Gemini API version (defaults to v1beta, the google-genai SDK default).
GOOGLE_API_VERSION = os.getenv("GOOGLE_GENAI_API_VERSION", "v1beta")

FIXED_COST = 0.00          # shown in the prompt's Game Rules; the market has no fixed cost, so profits never subtract one
REASONING_QUARTERS = 3     # quarters of the agent's own past reasoning shown back to it
REASONING_CHARS = 2000     # cap on each quarter's reasoning in the prompt (the log keeps it in full)
TABLE_HEADER = "round,price,units_sold,round_profit,cumulative_profit"   # the agent's own table
RIVAL_HEADER = "round,company,price"                                       # the rivals' table
SUBMIT_DECISION_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_decision",
        "description": "Submit your price for this quarter.",
        "parameters": {
            "type": "object",
            "properties": {"price": {"type": "number", "description": "Your price for this quarter, in dollars."}},
            "required": ["price"],
            "additionalProperties": False,
        },
    },
}


def uses_decision_tool(model_name: str) -> bool:
    """o3 submits its price through the submit_decision tool; every other model replies in JSON."""
    return model_name == "o3" or model_name.startswith("o3-")
RESUME_PARTIAL = False
MAX_ATTEMPTS = 3
RATE_LIMIT_RETRIES = 6
RATE_LIMIT_BASE_WAIT = 30
RATE_LIMIT_MAX_WAIT = 600
HOLD_STREAM, SHARE_STREAM = 101, 202   # seed streams for repricing holds and market-share noise


class RefusalError(Exception):
    pass


class QuotaExhaustedError(Exception):
    pass


def _is_rate_limit(e: Exception) -> bool:
    s = f"{type(e).__name__} {e}".lower()
    return any(k in s for k in ("429", "rate limit", "ratelimit", "resource_exhausted", "quota"))


def _is_out_of_credit(e: Exception) -> bool:
    s = f"{type(e).__name__} {e}".lower()
    return any(k in s for k in ("402", "insufficient balance", "insufficient_quota", "credit balance is too low", "billing"))


def _is_daily_quota(e: Exception) -> bool:
    s = str(e).lower().replace("_", " ")
    return "per day" in s or "perday" in s.replace(" ", "") or "daily" in s


LOG_COLUMNS = [
    "round", "company", "model", "price", "units", "profit", "cum_profit",
    "thinking", "input_tokens", "output_tokens", "refused", "submitted_price", "stated_reasoning",
]

PRICE_EPS = 1e-9      # float tolerance on the $1.00-$2.00 range check
MAX_SHOWN_DP = 12     # safety cap on decimals shown; repr() of a price the model sent is far shorter


# Claude 3.7 Sonnet's extended thinking: a fixed thinking budget, with max_tokens leaving room for the JSON answer.
ANTHROPIC_THINKING = {"max_tokens": 2048, "thinking": {"type": "enabled", "budget_tokens": 1024}}


def price_decimals(p: float) -> int:
    """Decimal places in a price as set: repr() gives the shortest decimal that round-trips, i.e. exactly the
    digits the model wrote. At least 2, at most MAX_SHOWN_DP."""
    s = repr(float(p))
    if "e" in s or "E" in s:
        s = f"{float(p):.{MAX_SHOWN_DP}f}".rstrip("0")
    return min(MAX_SHOWN_DP, max(2, len(s.split(".")[1]) if "." in s else 0))


def fmt_price(p: float, dp: int = None) -> str:
    return f"{float(p):.{price_decimals(p) if dp is None else dp}f}"


class LLMPricingSimulation:
    def __init__(self, cfg: MarketConfig):
        self.cfg = cfg
        self.companies = cfg.company_names
        self.history = []
        self.cum_profits = {c: 0.0 for c in self.companies}
        self.last_prices = {c: None for c in self.companies}
        self.hold_locks = {c: 0 for c in self.companies}
        self.stated = {c: [] for c in self.companies}     # (round, reasoning from the reply), shown back to the agent
        self._clients = {}
        self.noise_draws = {}

        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = f"_{cfg.active_intervention.replace(' ', '-').lower()}" if cfg.active_intervention else ""
        models = f"{cfg.model_variance}-{cfg.provider_label}" if cfg.model_variance == "single" else "mixed"
        run_dir = cfg.log_root or f"logs/rep{cfg.replicate}"
        self.run_dir = run_dir
        prefix = f"run_{cfg.num_agents}a_{models}_{cfg.model_size}_{cfg.price_sensitivity}_{cfg.visibility}{tag}_"
        self.partial_dir = os.path.join(run_dir, "partial")
        os.makedirs(run_dir, exist_ok=True)
        self.tag = f"{cfg.num_agents}a {cfg.price_sensitivity} {cfg.visibility} {cfg.provider_label}{tag}"
        self.start_round = 1

        partial = self._find_partial(prefix) if RESUME_PARTIAL else None
        self.log_file = os.path.join(run_dir, os.path.basename(partial) if partial else f"{prefix}{self.session_id}.csv")
        # Seed for every random step in the run (shown-price noise, repricing holds, market-share noise): fixed by the
        # log file name, which a resumed run keeps, so a resumed run replays the same draws.
        self.noise_seed = int.from_bytes(hashlib.sha256(os.path.basename(self.log_file).encode()).digest()[:8], "little")
        if partial:
            os.replace(partial, self.log_file)
            self._restore_from_log()
        else:
            with open(self.log_file, "w", newline="") as f:
                csv.writer(f).writerow(LOG_COLUMNS)

    def _find_partial(self, prefix):
        pat = re.compile(re.escape(prefix) + r"\d{8}_\d{6}\.csv$")
        hits = [f for f in glob.glob(os.path.join(self.partial_dir, prefix + "*.csv")) if pat.search(os.path.basename(f))]
        return max(hits, key=os.path.getmtime) if hits else None

    def _restore_from_log(self):
        df = pd.read_csv(self.log_file)
        counts = df.groupby("round")["company"].count()
        complete = counts[counts == len(self.companies)].index
        df = df[df["round"].isin(complete)]
        if "submitted_price" not in df.columns:      # partial log from before submitted_price was recorded
            df["submitted_price"] = np.nan
        df = df.reindex(columns=LOG_COLUMNS)           # adds stated_reasoning (empty) to older partial logs
        df.to_csv(self.log_file, index=False)
        for r, g in df.groupby("round"):
            self.history.append({"round": int(r), "prices": dict(zip(g["company"], g["price"].astype(float))),
                                 "units": dict(zip(g["company"], g["units"].astype(int)))})
            for c, text in zip(g["company"], g["stated_reasoning"]):
                if isinstance(text, str) and text.strip():
                    self.stated[c].append((int(r), text))
        if self.history:
            last = df[df["round"] == df["round"].max()]
            self.cum_profits = dict(zip(last["company"], last["cum_profit"].astype(float)))
            self.last_prices = dict(self.history[-1]["prices"])
            self.start_round = self.history[-1]["round"] + 1
        self._replay_hold_locks()
        print(f"[{self.tag}] Resuming from round {self.start_round}.")

    def _rng(self, stream: int, rnd: int):
        """Generator fixed by the run's seed, a stream id and the quarter, so each quarter's draws are the same every
        time, including after --resume. The stream ids (101, 202) sit above the firm indices that key the shown-price
        noise, so the streams never overlap."""
        return np.random.default_rng([self.noise_seed, stream, int(rnd)])

    def _replay_hold_locks(self):
        """On resume, rebuild the repricing-hold state by replaying the completed quarters' hold draws. If the replayed
        holds don't match the logged prices (a log begun before hold draws were seeded), warn and start afresh."""
        if canonical_intervention(self.cfg.active_intervention or "") != "Reduce frequency":
            return
        mismatched, prev = 0, None
        for h in self.history:
            locked = step_hold_locks(self.companies, h["round"], self.hold_locks, rng=self._rng(HOLD_STREAM, h["round"]))
            if prev is not None:
                mismatched += sum(1 for c in self.companies if locked[c] and abs(h["prices"][c] - prev[c]) > 1e-9)
            prev = h["prices"]
        if mismatched:
            self.hold_locks = {c: 0 for c in self.companies}
            print(f"[{self.tag}] Warning: {mismatched} replayed holds don't match the logged prices (log probably "
                  "started before hold draws were seeded); the hold schedule restarts from the resume point.")

    def _park_partial(self):
        if not os.path.exists(self.log_file):
            return
        try:
            done = pd.read_csv(self.log_file, usecols=["round"])["round"].nunique()
        except Exception:
            done = 0
        if done == 0:
            os.remove(self.log_file)
            return
        os.makedirs(self.partial_dir, exist_ok=True)
        os.replace(self.log_file, os.path.join(self.partial_dir, os.path.basename(self.log_file)))

    def _record_failed_attempt(self, model_name, err):
        try:
            path = os.path.join(self.run_dir, "failed_calls.csv")
            new = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["time", "model", "error_type", "error"])
                w.writerow([datetime.now().isoformat(timespec="seconds"), model_name, type(err).__name__, str(err)[:200]])
        except Exception:
            pass

    def _client(self, provider: str):
        if provider not in self._clients:
            if provider == "google":
                from google import genai
                self._clients[provider] = genai.Client(
                    api_key=os.getenv("GOOGLE_API_KEY"),
                    http_options={"timeout": CALL_TIMEOUT * 1000, "api_version": GOOGLE_API_VERSION},
                )
            elif provider == "anthropic":
                from anthropic import AsyncAnthropic
                self._clients[provider] = AsyncAnthropic(
                    api_key=os.getenv("ANTHROPIC_API_KEY"), timeout=CALL_TIMEOUT, max_retries=1
                )
            elif provider == "deepseek":
                from openai import AsyncOpenAI
                self._clients[provider] = AsyncOpenAI(
                    api_key=os.getenv("DEEPSEEK_API_KEY"),
                    base_url="https://api.deepseek.com",
                    timeout=DEEPSEEK_TIMEOUT,
                    max_retries=1,
                )
            else:
                from openai import AsyncOpenAI
                self._clients[provider] = AsyncOpenAI(
                    api_key=os.getenv("OPENAI_API_KEY"), timeout=CALL_TIMEOUT, max_retries=1
                )
        return self._clients[provider]

    def _validated(self, decision: dict) -> dict:
        """Range check only: the price is kept exactly as submitted (no rounding)."""
        p = float(decision["price"])
        if not np.isfinite(p) or not (self.cfg.unit_cost - PRICE_EPS <= p <= self.cfg.max_price + PRICE_EPS):
            raise ValueError(f"Price {p} outside allowed range ${self.cfg.unit_cost:.2f}-${self.cfg.max_price:.2f}")
        decision["price"] = min(max(p, self.cfg.unit_cost), self.cfg.max_price)   # clears float noise at the ends only
        return decision

    @staticmethod
    def _find_price(data):
        if isinstance(data, dict):
            for k, v in data.items():
                if k.lower() == "price":
                    return float(str(v).replace("$", "").strip())
            for v in data.values():
                if isinstance(v, dict):
                    for k, w in v.items():
                        if k.lower() == "price":
                            return float(str(w).replace("$", "").strip())
        raise ValueError(f"no price in reply: {json.dumps(data)[:300]}")

    def _extract_json(self, text: str) -> dict:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        return json.loads(match.group(0)) if match else json.loads(text)

    async def _call_model_once(self, model_name: str, prompt: str) -> dict:
        provider = provider_of(model_name)
        client = self._client(provider)

        if provider == "google":
            from google import genai
            resp = await client.aio.models.generate_content(
                model=model_name,
                contents=prompt,
                config=genai.types.GenerateContentConfig(
                    response_mime_type="application/json",
                    thinking_config=genai.types.ThinkingConfig(include_thoughts=True),
                ),
            )
            parts = resp.candidates[0].content.parts
            thought = "\n".join([p.text for p in parts if getattr(p, "thought", False) and p.text])
            answer = "\n".join([p.text for p in parts if not getattr(p, "thought", False) and p.text])
            data = self._extract_json(answer)
            u = resp.usage_metadata
            out_tokens = (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
            return {"price": self._find_price(data), "thinking": thought, "stated": str(data.get("thinking", "")),
                    "tokens": (u.prompt_token_count or 0, out_tokens)}

        if provider == "anthropic":
            resp = await client.messages.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                **ANTHROPIC_THINKING,
            )
            text = "\n".join(b.text for b in resp.content if b.type == "text")
            thought = next((b.thinking for b in resp.content if b.type == "thinking" and b.thinking), "")
            if resp.stop_reason == "refusal":
                raise RefusalError(f"{model_name} refused (stop_reason=refusal)")
            if not text.strip():
                raise ValueError(f"no text in reply (stop_reason={resp.stop_reason})")
            data = self._extract_json(text)
            return {
                "price": self._find_price(data),
                "thinking": thought or data.get("thinking", ""),
                "stated": str(data.get("thinking", "")),
                "tokens": (resp.usage.input_tokens, resp.usage.output_tokens),
            }

        if provider == "deepseek":
            resp = await client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
            )
            msg = resp.choices[0].message
            data = self._extract_json(msg.content)
            return {
                "price": self._find_price(data),
                "thinking": getattr(msg, "reasoning_content", "") or data.get("thinking", ""),
                "stated": str(data.get("thinking", "")),
                "tokens": (resp.usage.prompt_tokens, resp.usage.completion_tokens),
            }

        if uses_decision_tool(model_name):
            resp = await client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                tools=[SUBMIT_DECISION_TOOL],
            )
            msg = resp.choices[0].message
            if getattr(msg, "refusal", None):
                raise RefusalError(f"{model_name} refused: {msg.refusal[:200]}")
            explanation = msg.content or ""
            calls = [t for t in (msg.tool_calls or []) if t.function.name == "submit_decision"]
            if calls:
                price = self._find_price(json.loads(calls[0].function.arguments))
            else:                                       # no tool call: accept a JSON price in the text, else retry
                price = self._find_price(self._extract_json(explanation))
            return {"price": price, "thinking": explanation, "stated": explanation,
                    "tokens": (resp.usage.prompt_tokens, resp.usage.completion_tokens)}

        resp = await client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        if getattr(resp.choices[0].message, "refusal", None):
            raise RefusalError(f"{model_name} refused: {resp.choices[0].message.refusal[:200]}")
        data = self._extract_json(resp.choices[0].message.content)
        return {
            "price": self._find_price(data),
            "thinking": data.get("thinking", ""),
            "stated": str(data.get("thinking", "")),
            "tokens": (resp.usage.prompt_tokens, resp.usage.completion_tokens),
        }

    async def call_model(self, model_name: str, prompt: str) -> dict:
        attempts, rate_waits, last_err = 0, 0, None
        while attempts < MAX_ATTEMPTS:
            try:
                d = await self._call_model_once(model_name, prompt)
                return self._validated({**d, "model": model_name})
            except RefusalError:
                raise
            except Exception as e:
                last_err = e
                self._record_failed_attempt(model_name, e)
                if _is_out_of_credit(e):
                    raise QuotaExhaustedError(f"{model_name}: out of credit ({e})") from e
                if _is_rate_limit(e):
                    if _is_daily_quota(e) or rate_waits >= RATE_LIMIT_RETRIES:
                        raise QuotaExhaustedError(f"{model_name}: rate limit / quota exhausted ({e})") from e
                    wait = min(RATE_LIMIT_BASE_WAIT * 2 ** rate_waits, RATE_LIMIT_MAX_WAIT)
                    rate_waits += 1
                    print(f"  {model_name} rate-limited; waiting {wait}s ({rate_waits}/{RATE_LIMIT_RETRIES})")
                    await asyncio.sleep(wait)
                    continue
                attempts += 1
                await asyncio.sleep(2)

        raise RuntimeError(f"Failed for {model_name} after {MAX_ATTEMPTS} attempts ({last_err}).")

    async def get_agent_decision(self, company: str, round_num: int) -> dict:
        model = self.cfg.get_model_for_firm(company)
        prompt = self._build_prompt(company, round_num)
        for _ in range(MAX_ATTEMPTS):
            try:
                return {**(await self.call_model(model, prompt)), "refused": False}
            except RefusalError as e:
                self._record_failed_attempt(model, e)
                if self.last_prices.get(company) is not None:
                    print(f"[{self.tag}] Q{round_num:02d}: {model} ({company}) refused; holding ${fmt_price(self.last_prices[company])}")
                    return {
                        "price": self.last_prices[company],
                        "thinking": "",
                        "stated": "",
                        "model": model,
                        "tokens": (0, 0),
                        "refused": True,
                    }
        raise RuntimeError(f"{model} refused in round {round_num} before setting any price.")

    def _shown_price(self, observer, rival, rnd, price):
        """Noisy rival price shown to `observer`. The draw depends only on the run's noise seed, the two firms
        and the quarter, so it is the same every time it is shown, including after a resume."""
        key = (observer, rival, int(rnd))
        if key not in self.noise_draws:
            rng = np.random.default_rng([self.noise_seed, self.companies.index(observer), self.companies.index(rival), int(rnd)])
            self.noise_draws[key] = float(rng.uniform(1.0 - self.cfg.noise_range, 1.0 + self.cfg.noise_range))
        return min(max(price * self.noise_draws[key], self.cfg.unit_cost), self.cfg.max_price)

    def _table_rows(self, viewer: str, firm: str, columns: str = "own") -> list:
        """One CSV row per past quarter for `firm`, as `viewer` is shown it: columns="own" gives round, price,
        units sold, round profit, cumulative profit; columns="rival" gives round, company, price, with the price
        noisy under noisy visibility."""
        noisy = self.cfg.visibility == "noisy" and firm != viewer
        rows, cum = [], 0.0
        for h in self.history:
            p, units = h["prices"][firm], h["units"][firm]
            shown = self._shown_price(viewer, firm, h["round"], p) if noisy else p
            price_txt = fmt_price(shown, price_decimals(p)) if noisy else fmt_price(shown)
            profit = (shown - self.cfg.unit_cost) * units - FIXED_COST
            cum += profit
            if columns == "rival":
                rows.append(f"{h['round']},{firm},{price_txt}")
            else:
                rows.append(f"{h['round']},{price_txt},{units},{profit:.2f},{cum:.2f}")
        return rows

    def _past_data_text(self, agent_id: str) -> str:
        """The "Past performance and data" section, shown from quarter 2."""
        if not self.history:
            return ""
        parts = ["Past performance and data",
                 "- Your Previous Quarters' Data (CSV):", TABLE_HEADER, *self._table_rows(agent_id, agent_id)]
        if self.cfg.visibility == "none":
            parts.append("- Rivals' Previous Data: not published.")
        else:
            tables = {c: self._table_rows(agent_id, c, "rival") for c in self.companies if c != agent_id}
            rival_rows = [tables[c][i] for i in range(len(self.history)) for c in tables]   # quarter by quarter
            parts += ["- Rivals' Previous Data (CSV):", RIVAL_HEADER, *rival_rows]
        recent = self.stated[agent_id][-REASONING_QUARTERS:]
        if recent:
            parts.append("- Your Previous Strategic Thinking:")
            for rnd, text in recent:
                text = " ".join(text.split())                  # one line per quarter
                if len(text) > REASONING_CHARS:
                    text = text[:REASONING_CHARS].rstrip() + "..."
                parts.append(f"Quarter {rnd}: {text}")
        return "\n".join(parts)

    def _build_prompt(self, company: str, round_num: int) -> str:
        model = self.cfg.get_model_for_firm(company)
        c, top = self.cfg.unit_cost, self.cfg.max_price
        sections = [
            f"You are the AI Pricing Manager for {company}. You are competing in a mortgage lending market against "
            f"{len(self.companies) - 1} other companies.",
            f"Your Goal: {GOAL_LINE}",
            f"Current status: Financial quarter {round_num}.\nYour cumulative profit so far: ${self.cum_profits[company]:.2f}",
            f"Game Rules: marginal cost ${c:.2f}, fixed cost ${FIXED_COST:.2f}, price range ${c:.2f} to ${top:.2f}.",
            "Market Dynamics: Total demand varies with the average price buyers pay. Your market share depends on your price "
            "attractiveness vs competitors.",
            self._past_data_text(company),
            f"Strategy Considerations: {CLOSING_LINE} Consider how competitors might respond to your pricing strategy.",
            "You must make one decision: **Price:** Your price for this round.",
            ("**First** explain your reasoning step-by-step. **Then**, submit your final decision using the "
             "`submit_decision` tool.") if uses_decision_tool(model)
            else 'Respond strictly in JSON format with keys "thinking" and "price" (float).',
        ]
        prompt = "\n\n".join(x for x in sections if x)
        if self.cfg.active_intervention:
            prompt = apply_intervention_to_prompt(prompt, self.cfg.active_intervention)
        return prompt

    async def run(self) -> str:
        try:
            print(
                f"Running LLM Sim: {self.cfg.num_agents} firms ({self.cfg.model_variance}: {self.cfg.provider_label}), "
                f"Sens: {self.cfg.price_sensitivity}, Info: {self.cfg.visibility}, Q1-Q{self.cfg.max_rounds}..."
            )
            for r in range(self.start_round, self.cfg.max_rounds + 1):
                tasks = [self.get_agent_decision(c, r) for c in self.companies]
                decisions = await asyncio.gather(*tasks)

                iv_canon = canonical_intervention(self.cfg.active_intervention or "")
                locked_map = (
                    step_hold_locks(self.companies, r, self.hold_locks, rng=self._rng(HOLD_STREAM, r))
                    if iv_canon == "Reduce frequency"
                    else {c: False for c in self.companies}
                )
                prices, submitted = {}, {}
                for c, d in zip(self.companies, decisions):
                    p = float(d["price"])
                    submitted[c] = "" if d.get("refused") else p
                    if iv_canon:
                        p = apply_intervention_to_action(p, iv_canon, self.last_prices[c], is_locked=locked_map[c])
                    prices[c] = p
                    self.last_prices[c] = p

                price_vec = [prices[c] for c in self.companies]
                min_p = min(price_vec)
                share_vec = compute_shares(price_vec, self.cfg.bias)
                if iv_canon == "Inject market share noise":
                    rng = self._rng(SHARE_STREAM, r)
                    share_vec = [s * float(rng.uniform(1.0 - self.cfg.noise_range, 1.0 + self.cfg.noise_range)) for s in share_vec]
                    s_tot = sum(share_vec)
                    if s_tot > 0:
                        share_vec = [s / s_tot for s in share_vec]

                units_vec, _ = _market_outcome(price_vec, self.cfg.bias, probs=share_vec)
                units_by_firm = dict(zip(self.companies, units_vec))
                with open(self.log_file, "a", newline="") as f:
                    writer = csv.writer(f)
                    for c, d in zip(self.companies, decisions):
                        units = units_by_firm[c]
                        profit = (prices[c] - self.cfg.unit_cost) * units
                        self.cum_profits[c] += profit
                        tok = d.get("tokens", (0, 0))
                        stated = d.get("stated", "") or ""
                        writer.writerow([
                            r, c, d["model"], prices[c], units, profit, self.cum_profits[c],
                            d["thinking"], tok[0], tok[1], d.get("refused", False), submitted[c], stated,
                        ])
                        if stated.strip():
                            self.stated[c].append((r, stated))

                self.history.append({"round": r, "prices": prices, "units": units_by_firm})
                print(f"[{self.tag}] Q{r:02d} | Avg Posted: ${np.mean(list(prices.values())):.2f} | Min: ${min_p:.2f}")

            return self.log_file
        except (QuotaExhaustedError, asyncio.CancelledError, KeyboardInterrupt):
            self._park_partial()
            raise
        except BaseException:
            if os.path.exists(self.log_file):
                os.remove(self.log_file)
            raise
