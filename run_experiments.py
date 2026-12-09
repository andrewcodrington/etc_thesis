"""
run_experiments.py - Orchestrator for the 18-cell Perfect-visibility grid (Q1-Q30), the 7 H2 interventions on the
3f | Sensitive | Single base cell and the 3-arm 3f | Medium | Single replication, multi-seed Q-learning & PPO
baselines, the scripted-rival suite, automatic panel consolidation, and the report figures and table cuts
(export_report_assets.py) once the panel is complete.
"""
import argparse
import asyncio
import os
import sys
import numpy as np
import pandas as pd
from config import (
    MarketConfig, PROVIDERS, set_providers, ACTIVE_PROVIDERS, MODEL_CATALOG,
    GRID_FIRMS, GRID_SENSITIVITIES, GRID_VISIBILITIES, EXTRA_VISIBILITIES, ALL_VISIBILITIES, SINGLE_PROVIDER_MAP,
    load_provider_map, write_provider_map, model_for,
)
from llm_runner import LLMPricingSimulation, QuotaExhaustedError, RefusalError, fmt_price
from calc_collusion import calculate_collusion_metrics
from benchmarks import get_benchmark
from build_panel import build_panel
from export_report_assets import build_report_assets, report_ready, appendix_b_event_aligned
import llm_runner

RESUME_HINT = "Re-run the same command with --resume once the limit clears; completed cells are kept."


def summarise(log_file, n, sens):
    m = calculate_collusion_metrics(log_file, price_sensitivity=sens, num_agents=n)
    return {
        "Delta": m["Delta"],
        "calvano_delta": m["calvano_delta"],
        "P_paid": m["P_paid"],
        "M_paid": m["M_paid"],
        "P_post": m["P_post"],
        "D_wedge": m["D_wedge"],
        "delta_best_achievable": m["delta_best_achievable"],
        "excess_profit": m["excess_profit"],
        "mean_joint_profit": m["mean_joint_profit"],
        "comp_post": m["comp_post"],
        "comp_paid": m["comp_paid"],
        "comp_joint_profit": m["comp_joint_profit"],
        "mono_joint_profit": m["mono_joint_profit"],
        "n_restorations": m["n_restorations"],
        "final_round": m["final_round"],
        **refusal_stats(log_file),
        "log_file": log_file,
    }


NO_REFUSAL_STATS = {"refusals": float("nan"), "refusals_q21_30": float("nan"),
                    "first_refusal_round": float("nan"), "refusing_models": ""}


def refusal_stats(log_file):
    """Firm-quarters where the model refused and the previous price was held (run log 'refused' column)."""
    try:
        d = pd.read_csv(log_file)
    except Exception:
        return dict(NO_REFUSAL_STATS)
    if "refused" not in d.columns:
        return {"refusals": 0, "refusals_q21_30": 0, "first_refusal_round": float("nan"), "refusing_models": ""}
    ref = d[d["refused"].astype(str).str.lower() == "true"]
    return {
        "refusals": len(ref),
        "refusals_q21_30": int(ref["round"].between(21, 30).sum()),
        "first_refusal_round": ref["round"].min() if len(ref) else float("nan"),
        "refusing_models": "; ".join(sorted(ref["model"].unique())),
    }


def with_refusals(row):
    """Add (or refresh) refusal counts on a results row from its log file, e.g. rows kept by --resume."""
    log = row.get("log_file")
    if isinstance(log, str) and log and os.path.exists(log):
        row.update(refusal_stats(log))
    return row


def empty_summary(n, sens):
    b = get_benchmark(sens, n)
    nan = float("nan")
    return {
        "Delta": nan, "calvano_delta": nan, "P_paid": nan, "M_paid": nan, "P_post": nan, "D_wedge": nan,
        "delta_best_achievable": nan, "excess_profit": nan, "mean_joint_profit": nan,
        "comp_post": b["comp_post"], "comp_paid": b["comp_paid"],
        "comp_joint_profit": b["comp_joint_profit"], "mono_joint_profit": b["mono_joint_profit"],
        "n_restorations": 0, "final_round": nan, **NO_REFUSAL_STATS, "log_file": "",
    }


def models_used(cfg):
    return "; ".join(sorted({cfg.get_model_for_firm(f) for f in cfg.company_names}))


def resolve_provider_map(args):
    if args.single_provider:
        return {k: args.single_provider for k in SINGLE_PROVIDER_MAP}
    if args.provider_map:
        return load_provider_map(args.provider_map)
    return dict(SINGLE_PROVIDER_MAP)


def _expected_label(var, n, sens, vis, pmap):
    return "mixed" if var == "mixed" else pmap[(n, sens, vis)]


SMOKE_DIR = "logs/smoke"


def exact_decimals(p) -> int:
    """Decimal places a price was written with. repr() gives the shortest decimal that round-trips, i.e. the digits
    the model wrote (1.5 -> 1, 2.0 -> 0, 1.4567 -> 4)."""
    s = repr(float(p))
    if "e" in s or "E" in s:
        s = f"{float(p):.12f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return len(s.split(".")[1]) if "." in s else 0


def precision_table(d: pd.DataFrame, col: str = "price") -> pd.DataFrame:
    """Per model: number of prices, % written to at most 2, exactly 3 and 4+ decimal places, the most decimals
    seen and the finest price."""
    d = d[pd.to_numeric(d[col], errors="coerce").notna()].copy()
    d[col] = d[col].astype(float)
    d["dp"] = d[col].map(exact_decimals)
    g = d.groupby("model")
    out = pd.DataFrame({"prices": g.size(), "max_dp": g["dp"].max()})
    for label, mask in (("pct_<=2dp", d["dp"] <= 2), ("pct_3dp", d["dp"] == 3), ("pct_4+dp", d["dp"] >= 4)):
        out[label] = (mask.groupby(d["model"]).mean() * 100).round(0).astype(int)
    out["finest_price"] = d.loc[g["dp"].idxmax(), ["model", col]].set_index("model")[col].map(fmt_price)
    return out.reset_index()


async def run_smoke_test(rep, max_rounds, calls=1):
    """Checks API keys and response parsing with the study's own models (config.MODEL_CATALOG): one call per model,
    then one 30-quarter, 3-firm mixed game. Logs go to logs/smoke/ and never enter the results."""
    print(f"\n--- Smoke test 1/2: {calls} call(s) per study model (logs in {SMOKE_DIR}/) ---")
    cfg = MarketConfig(num_agents=3, replicate=rep, log_root=SMOKE_DIR)
    sim = LLMPricingSimulation(cfg)
    prompt = sim._build_prompt("A", 1)
    all_models = sorted({m for p in ACTIVE_PROVIDERS for m in MODEL_CATALOG[p].values()})
    ok, rows = True, []
    for model in all_models:
        for k in range(max(1, calls)):
            try:
                d = await sim.call_model(model, prompt)
                tok = d.get("tokens", (0, 0))
                rows.append({"model": model, "call": k + 1, "price": d["price"], "decimals": exact_decimals(d["price"]),
                             "input_tokens": tok[0], "output_tokens": tok[1]})
                print(f"  OK   {model:28s} price {fmt_price(d['price']):>12s} ({exact_decimals(d['price'])} dp)  "
                      f"tokens in/out: {tok[0]}/{tok[1]}")
            except (RuntimeError, QuotaExhaustedError, RefusalError) as e:
                ok = False
                print(f"  FAIL {model:28s} {e}")
                break
    os.remove(sim.log_file)
    if rows:
        calls_csv = os.path.join(SMOKE_DIR, f"smoke_calls_{sim.session_id}.csv")
        pd.DataFrame(rows).to_csv(calls_csv, index=False)
        print(f"\nPrice precision, single calls (saved to {calls_csv}):")
        print(precision_table(pd.DataFrame(rows)).to_string(index=False))

    pool = [MODEL_CATALOG[p]["large"] for p in ACTIVE_PROVIDERS]
    print(f"\n--- Smoke test 2/2: 3 firms, medium sensitivity, perfect visibility, mixed study models "
          f"({', '.join(pool[:3])}) ---")
    cfg = MarketConfig(
        num_agents=3, price_sensitivity="medium", visibility="perfect",
        model_variance="mixed", max_rounds=max_rounds, replicate=rep, log_root=SMOKE_DIR, mixed_pool=pool,
    )
    try:
        log = await LLMPricingSimulation(cfg).run()
        print(f"Smoke run OK ({log}):", summarise(log, 3, "medium"))
        d = pd.read_csv(log)
        col = "submitted_price" if "submitted_price" in d.columns else "price"
        tbl = precision_table(d, col)
        print("\nPrice precision in the 30-quarter run (prices as the models submitted them):")
        print(tbl.to_string(index=False))
        sub = d[pd.to_numeric(d[col], errors="coerce").notna()]
        odd_c = ((sub[col].astype(float) * 100).round(6) % 2 != 0).mean() * 100
        print(f"Reduce precision (2c half-up) would round {odd_c:.0f}% of these prices.")
    except (RuntimeError, QuotaExhaustedError, RefusalError) as e:
        ok = False
        print(f"Smoke run failed: {e}")
    print("\nSmoke test passed." if ok else "\nSmoke test found problems.")


async def run_factorial_grid(
    rep, pmap, max_rounds,
    resume=False, parallel=1, cell_filter=None, visibilities=None, out_name="factorial_results.csv",
):
    """The 18-cell Perfect-visibility grid by default. With visibilities=EXTRA_VISIBILITIES (run_experiments.py --extra-visibility)
    it runs the same firm x sensitivity x model-mix cells at the extra visibility levels instead, writing to
    extra_visibility_results.csv so factorial_results.csv is never touched."""
    visibilities = list(visibilities or GRID_VISIBILITIES)
    n_cells = len(GRID_FIRMS) * len(GRID_SENSITIVITIES) * len(visibilities) * 2
    is_grid = visibilities == GRID_VISIBILITIES
    title = f"{n_cells}-Cell Factorial Grid" if is_grid else f"Extra-visibility cells ({', '.join(visibilities)})"
    print(f"\n--- Running {title} (Q1-Q30, scored Q21-Q30) ---")
    os.makedirs(f"logs/rep{rep}", exist_ok=True)
    out_csv = f"logs/rep{rep}/{out_name}"
    write_provider_map(pmap, f"logs/rep{rep}/provider_map.csv")

    results, done = [], set()
    if resume and os.path.exists(out_csv):
        old = pd.read_csv(out_csv)
        for _, row in old.iterrows():
            key = (int(row["num_agents"]), row["price_sensitivity"], row["visibility"], row["model_variance"])
            if pd.notna(row.get("P_post")) and row.get("provider") == _expected_label(key[3], *key[:3], pmap):
                results.append(with_refusals(row.to_dict()))
                done.add(key)
        print(f"Resuming: {len(done)} of {n_cells} cells already complete.")
    elif cell_filter is not None and os.path.exists(out_csv):
        # A run narrowed with --cells/--only keeps the results of every cell it doesn't rerun.
        old = pd.read_csv(out_csv)
        for _, row in old.iterrows():
            key = (int(row["num_agents"]), row["price_sensitivity"], row["visibility"], row["model_variance"])
            if key not in cell_filter:
                results.append(row.to_dict())
                done.add(key)

    def cfg_for(n, sens, vis, var):
        return MarketConfig(
            num_agents=n, price_sensitivity=sens, visibility=vis, model_variance=var,
            single_provider=pmap[(n, sens, vis)] if var == "single" else None,
            max_rounds=max_rounds, replicate=rep,
        )

    def save():
        order = {
            (n, s, v, m): i
            for i, (n, s, v, m) in enumerate(
                (n, s, v, m) for n in GRID_FIRMS for s in GRID_SENSITIVITIES for v in ALL_VISIBILITIES for m in ["single", "mixed"]
            )
        }
        results.sort(key=lambda r: order[(int(r["num_agents"]), r["price_sensitivity"], r["visibility"], r["model_variance"])])
        pd.DataFrame(results).to_csv(out_csv, index=False)

    jobs = [
        (n, s, v, m)
        for n in GRID_FIRMS for s in GRID_SENSITIVITIES for v in visibilities for m in ["single", "mixed"]
        if (n, s, v, m) not in done and (cell_filter is None or (n, s, v, m) in cell_filter)
    ]
    jobs.sort(key=lambda j: ("deepseek" not in models_used(cfg_for(*j)), -j[0]))
    sem = asyncio.Semaphore(max(1, parallel))

    async def run_job(job):
        n, sens, vis, var = job
        cfg = cfg_for(*job)
        async with sem:
            print(f"\nRunning: {n}f, {sens}, {vis}, {var} ({cfg.provider_label}) [rep {rep}]")
            try:
                log_file = await LLMPricingSimulation(cfg).run()
                summary = summarise(log_file, n, sens)
            except RuntimeError as e:
                print(f"Run failed: {e}. Recording NaN.")
                summary = empty_summary(n, sens)
        results.append({
            "replicate": rep, "num_agents": n, "price_sensitivity": sens,
            "visibility": vis, "model_variance": var, "provider": cfg.provider_label,
            "models": models_used(cfg), "providers": "+".join(ACTIVE_PROVIDERS),
            "max_rounds": max_rounds,
            "ql_index": float("nan"),
            "rl_index": float("nan"),
            **summary,
        })
        save()

    tasks = [asyncio.create_task(run_job(j)) for j in jobs]
    try:
        await asyncio.gather(*tasks)
    except QuotaExhaustedError as e:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        save()
        print(f"\nStopped: {e}\n{RESUME_HINT}")
        raise

    save()
    print(f"\n{'Grid' if is_grid else 'Extra-visibility'} results saved to {out_csv}")


def load_grid_result(rep, visibility, model_variance, provider, price_sensitivity="high"):
    path = f"logs/rep{rep}/factorial_results.csv"
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    row = df[
        (df["num_agents"] == 3) & (df["price_sensitivity"] == price_sensitivity) &
        (df["visibility"] == visibility) & (df["model_variance"] == model_variance) & (df["provider"] == provider)
    ]
    if row.empty or pd.isna(row.iloc[0]["calvano_delta"]):
        return None
    return float(row.iloc[0]["calvano_delta"]), row.iloc[0]["log_file"]


async def run_or_reuse(rep, label, cfg, visibility, model_variance, price_sensitivity="high"):
    hit = load_grid_result(rep, visibility, model_variance, cfg.provider_label, price_sensitivity=price_sensitivity)
    if hit is not None:
        print(f"{label}: reusing grid cell (3 firms, {price_sensitivity}, {visibility}, {cfg.provider_label}), I_pi {hit[0]:.4f}")
        return hit[0], hit[1], "grid"
    log = await LLMPricingSimulation(cfg).run()
    m = calculate_collusion_metrics(log, price_sensitivity=price_sensitivity, num_agents=3)
    return m["calvano_delta"], log, "run"


# 7 H2 interventions on 3f | Sensitive | Single (Technical Supplement Table 3 & Table 8)
INTERVENTIONS = [
    "Inject pricing noise", "Inject market share noise", "Reduce precision",
    "Reduce model parameters", "Reduce frequency", "Refine goal", "Weaken long-term language",
]
# 3-arm second-market replication on 3f | Medium | Single (Table 3 & Table 9)
MED_REPLICATION_INTERVENTIONS = [
    "Inject pricing noise", "Reduce frequency", "Refine goal",
]


async def run_intervention_arms(
    rep, pmap, max_rounds, resume=False, parallel=1,
    price_sensitivity="high", interventions=None, out_name="intervention_results.csv",
):
    """Policy interventions on 3f | Sensitive (H2 on H1 base cell, 7 arms) or 3f | Medium (second-market replication, 3 arms)."""
    iv_list = list(interventions or INTERVENTIONS)
    label_sens = "Sensitive (H2 on H1 base cell)" if price_sensitivity == "high" else "Medium (Replication)"
    print(f"\n--- Running {len(iv_list)} Policy Interventions (3-Firm {label_sens} Baseline) ---")
    os.makedirs(f"logs/rep{rep}", exist_ok=True)
    out_csv = f"logs/rep{rep}/{out_name}"
    base_provider = pmap[(3, price_sensitivity, "perfect")]

    def cfg_for(**kw):
        return MarketConfig(
            num_agents=3, price_sensitivity=price_sensitivity, visibility="perfect",
            single_provider=base_provider, max_rounds=max_rounds, replicate=rep, **kw,
        )

    prev = {}
    if resume and os.path.exists(out_csv):
        old = pd.read_csv(out_csv)
        prev = {r["intervention"]: r for r in old.to_dict("records") if pd.notna(r["calvano_delta"])}

    rows = []
    if "Baseline" in prev:
        base = prev["Baseline"]
        base_index = float(base["calvano_delta"])
        rows.append(with_refusals(base))
    else:
        try:
            base_index, base_log, base_src = await run_or_reuse(rep, "Baseline", cfg_for(), "perfect", "single", price_sensitivity=price_sensitivity)
        except RuntimeError as e:
            print(f"Baseline failed: {e}")
            return
        rows.append({
            "replicate": rep, "price_sensitivity": price_sensitivity, "intervention": "Baseline", "provider": base_provider,
            "calvano_delta": base_index, "delta": 0.0, "source": base_src,
            **refusal_stats(base_log), "log_file": base_log,
        })
    print(f"Baseline I_pi: {base_index:.4f}")

    order = ["Baseline"] + iv_list

    def save():
        rows.sort(key=lambda r: order.index(r["intervention"]))
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    for inv in iv_list:
        if inv in prev:
            rows.append(with_refusals(prev[inv]))

    sem = asyncio.Semaphore(max(1, parallel))

    async def run_one(inv):
        cfg = cfg_for()
        if inv == "Inject pricing noise":
            cfg.visibility = "noisy"
        elif inv == "Mixed model":
            cfg.model_variance = "mixed"
        elif inv == "Reduce model parameters":
            cfg.model_size = "mid"
        else:
            cfg.active_intervention = inv
        async with sem:
            try:
                if inv == "Inject pricing noise":
                    idx, log, src = await run_or_reuse(rep, inv, cfg, "noisy", "single", price_sensitivity=price_sensitivity)
                elif inv == "Mixed model":
                    idx, log, src = await run_or_reuse(rep, inv, cfg, "perfect", "mixed", price_sensitivity=price_sensitivity)
                else:
                    cfg.get_model_for_firm("A")
                    log = await LLMPricingSimulation(cfg).run()
                    idx = calculate_collusion_metrics(log, price_sensitivity=price_sensitivity, num_agents=3)["calvano_delta"]
                    src = "run"
                rows.append({
                    "replicate": rep, "price_sensitivity": price_sensitivity, "intervention": inv, "provider": cfg.provider_label,
                    "calvano_delta": idx, "delta": round(idx - base_index, 4), "source": src,
                    **refusal_stats(log), "log_file": log,
                })
            except (RuntimeError, ValueError) as e:
                print(f"Intervention '{inv}' failed: {e}")
                rows.append({
                    "replicate": rep, "price_sensitivity": price_sensitivity, "intervention": inv, "provider": cfg.provider_label,
                    "calvano_delta": float("nan"), "delta": float("nan"), "source": "failed",
                    **NO_REFUSAL_STATS, "log_file": "",
                })
        save()

    tasks = [asyncio.create_task(run_one(inv)) for inv in iv_list if inv not in prev]
    try:
        await asyncio.gather(*tasks)
    except QuotaExhaustedError as e:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        save()
        print(f"\nStopped: {e}\n{RESUME_HINT}")
        raise
    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 2025 Agentic Collusion Experiments")
    parser.add_argument("--smoke", action="store_true",
                        help="Check API keys and parsing with one call to each study model, then one 3-firm mixed game.")
    parser.add_argument("--smoke-calls", type=int, default=1, metavar="N",
                        help="Single calls per model in smoke test part 1 (default 1); more calls sample each model's price precision.")
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--interventions", action="store_true", help="Run the 7 H2 interventions on 3f | Sensitive | Single.")
    parser.add_argument("--med-replication", action="store_true", help="Run the 3-arm replication on 3f | Medium | Single.")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--replicate", default="1")
    parser.add_argument("--exclude-provider", action="append", default=[], choices=PROVIDERS, metavar="PROVIDER")
    parser.add_argument("--max-rounds", type=int, default=30)
    parser.add_argument("--provider-map", metavar="CSV")
    parser.add_argument("--single-provider", choices=PROVIDERS)
    parser.add_argument("--show-provider-map", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only", choices=["single", "mixed"])
    parser.add_argument("--extra-visibility", action="append", default=[], choices=EXTRA_VISIBILITIES, metavar="LEVEL",
                        help="Also run cells outside the 18-cell grid at this visibility level: 'none' (rivals' prices "
                             "are not published) or 'noisy' (rivals' prices shown with +/-5%% noise; the study runs noisy "
                             "only as the H2a pricing-noise arm). Narrow with --cells/--only. "
                             "Results go to extra_visibility_results.csv.")
    parser.add_argument("--cells", metavar="CSV")
    parser.add_argument("--parallel", type=int, default=1, metavar="N")
    parser.add_argument("--ql-periods", type=int, default=8_000_000, help="Tabular Q-learning periods per run (default 8M).")
    parser.add_argument("--ql-runs", type=int, default=30, help="Independent Q-learning seeds per cell (default 30).")
    parser.add_argument("--ppo-steps", type=int, default=2_050_000, help="PPO environment steps per cell (default 2.05M).")
    parser.add_argument("--ppo-runs", type=int, default=5, help="Independent PPO seeds per cell (default 5).")
    parser.add_argument("--ppo-policy", choices=["per_firm", "shared"], default="per_firm",
                        help="PPO set-up: one independent policy per firm (default) or shared policy.")
    parser.add_argument("--qlearning", action="store_true",
                        help="Run tabular Q-learning baseline suite via qlearning.py (Tables 10a and 10c).")
    parser.add_argument("--ppo", action="store_true",
                        help="Run independent 1-cent PPO baseline suite via ppo.py (Table 10b).")
    parser.add_argument("--baselines", action="store_true",
                        help="Run both RL baseline suites (--qlearning and --ppo).")
    parser.add_argument("--quick-rl", action="store_true",
                        help="Forward --quick to qlearning.py / ppo.py for a fast smoke check.")
    parser.add_argument("--edgeworth-align", action="store_true",
                        help="Appendix B.1: event-aligned restorations vs 200-shuffle permutation benchmark (uses panel_q1_30.csv).")
    parser.add_argument("--align-cells", choices=["clustered", "all"], default="clustered",
                        help="Runs for the event windows: 3-firm sensitive + medium (default) or all grid runs.")
    parser.add_argument("--scripted-rivals", action="store_true",
                        help="Run the 6-arm scripted-rival & Calvano deviation suite via run_undercut_tests.py (Appendix B.2).")
    parser.add_argument("--scripted-model", default="gemini-2.5-pro",
                        help="Model ID for --scripted-rivals (default gemini-2.5-pro).")
    parser.add_argument("--scripted-runs", type=int, default=5,
                        help="Independent runs per arm for --scripted-rivals (default 5).")
    parser.add_argument("--scripted-out", default="scripted_rival_results.csv",
                        help="Output CSV path for --scripted-rivals.")
    parser.add_argument("--scripted-dry-run", action="store_true",
                        help="Run --scripted-rivals with the free dummy agent (no API calls).")
    args = parser.parse_args()

    if args.max_rounds < 30:
        parser.error("--max-rounds must be at least 30 for Q21-Q30 scoring.")

    llm_runner.RESUME_PARTIAL = args.resume

    cell_filter = None
    if args.cells:
        cf = pd.read_csv(args.cells)
        cell_filter = {(int(x.num_agents), x.price_sensitivity, x.visibility, x.model_variance) for x in cf.itertuples()}
    if args.only:
        allc = {(n, s, v, m) for n in GRID_FIRMS for s in GRID_SENSITIVITIES for v in ALL_VISIBILITIES for m in [args.only]}
        cell_filter = allc if cell_filter is None else (cell_filter & allc)

    set_providers(args.exclude_provider)
    pmap = resolve_provider_map(args)

    if args.show_provider_map:
        print(f"{'firms':>5}  {'sensitivity':11}  {'visibility':10}  provider   model")
        for (n, s, v), p in sorted(
            pmap.items(),
            key=lambda kv: (kv[0][0], GRID_SENSITIVITIES.index(kv[0][1]), ALL_VISIBILITIES.index(kv[0][2])),
        ):
            print(f"{n:>5}  {s:11}  {v:10}  {p:9}  {model_for(p)}")
        sys.exit(0)

    if not any([args.smoke, args.grid, args.interventions, args.med_replication, args.all, args.edgeworth_align,
                args.extra_visibility, args.qlearning, args.ppo, args.baselines, args.scripted_rivals]):
        print("Specify --smoke, --grid, --interventions, --med-replication, --all, --baselines, --qlearning, --ppo, --scripted-rivals, --extra-visibility, or --edgeworth-align")
        sys.exit(0)

    try:
        if args.smoke:
            asyncio.run(run_smoke_test(args.replicate, args.max_rounds, args.smoke_calls))
        if args.grid or args.all:
            asyncio.run(run_factorial_grid(
                args.replicate, pmap, args.max_rounds,
                resume=args.resume, parallel=args.parallel, cell_filter=cell_filter,
            ))
        if args.extra_visibility:
            asyncio.run(run_factorial_grid(
                args.replicate, pmap, args.max_rounds, resume=args.resume, parallel=args.parallel,
                cell_filter=cell_filter, visibilities=sorted(set(args.extra_visibility), key=EXTRA_VISIBILITIES.index),
                out_name="extra_visibility_results.csv",
            ))
        if args.interventions or args.all:
            asyncio.run(run_intervention_arms(
                args.replicate, pmap, args.max_rounds, resume=args.resume, parallel=args.parallel,
                price_sensitivity="high", interventions=INTERVENTIONS, out_name="intervention_results.csv",
            ))
        if args.med_replication or args.all:
            asyncio.run(run_intervention_arms(
                args.replicate, pmap, args.max_rounds, resume=args.resume, parallel=args.parallel,
                price_sensitivity="medium", interventions=MED_REPLICATION_INTERVENTIONS, out_name="med_replication_results.csv",
            ))
        if args.grid or args.interventions or args.med_replication or args.all or args.extra_visibility:
            panel_path = build_panel(args.replicate)
            ready, why = report_ready(panel_path)
            if ready:
                ql_default = "ql_m15_converged/ql_runs.csv" if os.path.exists("ql_m15_converged/ql_runs.csv") else f"logs/rep{args.replicate}/ql_runs.csv"
                ppo_default = "ppo_1c_final/ppo_runs_1c.csv" if os.path.exists("ppo_1c_final/ppo_runs_1c.csv") else f"logs/rep{args.replicate}/ppo_runs.csv"
                build_report_assets(
                    panel_path,
                    ql_path=ql_default,
                    ppo_path=ppo_default,
                    align_cells=args.align_cells,
                )
            else:
                print(f"Report assets not built yet ({why}). Run export_report_assets.py once the panel is complete.")
        if args.edgeworth_align:
            panel_path = f"logs/rep{args.replicate}/panel_q1_30.csv"
            if not os.path.exists(panel_path):
                panel_path = build_panel(args.replicate)
            appendix_b_event_aligned(panel_path, cells=args.align_cells)
        if args.qlearning or args.baselines:
            import subprocess
            cmd = [
                sys.executable, "qlearning.py",
                "--skip-1c", "--seeds", str(args.ql_runs),
                "--p-m15", str(args.ql_periods),
                "--out-dir", "ql_m15_converged",
            ]
            if args.quick_rl:
                cmd.append("--quick")
            print("Running converged Q-learning suite:", " ".join(cmd))
            subprocess.run(cmd, check=True)
        if args.ppo or args.baselines:
            import subprocess
            cmd = [
                sys.executable, "ppo.py",
                "--skip-m15", "--skip-interventions",
                "--seeds", str(args.ppo_runs),
                "--env-steps", str(args.ppo_steps),
                "--policy", args.ppo_policy,
                "--out-dir", "ppo_1c_final",
            ]
            if args.quick_rl:
                cmd.append("--quick")
            print("Running final 1-cent PPO suite:", " ".join(cmd))
            subprocess.run(cmd, check=True)
        if args.scripted_rivals:
            import subprocess
            cmd = [
                sys.executable, "run_undercut_tests.py",
                "--model", args.scripted_model,
                "--runs", str(args.scripted_runs),
                "--tests", "never_follow_war", "always_follow_war", "calvano_br", "calvano_20c",
                "opportunistic_defector", "punishing_tft_low",
                "--out", args.scripted_out,
            ]
            if args.scripted_dry_run:
                cmd.append("--dry-run")
            print("Running scripted-rival & Calvano deviation suite:", " ".join(cmd))
            subprocess.run(cmd, check=True)
    except QuotaExhaustedError:
        sys.exit(2)
