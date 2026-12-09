"""
build_panel.py - Consolidates run logs from logs/rep<N>/ into panel_q1_30.csv, or combines
multiple replicates (--replicates 1 2 3 4 5) into logs/panel_q1_30_all_reps.csv.

Supports the Technical Supplement 18-cell x 5-replicate design (H1 baseline = 3f | Sensitive | Single,
7 H2 interventions, 3-arm 3f | Medium replication) as well as earlier 36-cell / 3f-Medium-baseline layouts.

Usage:
  python3 build_panel.py --replicate 1
  python3 build_panel.py --replicates 1 2 3 4 5
"""
import argparse
import glob
import os
import pandas as pd

MAX_ROUNDS = 30

SENS_MAP = {"high": ("Sensitive", 0.0), "medium": ("Medium", 0.5), "low": ("Insensitive", 1.0)}
VIS_LABELS = {"perfect": "Perfect", "noisy": "Noisy", "none": "None (rivals hidden)"}
GRID_KINDS = ("grid", "baseline", "extra_visibility")
IV_LABELS = {
    "Refine goal": "refine_goal",
    "Weaken long-term language": "weaken_longterm_language",
    "Reduce precision": "reduce_precision",
    "Reduce price precision": "reduce_precision",
    "Reduce frequency": "reduce_frequency",
    "Reduce repricing frequency": "reduce_frequency",
    "Inject market share noise": "inject_marketshare_noise",
    "Inject marketshare noise": "inject_marketshare_noise",
    "Reduce model parameters": "reduce_model_params",
    "Inject pricing noise": "inject_pricing_noise",
    "Mixed model": "mixed_model",
}


def refused_flags(rdf: pd.DataFrame) -> pd.Series:
    if "refused" not in rdf.columns:
        return pd.Series(False, index=rdf.index)
    return rdf["refused"].astype(str).str.strip().str.lower() == "true"


def _base(path) -> str:
    s = "" if pd.isna(path) else str(path).strip()
    return os.path.basename(s) if s else ""


def _collect(run_dir: str) -> dict:
    fr_path = os.path.join(run_dir, "factorial_results.csv")
    iv_path = os.path.join(run_dir, "intervention_results.csv")
    mr_path = os.path.join(run_dir, "med_replication_results.csv")
    ev_path = os.path.join(run_dir, "extra_visibility_results.csv")
    if not any(os.path.exists(p) for p in (fr_path, iv_path, mr_path, ev_path)):
        raise FileNotFoundError(f"No results CSVs found in {run_dir}")

    refs, problems = {}, []
    for path, extra in ((fr_path, False), (ev_path, True)):
        if not os.path.exists(path):
            continue
        name = os.path.basename(path)
        fr = pd.read_csv(path)
        cells = fr[["num_agents", "price_sensitivity", "visibility", "model_variance"]].astype(str).agg(" | ".join, axis=1)
        dup = sorted(set(cells[cells.duplicated(keep=False)]))
        if dup:
            problems.append(f"{name} lists these cells more than once: " + "; ".join(dup))
        for _, r in fr.iterrows():
            n, sens, vis, var = int(r["num_agents"]), r["price_sensitivity"], r["visibility"], r["model_variance"]
            b = _base(r.get("log_file"))
            if not b:
                print(f"  skipped (run failed, no log): {n}f {sens} {vis} {var}")
                continue
            is_base = (n, sens, vis, var) == (3, "high", "perfect", "single")
            kind = "extra_visibility" if extra else ("baseline" if is_base else "grid")
            refs[b] = {"firms": n, "sens": sens, "vis": vis, "mix": var, "intervention": kind, "is_grid_cell": not extra}

    for path, default_sens, prefix in ((iv_path, "high", ""), (mr_path, "medium", "med_")):
        if not os.path.exists(path):
            continue
        iv = pd.read_csv(path)
        dup = sorted(set(iv["intervention"][iv["intervention"].duplicated(keep=False)]))
        if dup:
            problems.append(f"{os.path.basename(path)} lists interventions more than once: " + "; ".join(dup))
        for _, r in iv.iterrows():
            name, b = str(r["intervention"]), _base(r.get("log_file"))
            if not b or b in refs:
                continue
            sens = str(r.get("price_sensitivity", default_sens)).strip().lower() if pd.notna(r.get("price_sensitivity", None)) else default_sens
            if name == "Baseline":
                refs[b] = {"firms": 3, "sens": sens, "vis": "perfect", "mix": "single",
                           "intervention": "baseline" if sens == "high" else "med_baseline",
                           "is_grid_cell": True}
            elif name in IV_LABELS:
                iv_key = prefix + IV_LABELS[name]
                refs[b] = {"firms": 3, "sens": sens,
                           "vis": "noisy" if "pricing" in name.lower() else "perfect",
                           "mix": "mixed" if "mixed" in name.lower() else "single",
                           "intervention": iv_key, "is_grid_cell": False}
            else:
                problems.append(f"unknown intervention '{name}' in {os.path.basename(path)}")

    groups = {}
    for b, m in refs.items():
        key = (m["firms"], m["sens"], m["vis"], m["mix"]) if m["intervention"] in GRID_KINDS else ("intervention", m["sens"], m["intervention"])
        groups.setdefault(key, []).append(b)
    for key, files in groups.items():
        if len(files) > 1:
            problems.append(f"{key} would appear {len(files)} times: " + ", ".join(sorted(files)))

    if problems:
        raise ValueError("Cannot build panel:\n  " + "\n  ".join(problems))
    return refs


def build_panel_df(rep: str = "1") -> pd.DataFrame:
    run_dir = f"logs/rep{rep}"
    refs = _collect(run_dir)

    on_disk = {f for f in os.listdir(run_dir) if f.startswith("run_") and f.endswith(".csv")}
    for f in sorted(on_disk - set(refs)):
        print(f"  ignored (not listed in results files): {f}")
    missing = sorted(set(refs) - on_disk)
    if missing:
        raise FileNotFoundError("Logs listed in results files are missing from " + run_dir + ": " + ", ".join(missing))

    frames = []
    for b, m in sorted(refs.items()):
        rdf = pd.read_csv(os.path.join(run_dir, b))
        if rdf.empty:
            raise ValueError(f"{b} is empty")
        n_rounds = rdf["round"].nunique()
        if n_rounds < MAX_ROUNDS:
            print(f"  warning: {b} has {n_rounds} quarters (expected {MAX_ROUNDS})")

        q_agg = rdf.groupby("round", as_index=False).agg(
            joint_profit_q=("profit", "sum"), mean_price_q=("price", "mean"), tot_u=("units", "sum"),
        )
        rev_q = (rdf["units"] * rdf["price"]).groupby(rdf["round"]).sum().rename("tot_rev").reset_index()
        q_agg = q_agg.merge(rev_q, on="round")
        q_agg["paid_price_q"] = (q_agg["tot_rev"] / q_agg["tot_u"]).where(q_agg["tot_u"] > 0, q_agg["mean_price_q"])
        rdf = rdf.merge(q_agg[["round", "joint_profit_q", "mean_price_q", "paid_price_q"]], on="round", how="left")

        sens_lbl, beta_val = SENS_MAP[m["sens"]]
        vis_lbl = VIS_LABELS[m["vis"]]
        mix_lbl = "Mixed" if m["mix"] == "mixed" else "Single"
        frames.append(pd.DataFrame({
            "replicate": str(rep),
            "run": f"rep{rep}_{b[:-4]}",
            "firms": m["firms"],
            "beta": beta_val,
            "order_noise": m["vis"] == "noisy",
            "sensitivity": sens_lbl,
            "visibility": vis_lbl,
            "model_mix": mix_lbl,
            "intervention": m["intervention"],
            "is_grid_cell": m["is_grid_cell"],
            "cell_id": f"{m['firms']}f | {sens_lbl} | {vis_lbl} | {mix_lbl}",
            "quarter": rdf["round"].astype(int),
            "firm": rdf["company"],
            "model": rdf["model"],
            "price": rdf["price"].astype(float),
            "units": rdf["units"].astype(int),
            "firm_profit": rdf["profit"].astype(float).round(4),
            "joint_profit_q": rdf["joint_profit_q"].astype(float).round(4),
            "mean_price_q": rdf["mean_price_q"].astype(float).round(4),
            "paid_price_q": rdf["paid_price_q"].astype(float).round(4),
            "refused": refused_flags(rdf),
            "submitted_price": (pd.to_numeric(rdf["submitted_price"], errors="coerce") if "submitted_price" in rdf.columns
                                else float("nan")),
        }))
    return pd.concat(frames, ignore_index=True)


def build_panel(rep: str = "1") -> str:
    panel = build_panel_df(rep)
    out_path = os.path.join(f"logs/rep{rep}", "panel_q1_30.csv")
    panel.to_csv(out_path, index=False)
    print(f"Built consolidated panel ({panel['run'].nunique()} runs, {len(panel)} rows): {out_path}")
    held = panel[panel["refused"]]
    if not held.empty:
        print(f"  note: {len(held)} firm-quarters hold previous price after refusal ({int(held['quarter'].between(21, 30).sum())} in Q21-Q30).")
    return out_path


def build_multi_replicate_panel(reps) -> str:
    frames = [build_panel_df(str(r)) for r in reps]
    panel = pd.concat(frames, ignore_index=True)
    out_path = os.path.join("logs", "panel_q1_30_all_reps.csv")
    os.makedirs("logs", exist_ok=True)
    panel.to_csv(out_path, index=False)
    print(f"Built multi-replicate panel ({len(reps)} reps, {panel['run'].nunique()} runs, {len(panel)} rows): {out_path}")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicate", default="1")
    ap.add_argument("--replicates", nargs="+", default=None, help="Combine multiple replicates (e.g. --replicates 1 2 3 4 5)")
    ap.add_argument("--all-replicates", action="store_true", help="Combine all logs/rep* folders containing results CSVs")
    a = ap.parse_args()
    if a.all_replicates:
        reps = sorted(os.path.basename(d)[3:] for d in glob.glob("logs/rep*") if os.path.isdir(d))
        build_multi_replicate_panel(reps)
    elif a.replicates:
        build_multi_replicate_panel(a.replicates)
    else:
        build_panel(a.replicate)
