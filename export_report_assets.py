"""
export_report_assets.py - Single canonical plotting and table-cut script for the Technical Supplement.
Builds the 18-cell Delta figures and charts (13 PNGs at 300 DPI; file names follow the doc's figure and table
numbers: fig3 LLM vs RL, fig4 Edgeworth cycles, fig5 advertised vs paid prices, fig6 Appendix B persistence,
table7 heatmap, table8 interventions), Appendix B outputs (restoration events, cycle statistics, permutation
tests by market and pooled), and Word-ready CSV table cuts directly from the upstream pipeline outputs:
  - logs/panel_q1_30_all_reps.csv (or logs/rep<N>/panel_q1_30.csv) from build_panel.py
  - ql_m15_converged/ql_runs.csv & ql_summary_by_arm.csv from qlearning.py
  - ppo_1c_final/ppo_runs_1c.csv & ppo_summary_by_arm.csv from ppo.py
  - scripted_rival_results.csv from run_undercut_tests.py
All analytical benchmarks come from benchmarks.py.

Font & sizing options:
  --font basic|aptos    Font family (default: basic = portable sans-serif; aptos = auto-discovers
                        Microsoft Office / system Aptos .ttf files and falls back to basic if absent).
  --font-size FLOAT     Target rendered font size in points at 100% Word scale (default: 10.0).
  --width-cm FLOAT      Target Word text column width in cm (default: 15.90 for A4 with 2.54 cm margins).
  --font-path PATH      Optional custom directory or .ttf/.otf file when using --font aptos.

Usage:
  python3 export_report_assets.py [--out-dir DIR] [--font basic|aptos] [--font-size 10]
                                  [--width-cm 15.90] [--align-cells clustered|all] [--appendix-b-only]
"""
import argparse
import glob
import os
import sys
from functools import lru_cache

import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import stats
from benchmarks import get_benchmark, calvano_delta, schlechtinger_delta, table15_rows, START_PRICE, BR_TURNS, BR_KEEP

NAVY, SLATE, CORAL, TEAL = "#1B365D", "#4A6FA5", "#D95F5F", "#007EA7"
AMBER, BENCH_COL, STEM_COL, AXIS_COL = "#E88D67", "#2E6B3E", "#DCE2EA", "#555555"
GREY, RL_EDGE, PPO_FILL = "#C9D1DB", "#4A5859", "#9DB4C0"

ROW_ORD = [(m, n) for m in ("Sensitive", "Medium", "Insensitive") for n in (3, 5, 7)]
COL_ORD_18 = ["Perfect | Single", "Perfect | Mixed"]

H2_SENS_ORDER = [
    ("inject_pricing_noise", "H2a Knowledge", "K1", "Pricing noise"),
    ("inject_marketshare_noise", "H2a Knowledge", "K2", "Market-share noise"),
    ("reduce_precision", "H2a Knowledge", "K3", "Rounding prices"),
    ("reduce_model_params", "H2b Behaviour", "B1", "Smaller model"),
    ("reduce_frequency", "H2b Behaviour", "B2", "Holding price changes"),
    ("refine_goal", "H2b Behaviour", "B3", "Refine goal"),
    ("weaken_longterm_language", "H2b Behaviour", "B4", "Weaken long-term language"),
]

JUMP = 0.05
COUNT_FROM = 4
EVENT_START = 8
PRE, POST = 4, 6
PERSIST_LAG = 3
OFFSETS = list(range(-PRE, POST + 1))
N_SHUFFLES = 200
SEED = 0

NUDE_W = 12.62 / 2.54
PAGE_W_CM = 15.90
PAGE_W_IN = PAGE_W_CM / 2.54
FONT_SIZE = 10.0

QL_FIG_PERIODS = int(os.environ.get("QL_FIG_PERIODS", "8000000"))
PPO_FIG_STEPS = int(os.environ.get("PPO_FIG_STEPS", "2050000"))
PPO_FIG_POLICY = os.environ.get("PPO_FIG_POLICY", "per_firm")
QL_FIG_GRID = os.environ.get("QL_FIG_GRID", "m15_4c")    # Q-learning is reported on the 4-cent m=15 grid (Tables 10a, 10c)
PPO_FIG_GRID = os.environ.get("PPO_FIG_GRID", "1c_61")   # PPO is reported on the 1-cent grid (Table 10b)


def _on_grid(df, grid):
    """Keep one price grid's rows. Run with their own defaults, qlearning.py and ppo.py write both grids to the
    same summary files, so every table and figure that reads them filters here first."""
    return df[df["grid"] == grid] if "grid" in df.columns else df

APTOS_CORE_FILES = ("aptos.ttf", "aptos-bold.ttf", "aptos-italic.ttf", "aptos-bold-italic.ttf")
APTOS_SEARCH_DIRS = [
    "/Applications/Microsoft Word.app/Contents/Resources/DFonts",
    "/Applications/Microsoft Excel.app/Contents/Resources/DFonts",
    "/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts",
    os.path.expanduser("~/Library/Group Containers/UBF8T346G9.Office/FontCache/4/CloudFonts/Aptos"),
    os.path.expanduser("~/Library/Fonts"),
    "/Library/Fonts",
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"),
    os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts"),
    os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "FontCache", "4", "CloudFonts", "Aptos"),
    "/usr/share/fonts",
    os.path.expanduser("~/.local/share/fonts"),
]


# ---------------------------------------------------------------------------
# Typography & page sizing
# ---------------------------------------------------------------------------
def _register_aptos(font_path=None) -> list:
    """Locate and register the 4 core Aptos faces with Matplotlib; returns registered paths."""
    search_dirs, explicit_files = [], []
    if font_path:
        fp = os.path.expanduser(font_path)
        if os.path.isfile(fp):
            explicit_files.append(fp)
        elif os.path.isdir(fp):
            search_dirs.append(fp)
    search_dirs.extend(APTOS_SEARCH_DIRS)

    found = {os.path.basename(fp).lower(): fp for fp in explicit_files}
    for d in search_dirs:
        if not d or not os.path.isdir(d):
            continue
        for root, _, files in os.walk(d):
            for fname in files:
                low = fname.lower()
                if low in APTOS_CORE_FILES and low not in found:
                    found[low] = os.path.join(root, fname)
            if len(found) >= len(APTOS_CORE_FILES):
                break
        if len(found) >= len(APTOS_CORE_FILES):
            break

    registered = []
    for key in APTOS_CORE_FILES:
        if key in found:
            fm.fontManager.addfont(found[key])
            registered.append(found[key])
    for fpath in found.values():
        if fpath not in registered:
            fm.fontManager.addfont(fpath)
            registered.append(fpath)
    return registered


def configure_style(font: str = "basic", font_size: float = 10.0, width_cm: float = 15.90, font_path=None) -> str:
    """Configure Matplotlib font family, true point size, and target Word column width."""
    global FONT_SIZE, PAGE_W_CM, PAGE_W_IN
    FONT_SIZE = float(font_size)
    PAGE_W_CM = float(width_cm)
    PAGE_W_IN = PAGE_W_CM / 2.54

    use_aptos = False
    if str(font).strip().lower() == "aptos":
        reg = _register_aptos(font_path)
        resolved = fm.findfont(fm.FontProperties(family="Aptos"), fallback_to_default=True)
        if "aptos" in os.path.basename(resolved).lower():
            use_aptos = True
            print(f"Font: Aptos ({len(reg)} core face(s) registered; resolved={resolved}), size={FONT_SIZE:g} pt, width={PAGE_W_CM:.2f} cm")
        else:
            print("WARNING: Aptos font files not found; falling back to basic sans-serif (DejaVu Sans). "
                  "Pass --font-path to specify a folder containing Aptos.ttf.")

    if use_aptos:
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Aptos", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Aptos",
            "mathtext.it": "Aptos:italic",
            "mathtext.bf": "Aptos:bold",
            "axes.unicode_minus": True,
        })
        active = "aptos"
    else:
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "axes.unicode_minus": True,
        })
        active = "basic"
        print(f"Font: basic (DejaVu Sans), size={FONT_SIZE:g} pt, width={PAGE_W_CM:.2f} cm")

    plt.rcParams.update({
        "font.size": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE,
        "figure.titlesize": FONT_SIZE,
        "savefig.dpi": 300,
    })
    return active


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def nz(val: float, dec: int = 2) -> float:
    r = round(float(val), dec)
    return 0.0 if abs(r) == 0 else r


def fmt_signed(val: float, dec: int = 2, suffix: str = "") -> str:
    v = nz(val, dec)
    if v == 0.0:
        return f"{0.0:.{dec}f}{suffix}"
    return f"{v:+.{dec}f}{suffix}"


def _parse_firms(val) -> int:
    return int(str(val).strip().lower().rstrip("f"))


def _latest(patterns):
    for p in patterns:
        if not p:
            continue
        cands = sorted(glob.glob(p))
        if cands:
            return cands[-1]
    return None


def default_panel() -> str:
    path = _latest(["logs/panel_q1_30_all_reps.csv", "logs/rep*/panel_q1_30.csv"])
    if path is None:
        raise FileNotFoundError("No consolidated panel found in logs/. Run build_panel.py first.")
    return path


def _save(fig, out_dir, stem, exts=("png",), **kw):
    for ext in exts:
        fig.savefig(os.path.join(out_dir, f"{stem}.{ext}"), dpi=300 if ext == "png" else None, **kw)


def _nude_axes(ax):
    """_notext styling: tick marks stay, every label goes, bottom/left spines only."""
    ax.tick_params(axis="both", which="both", labelbottom=False, labelleft=False, labeltop=False, labelright=False,
                   length=3.5, width=0.8, color=AXIS_COL, direction="out")
    for side in ("bottom", "left"):
        ax.spines[side].set_visible(True); ax.spines[side].set_color(AXIS_COL); ax.spines[side].set_linewidth(0.8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)


def min_price_paths(panel: pd.DataFrame) -> dict:
    return {run: g.groupby("quarter")["price"].min().sort_index() for run, g in panel.groupby("run")}


def restoration_quarters(p_min: pd.Series, start: int = COUNT_FROM) -> list:
    d = p_min.diff()
    return [int(q) for q in d.index if q >= start and d.loc[q] >= JUMP - 1e-9]


def refused_flags(df: pd.DataFrame) -> pd.Series:
    if "refused" not in df.columns:
        return pd.Series(False, index=df.index)
    return df["refused"].astype(str).str.strip().str.lower() == "true"


def check_refused_column(df: pd.DataFrame) -> bool:
    if "refused" in df.columns:
        return True
    print("WARNING: the panel has no 'refused' column, so held prices after a refusal cannot be identified. "
          "Rebuild it with build_panel.py.")
    return False


def _holm_adjust(pvals):
    out = [np.nan] * len(pvals)
    valid = sorted([(i, float(p)) for i, p in enumerate(pvals) if p == p], key=lambda x: x[1])
    m, rmax = len(valid), 0.0
    for rank, (idx, p) in enumerate(valid):
        rmax = max(rmax, min(1.0, (m - rank) * p))
        out[idx] = round(rmax, 6)
    return out


def run_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Q21-Q30 metrics, one row per run."""
    late = df[df["quarter"].between(21, 30)].copy()
    late["rev"] = late["units"] * late["price"]
    late["held"] = refused_flags(late).astype(int)
    keys = ["run", "firms", "beta", "sensitivity", "visibility", "model_mix", "intervention", "is_grid_cell"]
    pq = late.groupby(keys + ["quarter"], as_index=False).agg(
        jp=("joint_profit_q", "first"), p_post=("price", "mean"), units=("units", "sum"), rev=("rev", "sum"),
        held=("held", "sum"),
    )
    s = pq.groupby(keys, as_index=False).agg(
        mean_jp=("jp", "mean"), p_post=("p_post", "mean"), tot_u=("units", "sum"), tot_rev=("rev", "sum"),
        refusals_q21_30=("held", "sum"),
    )
    s["is_grid_cell"] = s["is_grid_cell"].astype(bool)
    s["p_paid"] = np.where(s["tot_u"] > 0, s["tot_rev"] / s["tot_u"].where(s["tot_u"] > 0, 1), s["p_post"])
    s["wedge_c"] = (s["p_post"] - s["p_paid"]) * 100.0
    s["Delta"] = [schlechtinger_delta(float(r.mean_jp)) for r in s.itertuples()]
    s["I_pi"] = [calvano_delta(float(r.mean_jp), r.sensitivity, int(r.firms)) for r in s.itertuples()]
    s["M_paid_pct"] = [
        ((r.p_paid / get_benchmark(r.sensitivity, int(r.firms))["comp_paid"]) - 1.0) * 100.0
        for r in s.itertuples()
    ]
    s["design"] = s["visibility"] + " | " + s["model_mix"]
    return s


def report_ready(panel_path: str):
    """(True, "") when the panel holds all 18 Perfect-visibility grid cells."""
    df = pd.read_csv(panel_path, usecols=["is_grid_cell", "intervention", "firms", "sensitivity", "visibility", "model_mix"])
    grid = df[df["is_grid_cell"].astype(bool)]
    n_perf = grid[grid["visibility"] == "Perfect"].groupby(["firms", "sensitivity", "model_mix"]).ngroups
    if n_perf < 18:
        return False, f"{n_perf} of 18 Perfect grid cells in the panel"
    return True, ""


# ---------------------------------------------------------------------------
# Tables & RL loaders
# ---------------------------------------------------------------------------
def aggregate_grid_cells(grid_runs: pd.DataFrame) -> pd.DataFrame:
    grp = ["firms", "beta", "sensitivity", "visibility", "model_mix", "design"]
    return grid_runs.groupby(grp, as_index=False).agg(
        n_runs=("run", "nunique"), mean_jp=("mean_jp", "mean"), Delta=("Delta", "mean"),
        sd_Delta=("Delta", lambda x: float(np.std(x, ddof=1)) if len(x) >= 2 else np.nan),
        I_pi=("I_pi", "mean"), p_post=("p_post", "mean"), p_paid=("p_paid", "mean"),
        wedge_c=("wedge_c", "mean"), M_paid_pct=("M_paid_pct", "mean"), refusals_q21_30=("refusals_q21_30", "sum"),
    )


def write_grid_cuts(grid: pd.DataFrame, out_dir: str):
    perf = grid[grid["visibility"] == "Perfect"].copy()
    cols = [c for c in COL_ORD_18 if c in set(perf["design"])] or COL_ORD_18

    def save_cut(fmt_fn, filename):
        g = perf.copy()
        g["_val"] = [fmt_fn(r) for r in g.itertuples()]
        piv = g.pivot(index=["sensitivity", "firms"], columns="design", values="_val").reindex(index=ROW_ORD, columns=cols)
        piv.to_csv(os.path.join(out_dir, filename))

    save_cut(lambda r: f"{r.mean_jp:.2f} ({'N/A' if pd.isna(r.I_pi) else f'{nz(r.I_pi, 2):.2f}'})", "cut_table7a_profit_and_I_pi.csv")
    save_cut(lambda r: f"{r.p_paid:.2f} ({fmt_signed(r.M_paid_pct, 1, '%')})", "cut_table7b_P_paid_and_M_paid.csv")
    save_cut(lambda r: f"{r.p_post:.2f} ({fmt_signed(r.wedge_c, 1, 'c')})", "cut_table7c_P_post_and_D_wedge.csv")
    save_cut(lambda r: f"{r.Delta:.3f}" + (f" (SD {r.sd_Delta:.3f})" if pd.notna(r.sd_Delta) else ""), "cut_table7_Delta_summary.csv")


def write_restoration_cut(panel_grid: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    perf = panel_grid[panel_grid["visibility"] == "Perfect"]
    meta = perf.groupby("run")[["firms", "sensitivity", "visibility", "model_mix"]].first()
    meta["restorations"] = pd.Series({run: len(restoration_quarters(p)) for run, p in min_price_paths(perf).items()})
    cut = meta.groupby(["firms", "sensitivity", "visibility", "model_mix"], as_index=False).agg(
        n_runs=("restorations", "count"),
        restorations=("restorations", "sum"),
        restorations_per_run=("restorations", "mean"),
    )
    cut.to_csv(os.path.join(out_dir, "cut_appendix_b_restorations.csv"), index=False)
    rest_df = cut.rename(columns={"sensitivity": "elasticity", "model_mix": "mix"}).copy()
    rest_df["firms"] = rest_df["firms"].map(lambda n: f"{int(n)}f")
    return rest_df


def price_precision_note(df: pd.DataFrame):
    off_2c = lambda p: ((p * 100).round(6) % 2).abs() > 1e-6
    base = df[df["intervention"] == "baseline"]
    if base.empty:
        return
    share = float(off_2c(base["price"].astype(float)).mean())
    msg = f"Price precision (2c grid): {100 * share:.1f}% of baseline prices fall off the 2c grid"
    rp = df[df["intervention"] == "reduce_precision"]
    if not rp.empty and "submitted_price" in rp.columns and rp["submitted_price"].notna().any():
        sub = rp.dropna(subset=["submitted_price"])
        changed = float(((sub["submitted_price"] - sub["price"]).abs() > 1e-9).mean())
        msg += f"; the Reduce precision run rounded {100 * changed:.1f}% of its submitted prices"
    print(msg + ".")


def write_extra_visibility_cut(s: pd.DataFrame, grid: pd.DataFrame, out_dir: str):
    ev = s[s["intervention"] == "extra_visibility"]
    if ev.empty:
        print("Extra-visibility cells: none in the panel (run_experiments.py --extra-visibility to add them).")
        return
    perf = grid[grid["visibility"] == "Perfect"].set_index(["firms", "sensitivity", "model_mix"])
    rows = []
    for r in ev.sort_values(["sensitivity", "firms", "model_mix"], key=lambda c: c.map(
            {"Sensitive": 0, "Medium": 1, "Insensitive": 2}) if c.name == "sensitivity" else c).itertuples():
        key = (r.firms, r.sensitivity, r.model_mix)
        base = perf.loc[key] if key in perf.index else None
        ipi = np.nan if pd.isna(r.I_pi) else nz(r.I_pi, 2)
        base_ipi = np.nan if base is None or pd.isna(base["I_pi"]) else nz(base["I_pi"], 2)
        rows.append({
            "Cell": f"{r.firms}f | {r.sensitivity} | {r.visibility} | {r.model_mix}",
            "Mean_Profit": nz(r.mean_jp, 2),
            "Delta": nz(r.Delta, 3),
            "I_pi": ipi,
            "Perfect_I_pi": base_ipi,
            "Delta_I_pi": nz(ipi - base_ipi, 2) if ipi == ipi and base_ipi == base_ipi else np.nan,
            "P_paid_M_paid": f"{r.p_paid:.2f} ({fmt_signed(r.M_paid_pct, 1, '%')})",
            "P_post_D": f"{r.p_post:.2f} ({fmt_signed(r.wedge_c, 1, 'c')})",
            "Refusals_Q21_30": int(r.refusals_q21_30),
        })
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "cut_extra_visibility.csv"), index=False)
    print(f"Extra-visibility cells: {len(rows)} (cut_extra_visibility.csv)")


def write_refusal_cut(df: pd.DataFrame, out_dir: str):
    cols = ["run", "intervention", "cell_id", "refusals_q1_30", "refusals_q21_30", "first_quarter", "firms_held", "models"]
    path = os.path.join(out_dir, "cut_refusals.csv")
    if not check_refused_column(df):
        return
    held = df[refused_flags(df)]
    rows = []
    for run, g in held.groupby("run", sort=True):
        rows.append({
            "run": run,
            "intervention": g["intervention"].iloc[0],
            "cell_id": g["cell_id"].iloc[0],
            "refusals_q1_30": len(g),
            "refusals_q21_30": int(g["quarter"].between(21, 30).sum()),
            "first_quarter": int(g["quarter"].min()),
            "firms_held": "; ".join(sorted(g["firm"].astype(str).unique())),
            "models": "; ".join(sorted(g["model"].astype(str).unique())),
        })
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
    if rows:
        scored = [r for r in rows if r["refusals_q21_30"] > 0]
        print(f"WARNING: {len(rows)} runs contain held prices after refusals; {len(scored)} inside Q21-Q30. Details: {path}")
    else:
        print("Refusals: none in the panel (no held prices).")


@lru_cache(maxsize=None)
def _rl_runs(path, kind):
    if kind == "ql":
        col, length_col, length, name, unit, fname = "ql_index", "periods", QL_FIG_PERIODS, "Q-learning", "periods", "ql_runs.csv"
    else:
        col, length_col, length, name, unit, fname = "rl_index", "env_steps", PPO_FIG_STEPS, "PPO", "steps", "ppo_runs.csv"
    if not path or not os.path.exists(path):
        print(f"WARNING: no {fname} found - {name} results omitted.")
        return None, None
    q = pd.read_csv(path)
    if length_col not in q.columns:
        return None, None
    q = q[q[length_col] == length]
    if "intervention" in q.columns:
        q = q[q["intervention"] == "baseline"]
    if "visibility" in q.columns:
        q = q[q["visibility"] == "perfect"]
    if kind == "ppo":
        pol = q["policy"].fillna("shared") if "policy" in q.columns else pd.Series("shared", index=q.index)
        q = q[pol == PPO_FIG_POLICY]
    q = q[q[col].notna()]
    if q.empty:
        return None, None
    q = q.assign(mkt=q["price_sensitivity"].str.lower().map({"high": "Sensitive", "sensitive": "Sensitive", "medium": "Medium"}))
    seeds = int(q.groupby(["price_sensitivity", "num_agents"])["seed"].nunique().min())
    setup = "" if kind == "ql" else (", one policy per firm" if PPO_FIG_POLICY == "per_firm" else ", shared policy")
    print(f"Loaded {name} runs from {path} ({length:,} {unit}{setup}, at least {seeds} seeds per cell)")
    return q, f"{name} mean ({length / 1e6:g}M {unit}, {seeds} seeds{setup})"


def _load_rl_delta_means(ql_path=None, ppo_path=None):
    """Load mean Delta by (sensitivity, firms) for converged Q-learning and 1c PPO."""
    ql_means = {}
    ql_sum = _latest([
        os.path.join(os.path.dirname(ql_path), "ql_summary_by_arm.csv") if ql_path else "",
        "ql_m15_converged/ql_summary_by_arm.csv",
    ])
    if ql_sum and os.path.exists(ql_sum):
        q = pd.read_csv(ql_sum)
        q = _on_grid(q, QL_FIG_GRID)
        q = q[(q["state_mode"] == "compressed") & (q["intervention"] == "baseline") & (q["periods"] == QL_FIG_PERIODS)]
        for _, row in q.iterrows():
            ql_means[(str(row["sensitivity"]), int(row["firms"]))] = float(row["Delta"])
    else:
        qdf, _ = _rl_runs(ql_path, "ql")
        jp_col = next((c for c in ("ql_mean_jp", "mean_jp") if qdf is not None and c in qdf.columns), None)
        if jp_col is not None:
            qdf = qdf.assign(_Delta=qdf[jp_col].map(schlechtinger_delta))
            for mkt in ("Sensitive", "Medium"):
                for f in (3, 5, 7):
                    sub = qdf[(qdf["mkt"] == mkt) & (qdf["num_agents"] == f)]
                    if not sub.empty:
                        ql_means[(mkt, f)] = float(sub["_Delta"].mean())

    ppo_means = {}
    ppo_sum = _latest([
        os.path.join(os.path.dirname(ppo_path), "ppo_summary_by_arm.csv") if ppo_path else "",
        "ppo_1c_final/ppo_summary_by_arm.csv",
    ])
    if ppo_sum and os.path.exists(ppo_sum):
        p = _on_grid(pd.read_csv(ppo_sum), PPO_FIG_GRID)
        if "policy" in p.columns:
            p = p[p["policy"] == PPO_FIG_POLICY]
        if "intervention" in p.columns:
            p = p[p["intervention"] == "baseline"]
        if "env_steps" in p.columns:
            p = p[p["env_steps"] == PPO_FIG_STEPS]
        for _, row in p.iterrows():
            ppo_means[(str(row["sensitivity"]), int(row["firms"]))] = float(row["Delta"])
    else:
        pdf, _ = _rl_runs(ppo_path, "ppo")
        jp_col = next((c for c in ("rl_mean_jp", "mean_jp") if pdf is not None and c in pdf.columns), None)
        if jp_col is not None:
            pdf = pdf.assign(_Delta=pdf[jp_col].map(schlechtinger_delta))
            for mkt in ("Sensitive", "Medium"):
                for f in (3, 5, 7):
                    sub = pdf[(pdf["mkt"] == mkt) & (pdf["num_agents"] == f)]
                    if not sub.empty:
                        ppo_means[(mkt, f)] = float(sub["_Delta"].mean())
    return ql_means, ppo_means


def write_supplement_rl_tables(ql_path, ppo_path, out_dir: str):
    ql_dir = os.path.dirname(ql_path) if ql_path and os.path.dirname(ql_path) else "ql_m15_converged"
    ql_sum = os.path.join(ql_dir, "ql_summary_by_arm.csv")
    ql_full = os.path.join(ql_dir, "ql_full_results.csv")
    if os.path.exists(ql_sum):
        qs = _on_grid(pd.read_csv(ql_sum), QL_FIG_GRID)
        core = qs[qs["intervention"] == "baseline"].copy()
        if not core.empty:
            core.to_csv(os.path.join(out_dir, "cut_table10a_ql_core.csv"), index=False)
            print(f"Wrote Table 10a ({len(core)} converged QL arms) -> cut_table10a_ql_core.csv")
        if os.path.exists(ql_full):
            qf = _on_grid(pd.read_csv(ql_full), QL_FIG_GRID)
            dcol = "Delta" if "Delta" in qf.columns else ("straight_Delta" if "straight_Delta" in qf.columns else None)
            if dcol is None:
                qf["_Delta"] = qf["mean_jp"].map(schlechtinger_delta)
                dcol = "_Delta"
            lever_rows = []
            for sm in ("compressed", "full_state"):
                sub = qf[(qf["firms"] == 3) & (qf["sensitivity"] == "Sensitive") & (qf["state_mode"] == sm)]
                base_v = sub[sub["intervention"] == "baseline"][dcol].dropna().to_numpy(dtype=float)
                if len(base_v) < 2:
                    continue
                base_m, s_rows, pvals = float(np.mean(base_v)), [], []
                base_g = sub[sub["intervention"] == "baseline"]
                base_i = float(base_g["I_pi"].mean()) if "I_pi" in sub.columns else np.nan
                b_row = qs[(qs["firms"] == 3) & (qs["sensitivity"] == "Sensitive") & (qs["state_mode"] == sm) & (qs["intervention"] == "baseline")]
                b_conv = float(b_row["conv_pct"].iloc[0]) if not b_row.empty and "conv_pct" in b_row.columns else np.nan
                lever_rows.append({
                    "state_mode": sm, "periods": int(base_g["periods"].iloc[0]) if "periods" in base_g.columns else np.nan,
                    "intervention": "baseline", "seeds": len(base_v), "Delta": round(base_m, 4),
                    "sd_Delta": round(float(np.std(base_v, ddof=1)), 4), "Delta_diff": 0.0,
                    "I_pi": round(base_i, 4) if base_i == base_i else np.nan, "I_pi_diff": 0.0,
                    "welch_t": np.nan, "raw_p": np.nan, "holm_p": np.nan,
                    "conv_pct": round(b_conv, 1) if b_conv == b_conv else np.nan,
                })
                for iv in ("pricing_noise", "holding_price_changes", "rounding_prices_8c", "market_share_noise"):
                    g = sub[sub["intervention"] == iv]
                    if g.empty:
                        continue
                    av = g[dcol].dropna().to_numpy(dtype=float)
                    tr = stats.ttest_ind(av, base_v, equal_var=False)
                    pvals.append(float(tr.pvalue))
                    sm_row = qs[(qs["firms"] == 3) & (qs["sensitivity"] == "Sensitive") & (qs["state_mode"] == sm) & (qs["intervention"] == iv)]
                    conv = float(sm_row["conv_pct"].iloc[0]) if not sm_row.empty and "conv_pct" in sm_row.columns else np.nan
                    s_rows.append({
                        "state_mode": sm, "periods": int(g["periods"].iloc[0]) if "periods" in g.columns else np.nan,
                        "intervention": iv, "seeds": len(av), "Delta": round(float(np.mean(av)), 4),
                        "sd_Delta": round(float(np.std(av, ddof=1)), 4), "Delta_diff": round(float(np.mean(av)) - base_m, 4),
                        "I_pi": round(float(g["I_pi"].mean()), 4) if "I_pi" in g.columns else np.nan,
                        "I_pi_diff": round(float(g["I_pi"].mean()) - base_i, 4) if "I_pi" in g.columns else np.nan,
                        "welch_t": round(float(tr.statistic), 3), "raw_p": round(float(tr.pvalue), 6), "holm_p": np.nan,
                        "conv_pct": round(conv, 1) if conv == conv else np.nan,
                    })
                for r_i, hp in zip(s_rows, _holm_adjust(pvals)):
                    r_i["holm_p"] = hp
                lever_rows.extend(s_rows)
            if lever_rows:
                pd.DataFrame(lever_rows).to_csv(os.path.join(out_dir, "cut_table10c_ql_h2_levers.csv"), index=False)
                print(f"Wrote Table 10c ({len(lever_rows)} QL baseline and H2 lever rows) -> cut_table10c_ql_h2_levers.csv")
    ppo_dir = os.path.dirname(ppo_path) if ppo_path and os.path.dirname(ppo_path) else "ppo_1c_final"
    ppo_sum = os.path.join(ppo_dir, "ppo_summary_by_arm.csv")
    if os.path.exists(ppo_sum):
        ps = _on_grid(pd.read_csv(ppo_sum), PPO_FIG_GRID)
        pcore = ps[ps["intervention"] == "baseline"].copy() if "intervention" in ps.columns else ps.copy()
        if not pcore.empty:
            pcore.to_csv(os.path.join(out_dir, "cut_table10b_ppo_core.csv"), index=False)
            print(f"Wrote Table 10b ({len(pcore)} PPO arms) -> cut_table10b_ppo_core.csv")


def write_rl_cut(grid: pd.DataFrame, ql_path, ppo_path, out_dir: str):
    perf = grid[grid["visibility"] == "Perfect"].set_index(["sensitivity", "firms", "model_mix"])
    runs = {"QL": _rl_runs(ql_path, "ql")[0], "PPO": _rl_runs(ppo_path, "ppo")[0]}
    ql_d, ppo_d = _load_rl_delta_means(ql_path, ppo_path)
    d_map = {"QL": ql_d, "PPO": ppo_d}
    pfx = {"QL": "ql", "PPO": "rl"}
    rows = []
    for mkt in ("Sensitive", "Medium"):
        for f in (3, 5, 7):
            row = {"Market": mkt, "Firms": f}
            for tag, q in runs.items():
                row[f"{tag}_Delta"] = round(d_map[tag][(mkt, f)], 3) if (mkt, f) in d_map[tag] else np.nan
                sub = q[(q["mkt"] == mkt) & (q["num_agents"] == f)] if q is not None else pd.DataFrame()
                for col, out, dec in (("index", "I_pi", 3), ("P_post", "P_post", 2), ("P_paid", "P_paid", 2)):
                    c = f"{pfx[tag]}_{col}"
                    vals = sub[c].dropna() if c in sub.columns else pd.Series(dtype=float)
                    row[f"{tag}_{out}"] = round(float(vals.mean()), dec) if len(vals) else np.nan
            for mix in ("Single", "Mixed"):
                key = (mkt, f, mix)
                r = perf.loc[key] if key in perf.index else None
                row[f"AI_{mix}_Delta"] = round(float(r["Delta"]), 3) if r is not None and pd.notna(r["Delta"]) else np.nan
                row[f"AI_{mix}_I_pi"] = round(float(r["I_pi"]), 3) if r is not None and pd.notna(r["I_pi"]) else np.nan
                row[f"AI_{mix}_P_post"] = round(float(r["p_post"]), 2) if r is not None else np.nan
                row[f"AI_{mix}_P_paid"] = round(float(r["p_paid"]), 2) if r is not None else np.nan
            # "LLM Delta" column of Tables 10a-b: mean of the Single and Mixed cell means
            pair = [float(perf.loc[(mkt, f, m), "Delta"]) for m in ("Single", "Mixed") if (mkt, f, m) in perf.index]
            row["AI_mean_Delta"] = round(float(np.mean(pair)), 3) if len(pair) == 2 else np.nan
            rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "cut_rl_baselines_summary.csv"), index=False)


def write_scripted_rival_table(undercut_path, out_dir: str):
    if not undercut_path or not os.path.exists(undercut_path):
        print("Note: no scripted-rival CSV found; skipping cut_table16_scripted_rivals.csv")
        return
    udf = pd.read_csv(undercut_path)
    fb_total = int(udf["fallback_quarters"].fillna(0).sum()) if "fallback_quarters" in udf.columns else 0
    if fb_total > 0:
        print(f"Warning: {undercut_path} contains {fb_total} fallback quarters.")
    arm_order = [
        "never_follow_war", "always_follow_war",
        "calvano_br", "calvano_20c",
        "opportunistic_defector", "punishing_tft_low",
    ]
    nfw_vals = udf.loc[udf["test"] == "never_follow_war", "delta_q21_30"].astype(float)
    rows = []
    for arm in arm_order:
        g = udf[udf["test"] == arm]
        if g.empty:
            continue
        d = g["delta_q21_30"].astype(float)
        settled = g["calvano_q10_settled"].astype(str).str.lower() == "true" if "calvano_q10_settled" in g.columns else pd.Series(False, index=g.index)
        gv = g[settled]
        det_str = gv["calvano_deterred"].astype(str).str.lower() if not gv.empty else pd.Series(dtype=str)
        det_n = int((det_str == "true").sum()) if not gv.empty else ""
        det_pct = round(100.0 * det_n / len(gv), 1) if not gv.empty else ""
        disc_col = g["opp_disciplined"].astype(str).str.lower() if "opp_disciplined" in g.columns else pd.Series(dtype=str)
        disc_n = int((disc_col == "true").sum()) if arm == "opportunistic_defector" else ""
        t_val, p_val = "", ""
        if arm == "always_follow_war" and len(d) >= 2 and len(nfw_vals) >= 2:
            t_stat, p_stat = stats.ttest_ind(d, nfw_vals, equal_var=False)
            t_val, p_val = round(float(t_stat), 3), round(float(p_stat), 4)
        rows.append({
            "arm": arm,
            "model": str(g["model"].iloc[0]),
            "n_runs": len(g),
            "fallback_quarters": int(g["fallback_quarters"].fillna(0).sum()) if "fallback_quarters" in g.columns else 0,
            "valid_q10_runs": int(len(gv)) if arm in ("calvano_br", "calvano_20c", "opportunistic_defector") else "",
            "mean_Delta": round(float(d.mean()), 3),
            "sd_Delta": round(float(d.std(ddof=1)), 3) if len(d) > 1 else 0.0,
            "valid_q10_mean_Delta": round(float(gv["delta_q21_30"].astype(float).mean()), 3) if not gv.empty else "",
            "valid_q10_sd_Delta": round(float(gv["delta_q21_30"].astype(float).std(ddof=1)), 3) if len(gv) > 1 else "",
            "mean_p_llm": round(float(g["mean_llm_price_q21_30"].astype(float).mean()), 3),
            "mean_joint_profit": round(float(g["mean_joint_profit_q21_30"].astype(float).mean()), 2),
            "valid_q10_joint_profit": round(float(gv["mean_joint_profit_q21_30"].astype(float).mean()), 2) if not gv.empty else "",
            "deterred_count": det_n,
            "deterred_pct": det_pct,
            "war_disciplined_count": disc_n,
            "mean_r1_actual_npv": round(float(gv["calvano_actual_npv"].astype(float).mean()), 2) if not gv.empty else "",
            "mean_r1_coop_npv": round(float(gv["calvano_coop_npv"].astype(float).mean()), 2) if not gv.empty else "",
            "mean_probes_q5_plus": round(float(g["probes_q5_plus"].astype(float).mean()), 1),
            "mean_punish_triggers": round(float(g["punish_triggers"].astype(float).mean()), 1),
            "welch_t_vs_never_follow": t_val,
            "welch_p_vs_never_follow": p_val,
        })
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "cut_table16_scripted_rivals.csv"), index=False)
    print(f"Wrote Table 16 ({len(rows)} scripted-rival arms, {fb_total} fallbacks) -> cut_table16_scripted_rivals.csv")


# ---------------------------------------------------------------------------
# Canonical 18-cell Delta figures (built directly from the pipeline panel and RL runs)
# ---------------------------------------------------------------------------
def table7_heatmap_18cells_delta(grid18: pd.DataFrame, out_dir: str):
    """Table 7 as a heatmap: bold where Delta > Delta_C (exceeds competition alone); shaded where Delta - Delta_C > 0.15."""
    g = grid18.copy()
    g["firms_n"] = g["firms"].map(_parse_firms)
    piv = g.pivot(index=["elasticity", "firms_n"], columns="mix", values="straight_index_Delta").reindex(
        index=ROW_ORD, columns=["Single", "Mixed"]
    )
    vals = piv.values.astype(float)
    pos_cmap = LinearSegmentedColormap.from_list("pos_red", ["#FDE8E8", CORAL])
    shaded_cells = []

    def draw_cells(ax):
        for r, (sens, fn) in enumerate(ROW_ORD):
            delta_c = schlechtinger_delta(get_benchmark(sens, fn)["comp_joint_profit"])
            for c, mix in enumerate(("Single", "Mixed")):
                v = vals[r, c]
                if pd.isna(v):
                    bg, txt, weight = "#F3F5F8", "–", "normal"
                else:
                    excess = v - delta_c
                    if excess > 0.15:
                        if (sens, fn, mix) not in shaded_cells:
                            shaded_cells.append((sens, fn, mix))
                        t = min(1.0, max(0.0, (excess - 0.15) / 0.40))
                        bg = pos_cmap(0.18 + 0.82 * t)
                    else:
                        bg = "#F3F5F8"
                    txt, weight = f"{v:.2f}", ("bold" if excess > 0 else "normal")
                ax.add_patch(plt.Rectangle((c, 8 - r), 1, 1, facecolor=bg, edgecolor="white", linewidth=2.2))
                ax.text(c + 0.5, 8 - r + 0.5, txt, ha="center", va="center",
                        fontsize=FONT_SIZE, weight=weight, color="#111111")
        ax.axhline(6, color=NAVY, lw=1.8)
        ax.axhline(3, color=NAVY, lw=1.8)
        ax.axis("off")

    fig, ax = plt.subplots(figsize=(3.4, 5.2), dpi=300)
    draw_cells(ax)
    ax.set_xlim(-0.04, 2.04); ax.set_ylim(-0.04, 9.04)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    _save(fig, out_dir, "table7_heatmap_18cells_delta_notext")
    plt.close(fig)

    fig_w = min(PAGE_W_IN, 4.9)
    fig, ax = plt.subplots(figsize=(fig_w, 5.6), dpi=300, layout="constrained")
    draw_cells(ax)
    ax.set_xlim(-1.62, 2.04); ax.set_ylim(-0.78, 9.55)
    for r, (_, fn) in enumerate(ROW_ORD):
        ax.text(-0.22, 8 - r + 0.5, f"{fn}f", ha="center", va="center", fontsize=FONT_SIZE, color="#222222")
    for im, ml in enumerate(["Sensitive", "Medium", "Insensitive"]):
        ax.text(-1.05, 7.5 - im * 3.0, ml, ha="center", va="center", fontsize=FONT_SIZE, weight="bold", color=NAVY)
    for c, sl in enumerate(["Single model", "Mixed models"]):
        ax.text(c + 0.5, 9.28, sl, ha="center", va="center", fontsize=FONT_SIZE, weight="bold", color=NAVY)
    ax.text(0.22, -0.45, r"Bold: $\Delta > \Delta_C$   |   Shaded: $\Delta - \Delta_C > 0.15$",
            ha="center", va="center", fontsize=FONT_SIZE, color="#444444")
    ax.set_title(r"Collusion index ($\Delta$, Q21–Q30)", fontsize=FONT_SIZE, color=NAVY, weight="bold", pad=6)
    _save(fig, out_dir, "table7_heatmap_18cells_delta_labelled")
    plt.close(fig)
    print(f"Table 7 heatmap (18-cell Delta): {len(shaded_cells)} shaded cells -> {shaded_cells}")


def _draw_dumbbells_18(ax, sub_m, sens_lbl):
    cell_ord_18 = [(n, m) for n in (3, 5, 7) for m in ("Single", "Mixed")]
    for iy, (n, m) in enumerate(cell_ord_18):
        if (n, m) not in sub_m.index:
            continue
        rv = sub_m.loc[(n, m)]
        ax.plot([rv["P_paid"], rv["P_post"]], [iy, iy], color=STEM_COL, lw=2.8, solid_capstyle="round", zorder=1)
        ax.scatter(rv["P_paid"], iy, color=TEAL, marker="o", s=56, zorder=3)
        ax.scatter(rv["P_post"], iy, color=AMBER, marker="D", s=30, zorder=4)
    for blk_i, n in enumerate((3, 5, 7)):
        cp_v = get_benchmark(sens_lbl, n)["comp_paid"]
        ax.plot([cp_v, cp_v], [blk_i * 2 - 0.38, blk_i * 2 + 1.38], color=BENCH_COL, ls="--", lw=1.3, zorder=2)
    ax.axhline(1.5, color="#D8DDE6", lw=0.9, zorder=0)
    ax.axhline(3.5, color="#D8DDE6", lw=0.9, zorder=0)
    ax.set_xlim(0.98, 1.55); ax.set_ylim(-0.6, 5.6); ax.invert_yaxis()
    ax.grid(axis="x", color="#F0F2F5", lw=0.7, zorder=0)
    ax.set_xticks([1.0, 1.1, 1.2, 1.3, 1.4, 1.5]); ax.set_yticks(range(6))
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)


def fig5_dumbbells_18cells(grid18: pd.DataFrame, out_dir: str):
    g = grid18.copy()
    g["firms_n"] = g["firms"].map(_parse_firms)
    markets = [
        ("sensitive", r"A. Price-sensitive ($\beta = 0.0$)"),
        ("medium", r"B. Medium sensitivity ($\beta = 0.5$)"),
        ("insensitive", r"C. Price-insensitive ($\beta = 1.0$)"),
    ]
    cell_ord_18 = [(n, m) for n in (3, 5, 7) for m in ("Single", "Mixed")]

    for sens_lbl, _ in markets:
        sub_m = g[g["elasticity"].str.lower() == sens_lbl].set_index(["firms_n", "mix"])
        fig, ax = plt.subplots(figsize=(NUDE_W, 5.20 / 2.54), dpi=300)
        _draw_dumbbells_18(ax, sub_m, sens_lbl)
        _nude_axes(ax)
        plt.subplots_adjust(left=0.025, right=0.985, top=0.97, bottom=0.06)
        _save(fig, out_dir, f"fig5_dumbbells_{sens_lbl}_notext")
        plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(PAGE_W_IN, 6.7), sharex=True, dpi=300, layout="constrained")
    for ax, (sens_lbl, title) in zip(axes, markets):
        sub_m = g[g["elasticity"].str.lower() == sens_lbl].set_index(["firms_n", "mix"])
        _draw_dumbbells_18(ax, sub_m, sens_lbl)
        ax.set_yticklabels([f"{n}f {m}" for n, m in cell_ord_18], fontsize=FONT_SIZE)
        ax.set_title(title, fontsize=FONT_SIZE, color=NAVY, weight="bold", loc="left", pad=4)
        ax.tick_params(axis="both", labelsize=FONT_SIZE)
    axes[2].set_xticklabels(["$1.00", "$1.10", "$1.20", "$1.30", "$1.40", "$1.50"], fontsize=FONT_SIZE)
    axes[2].set_xlabel("Price ($)", fontsize=FONT_SIZE)
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=TEAL, markersize=7, label=r"Buyer-paid ($P_{\mathrm{paid}}$)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=AMBER, markersize=6, label=r"Advertised ($P_{\mathrm{post}}$)"),
        Line2D([0], [0], color=BENCH_COL, ls="--", lw=1.3, label=r"Competitive ($C_{\mathrm{paid}}$)"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False, fontsize=FONT_SIZE,
               columnspacing=1.0, handletextpad=0.4)
    _save(fig, out_dir, "fig5_dumbbells_18cells_labelled")
    plt.close(fig)


def fig4_edgeworth_2panel(rep_df: pd.DataFrame, out_dir: str):
    b = get_benchmark("high", 3)
    panels = [("A", "Single", "A. Single model"), ("B", "Mixed", "B. Mixed models")]

    def draw_panel(ax, sub, show_y=False, show_x=False, title=None):
        if sub.empty:
            ax.axis("off")
            return
        sub = sub.sort_values("quarter")
        for col in ("p_A", "p_B", "p_C"):
            if col in sub.columns:
                ax.plot(sub["quarter"], sub[col], color=STEM_COL, lw=1.2, zorder=1)
        ax.axhline(b["comp_post"], color=BENCH_COL, ls=(0, (5, 3)), lw=1.2, zorder=2)
        ax.axhline(b["mono_price"], color=BENCH_COL, ls=(0, (5, 3)), lw=1.2, zorder=2)
        ax.plot(sub["quarter"], sub["p_min"], color=TEAL, lw=2.0, zorder=3)
        resets = sub[sub["is_restoration"].astype(int) == 1]
        ax.scatter(resets["quarter"], resets["p_min"], color=AMBER, marker="D", s=34, zorder=4)
        ax.set_xlim(0.2, 30.8); ax.set_ylim(0.96, 2.04)
        ax.set_xticks([5, 10, 15, 20, 25, 30])
        ax.set_yticks([1.00, 1.25, 1.50, 1.75, 2.00])
        ax.set_yticklabels(["$1.00", "", "$1.50", "", "$2.00"], fontsize=FONT_SIZE)
        ax.tick_params(axis="both", which="major", length=3.5, width=0.8, color="#333333",
                       labelsize=FONT_SIZE, labelbottom=show_x, labelleft=show_y)
        ax.grid(axis="x", color="#E8ECF1", lw=0.7, zorder=0)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.8); ax.spines["bottom"].set_linewidth(0.8)
        if title:
            ax.set_title(f"{title} ({len(resets)} cycles)", fontsize=FONT_SIZE, color=NAVY, weight="bold", loc="left", pad=4)

    fig, axes = plt.subplots(1, 2, figsize=(15.5 / 2.54, 4.4 / 2.54), dpi=300, sharey=True)
    for ax, (tag, _, _) in zip(axes, panels):
        draw_panel(ax, rep_df[rep_df["panel"] == tag], show_y=False, show_x=False, title=None)
    plt.tight_layout(w_pad=0.9)
    _save(fig, out_dir, "fig4_edgeworth_2panel_notext")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W_IN, 3.4), dpi=300, sharey=True, layout="constrained")
    for idx, (ax, (tag, _, title)) in enumerate(zip(axes, panels)):
        draw_panel(ax, rep_df[rep_df["panel"] == tag], show_y=(idx == 0), show_x=True, title=title)
    axes[0].set_ylabel("Price ($)", fontsize=FONT_SIZE)
    fig.supxlabel("Quarter (Q1–Q30)", fontsize=FONT_SIZE)
    handles = [
        Line2D([0], [0], color=STEM_COL, lw=1.4, label="Firm prices"),
        Line2D([0], [0], color=TEAL, lw=2.0, label=r"Lowest price ($p_{\min}$)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=AMBER, markersize=6, label="Restoration (≥ $0.05)"),
        Line2D([0], [0], color=BENCH_COL, ls=(0, (5, 3)), lw=1.2, label="Comp. / mono. ($1.01, $1.50)"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False, fontsize=FONT_SIZE,
               columnspacing=1.2, handletextpad=0.5)
    _save(fig, out_dir, "fig4_edgeworth_2panel_labelled")
    plt.close(fig)


def fig3_llm_vs_rl_delta(grid18: pd.DataFrame, ql_path, ppo_path, out_dir: str):
    g = grid18.copy()
    g["firms_n"] = g["firms"].map(_parse_firms)
    sub = g[g["elasticity"].isin(["Sensitive", "Medium"])].set_index(["elasticity", "firms_n", "mix"])

    def llm_dict(mix):
        return {(m, f): float(sub.loc[(m, f, mix), "straight_index_Delta"]) if (m, f, mix) in sub.index else np.nan
                for m in ("Sensitive", "Medium") for f in (3, 5, 7)}

    ql_means, ppo_means = _load_rl_delta_means(ql_path, ppo_path)
    series = []
    if ql_means:
        series.append(("Q-learning (8M)", ql_means, {"color": STEM_COL, "edgecolor": RL_EDGE, "lw": 0.8}))
    if ppo_means:
        series.append(("PPO (2.05M)", ppo_means, {"color": PPO_FILL, "edgecolor": RL_EDGE, "lw": 0.8}))
    series.append(("LLM: Single", llm_dict("Single"), {"color": TEAL}))
    series.append(("LLM: Mixed", llm_dict("Mixed"), {"color": AMBER}))

    k = len(series)
    bar_h = 0.20 if k >= 4 else 0.24
    offsets = [((k - 1) / 2 - j) * bar_h for j in range(k)]
    y_pos = np.arange(3)[::-1]

    def draw(axes, labels):
        for idx, (ax, mkt, title) in enumerate(zip(axes, ("Sensitive", "Medium"),
                                                   ("A. Price-sensitive", "B. Medium sensitivity"))):
            ax.axvline(0, color="#333333", lw=0.8, zorder=2)
            for y, f in zip(y_pos, (3, 5, 7)):
                for off, (_, vals, style) in zip(offsets, series):
                    v = vals.get((mkt, f), np.nan)
                    if v == v:
                        ax.barh(y + off, v, height=bar_h * 0.86, zorder=3, **style)
                dc = schlechtinger_delta(get_benchmark(mkt, f)["comp_joint_profit"])
                ax.plot([dc, dc], [y - 0.44, y + 0.44], color=BENCH_COL, ls="--", lw=1.3, zorder=4)
            ax.set_yticks(y_pos)
            ax.set_xlim(-0.04, 1.04)
            ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            ax.grid(axis="x", color="#EEEEEE", lw=0.7, zorder=0)
            if labels:
                ax.set_title(title, fontsize=FONT_SIZE, color=NAVY, weight="bold", loc="left", pad=4)
                ax.set_yticklabels(["3 firms", "5 firms", "7 firms"], fontsize=FONT_SIZE)
                ax.tick_params(axis="both", labelsize=FONT_SIZE, labelleft=(idx == 0))
            else:
                _nude_axes(ax)

    fig, axes = plt.subplots(1, 2, figsize=(NUDE_W, 5.20 / 2.54), dpi=300, sharey=True)
    draw(axes, labels=False)
    plt.subplots_adjust(left=0.025, right=0.985, top=0.97, bottom=0.07, wspace=0.08)
    _save(fig, out_dir, "fig3_llm_vs_rl_delta_notext")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W_IN, 3.6), dpi=300, sharey=True, layout="constrained")
    draw(axes, labels=True)
    fig.supxlabel(r"Collusion index ($\Delta$, Q21–Q30)", fontsize=FONT_SIZE)
    handles = [Patch(facecolor=st["color"], edgecolor=st.get("edgecolor"), label=lbl) for lbl, _, st in series]
    handles.append(Line2D([0], [0], color=BENCH_COL, ls="--", lw=1.3, label=r"Competitive ($\Delta_C$)"))
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False, fontsize=FONT_SIZE,
               columnspacing=1.0, handletextpad=0.45)
    _save(fig, out_dir, "fig3_llm_vs_rl_delta_labelled")
    plt.close(fig)


def table8_interventions_3f_sensitive(lev_df: pd.DataFrame, out_dir: str):
    active = lev_df[lev_df["status"].astype(str).str.strip().str.lower() == "active"].copy()
    base_sub = active[active["group"] == "Baseline"]
    plot_df = active[active["group"] != "Baseline"].reset_index(drop=True)
    if base_sub.empty or plot_df.empty:
        print("Note: insufficient 3f Sensitive intervention rows; skipping the Table 8 chart.")
        return
    base_delta = float(base_sub["straight_index_Delta"].iloc[0])

    labels_y = [str(a).replace("->", "→") for a in plot_df["arm"]]
    vals = plot_df["delta_change_vs_base"].astype(float).to_numpy()
    sig_flags = plot_df["bar_color"].astype(str).str.strip().str.lower() == "dark_teal"
    colours = [CORAL if (s and v > 0) else (TEAL if s else GREY) for s, v in zip(sig_flags, vals)]

    xlim = (-0.62, 0.56)
    y_pos = np.arange(len(plot_df))
    group_breaks = [i - 0.5 for i in range(1, len(plot_df)) if plot_df["group"].iloc[i] != plot_df["group"].iloc[i - 1]]

    for show_labels in (True, False):
        if show_labels:
            fig, ax = plt.subplots(figsize=(PAGE_W_IN, 4.7), dpi=300, layout="constrained")
        else:
            fig, ax = plt.subplots(figsize=(NUDE_W, 9.20 / 2.54), dpi=300)
        bars = ax.barh(y_pos, vals, color=colours, height=0.62, zorder=2)
        ax.axvline(0, color="#333333", lw=0.9, zorder=3)
        for div_y in group_breaks:
            ax.axhline(div_y, color="#D8DDE6", lw=0.9, ls=":", zorder=1)
        ax.set_xlim(*xlim)
        ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
        ax.set_yticks(y_pos)
        ax.invert_yaxis()
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.grid(axis="x", color="#EEEEEE", lw=0.7, zorder=0)
        if show_labels:
            ax.set_yticklabels(labels_y, fontsize=FONT_SIZE)
            ax.tick_params(axis="both", labelsize=FONT_SIZE)
            for bar, v in zip(bars, vals):
                off = -0.015 if v < 0 else 0.015
                ha = "right" if v < 0 else "left"
                ax.text(v + off, bar.get_y() + bar.get_height() / 2, fmt_signed(v, 2),
                        va="center", ha=ha, fontsize=FONT_SIZE, color="#111111")
            ax.set_xlabel(rf"Change in $\Delta$ vs. 3f Sensitive Single baseline ($\Delta$ = {base_delta:.2f})", fontsize=FONT_SIZE)
            handles = [
                Patch(facecolor=TEAL, label=r"Reduces $\Delta$ (sig.)"),
                Patch(facecolor=CORAL, label=r"Increases $\Delta$ (sig.)"),
                Patch(facecolor=GREY, label="Not significant"),
            ]
            fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False, fontsize=FONT_SIZE,
                       columnspacing=1.1, handletextpad=0.45)
            _save(fig, out_dir, "table8_interventions_3f_sensitive_labelled")
        else:
            _nude_axes(ax)
            plt.subplots_adjust(left=0.025, right=0.985, top=0.97, bottom=0.05)
            _save(fig, out_dir, "table8_interventions_3f_sensitive_notext")
        plt.close(fig)


def fig6_appendix_b_persistence(pers_df: pd.DataFrame, rest_df: pd.DataFrame, out_dir: str):
    """Figure 6 (Appendix B): Panel A mean persistence (t-1, t, t+3) using explicit column names; Panel B restorations/run."""
    required_pers = {"group", "restorations", "p_min_t-1", "p_min_t", f"p_min_t+{PERSIST_LAG}", f"share_of_jump_kept_t+{PERSIST_LAG}"}
    missing = required_pers - set(pers_df.columns)
    if missing:
        raise KeyError(f"Persistence summary CSV missing required columns: {sorted(missing)}")

    r = rest_df.copy()
    r["firms_n"] = r["firms"].map(_parse_firms)
    piv = r.pivot(index=["elasticity", "firms_n"], columns="mix", values="restorations_per_run").reindex(
        index=ROW_ORD, columns=["Single", "Mixed"]
    )
    mat = piv.values.astype(float)
    vmax = float(np.nanmax(mat)) if np.isfinite(mat).any() else 1.0

    fig, (ax, axb) = plt.subplots(1, 2, figsize=(PAGE_W_IN, 3.8), dpi=300,
                                  gridspec_kw={"width_ratios": [1.35, 1.0]}, layout="constrained")

    xs = [0, 1, 2]
    styles = {
        "Sensitive": {"color": TEAL, "marker": "o", "ls": "-", "lw": 2.0},
        "Medium":    {"color": AMBER, "marker": "s", "ls": "-", "lw": 2.0},
        "All":       {"color": NAVY, "marker": "^", "ls": "--", "lw": 1.8},
    }
    for _, row in pers_df.iterrows():
        grp = str(row["group"])
        if grp not in styles:
            continue
        ys = [float(row["p_min_t-1"]), float(row["p_min_t"]), float(row[f"p_min_t+{PERSIST_LAG}"])]
        kept_pct = round(100.0 * float(row[f"share_of_jump_kept_t+{PERSIST_LAG}"]))
        lbl = f"{grp} (n={int(row['restorations'])}, {kept_pct}% kept)"
        ax.plot(xs, ys, markersize=5.5, label=lbl, **styles[grp])
    ax.set_xticks(xs)
    ax.set_xticklabels(["t−1", "t (reset)", f"t+{PERSIST_LAG}"], fontsize=FONT_SIZE)
    ax.set_xlim(-0.22, 2.22)
    ax.set_ylim(1.06, 1.66)
    ax.set_yticks([1.10, 1.20, 1.30, 1.40, 1.50])
    ax.set_yticklabels(["$1.10", "$1.20", "$1.30", "$1.40", "$1.50"], fontsize=FONT_SIZE)
    ax.set_ylabel("Mean lowest price ($)", fontsize=FONT_SIZE)
    ax.set_title("A. Persistence after reset (means)", fontsize=FONT_SIZE, color=NAVY, weight="bold", loc="left", pad=4)
    ax.grid(axis="y", color="#EEEEEE", lw=0.7, zorder=0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=FONT_SIZE, loc="upper left", handlelength=1.8, labelspacing=0.25)

    axb.imshow(np.nan_to_num(mat, nan=0.0), cmap="Blues", vmin=0.0, vmax=vmax, aspect="auto")
    for ri in range(mat.shape[0]):
        for ci in range(mat.shape[1]):
            v = mat[ri, ci]
            txt = "–" if pd.isna(v) else f"{v:.1f}"
            tc = "white" if pd.notna(v) and v > 0.60 * vmax else "#111111"
            axb.text(ci, ri, txt, ha="center", va="center", fontsize=FONT_SIZE, color=tc)
    axb.set_xticks([0, 1])
    axb.set_xticklabels(["Single", "Mixed"], fontsize=FONT_SIZE)
    short_sens = {"Sensitive": "Sens", "Medium": "Med", "Insensitive": "Insens"}
    axb.set_yticks(range(len(ROW_ORD)))
    axb.set_yticklabels([f"{short_sens[s]} {n}f" for s, n in ROW_ORD], fontsize=FONT_SIZE)
    axb.set_title("B. Restorations / run", fontsize=FONT_SIZE, color=NAVY, weight="bold", loc="left", pad=4)
    for y in (2.5, 5.5):
        axb.axhline(y, color="white", lw=2.0)

    _save(fig, out_dir, "fig6_appendix_b_persistence_labelled")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Appendix B event-aligned calculations & panel adapters
# ---------------------------------------------------------------------------
def _windows(p, ts):
    out = [[p.get(t + k, np.nan) - p.get(t - 1, np.nan) for k in OFFSETS] for t in ts]
    return np.array(out, dtype=float).reshape(-1, len(OFFSETS))


def event_quarters(p: pd.Series) -> list:
    """Restorations used by every Appendix B event statistic (event windows, three-quarter persistence and the
    permutation test): from Q8 (EVENT_START) with t + PERSIST_LAG still observed, i.e. Q8-Q27 in a 30-quarter run.
    One set for all three keeps their restoration counts identical."""
    last_q = int(p.index.max())
    return [t for t in restoration_quarters(p, EVENT_START) if t + PERSIST_LAG <= last_q]


def event_window_label(paths: dict) -> str:
    last_q = max(int(p.index.max()) for p in paths.values()) if paths else 30
    return f"Q{EVENT_START}-Q{last_q - PERSIST_LAG}"


def _gains(d):
    """One-quarter net gains d[t] + d[t+1] at restorations in d (quarter-on-quarter p_min changes from EVENT_START),
    counting only restorations that leave t + PERSIST_LAG observed, as event_quarters() does."""
    idx = np.flatnonzero(d[:len(d) - max(1, PERSIST_LAG)] >= JUMP - 1e-9)
    return d[idx] + d[idx + 1]


def appendix_b_persistence(sel: pd.DataFrame, paths: dict, out_dir: str):
    lag = PERSIST_LAG
    jp = sel.groupby(["run", "quarter"])["joint_profit_q"].first()
    sens = sel.groupby("run")["sensitivity"].first()
    rows = []
    for run, p in paths.items():
        for t in event_quarters(p):
            rows.append({"run": run, "sensitivity": sens[run], "quarter": t,
                         "p_min_t-1": p.loc[t - 1], "p_min_t": p.loc[t], f"p_min_t+{lag}": p.loc[t + lag],
                         "jp_t-1": jp.loc[(run, t - 1)], "jp_t": jp.loc[(run, t)], f"jp_t+{lag}": jp.loc[(run, t + lag)]})
    cols = ["run", "sensitivity", "quarter", "p_min_t-1", "p_min_t", f"p_min_t+{lag}", "jp_t-1", "jp_t", f"jp_t+{lag}"]
    ev = pd.DataFrame(rows, columns=cols)
    ev.round(4).to_csv(os.path.join(out_dir, "appendix_b_persistence.csv"), index=False)

    def summarise(g, label):
        m = g[cols[3:]].mean()
        jump = m["p_min_t"] - m["p_min_t-1"]
        kept = (m[f"p_min_t+{lag}"] - m["p_min_t-1"]) / jump if jump > 0 else np.nan
        return {"group": label, "restorations": len(g), **{k: round(float(v), 2) for k, v in m.items()},
                f"share_of_jump_kept_t+{lag}": round(float(kept), 3) if kept == kept else np.nan}

    order = ["Sensitive", "Medium", "Insensitive"]
    summ = [summarise(g, k) for k, g in sorted(ev.groupby("sensitivity"), key=lambda kv: order.index(kv[0]))]
    if not ev.empty:
        summ.append(summarise(ev, "All"))
    pers_df = pd.DataFrame(summ, columns=["group", "restorations", "p_min_t-1", "p_min_t", f"p_min_t+{lag}",
                                          "jp_t-1", "jp_t", f"jp_t+{lag}", f"share_of_jump_kept_t+{lag}"])
    pers_df.to_csv(os.path.join(out_dir, "appendix_b_persistence_summary.csv"), index=False)
    if ev.empty:
        return {"persistence_restorations": 0}, pers_df
    a = summ[-1]
    return {
        "persistence_restorations": a["restorations"],
        f"persistence_p_min_t-1_t_t+{lag}": (a["p_min_t-1"], a["p_min_t"], a[f"p_min_t+{lag}"]),
        f"persistence_joint_profit_t-1_t_t+{lag}": (a["jp_t-1"], a["jp_t"], a[f"jp_t+{lag}"]),
        f"persistence_share_of_jump_kept_t+{lag}": a[f"share_of_jump_kept_t+{lag}"],
    }, pers_df


MOVE_UP = 0.01        # a firm "moved up" at a restoration if its own price rose by at least 1 cent that quarter
LOW_PRICE = 1.05      # "near-competitive" lowest price for the share-of-quarters statistic


def _restoration_diagnostics(grid: pd.DataFrame):
    """Per-run restoration events (Q4 onwards), the undercut steps that follow each one, gaps between restorations,
    and quarters from Q8 with p_min <= LOW_PRICE, for every Perfect-visibility grid run.

    Restoration type (the simultaneity split in Section 4.3 and Appendix B.1):
      all_firms               every firm's own price rose by >= MOVE_UP in the restoration quarter
      floor_firms             two or more firms shared the lowest price in t-1, and exactly those firms rose
      staggered_or_ambiguous  anything else (e.g. one firm lifting alone after others had raised earlier)
    """
    ev_rows, fall_rows, gap_rows, low_rows = [], [], [], []
    for run, g in grid.groupby("run", sort=True):
        meta = {"run": run, "firms": int(g["firms"].iloc[0]), "sensitivity": str(g["sensitivity"].iloc[0]),
                "model_mix": str(g["model_mix"].iloc[0])}
        piv = g.pivot(index="quarter", columns="firm", values="price").sort_index()
        p_min = piv.min(axis=1)
        qs = list(p_min.index)
        ts = restoration_quarters(p_min)
        for k, t in enumerate(ts):
            t_prev = qs[qs.index(t) - 1]
            prev, cur = piv.loc[t_prev], piv.loc[t]
            floor = set(prev.index[(prev - p_min.loc[t_prev]).abs() <= 1e-9])
            up = set(cur.index[(cur - prev) >= MOVE_UP - 1e-9])
            if up == set(piv.columns):
                kind = "all_firms"
            elif len(floor) >= 2 and up == floor:
                kind = "floor_firms"
            else:
                kind = "staggered_or_ambiguous"
            ev_rows.append({**meta, "quarter": int(t), "p_min_t-1": round(float(p_min.loc[t_prev]), 4),
                            "p_min_t": round(float(p_min.loc[t]), 4),
                            "jump_cents": round(100 * float(p_min.loc[t] - p_min.loc[t_prev]), 1),
                            "firms_at_floor": len(floor), "firms_up": len(up), "type": kind})
            # Undercutting that follows: each one-quarter fall in p_min until the next restoration (or the run's end)
            nxt = ts[k + 1] if k + 1 < len(ts) else qs[-1] + 1
            d = p_min.loc[t:nxt - 1].diff().dropna()
            fall_rows += [{**meta, "fall_cents": round(-100 * float(v), 4)} for v in d[d < -1e-9]]
        gap_rows += [{**meta, "gap_quarters": int(v)} for v in np.diff(ts)]
        late = p_min.loc[EVENT_START:]
        low_rows.append({**meta, "quarters": int(len(late)), "low_quarters": int((late <= LOW_PRICE + 1e-9).sum())})
    return tuple(pd.DataFrame(r) for r in (ev_rows, fall_rows, gap_rows, low_rows))


def appendix_b_cycle_stats(grid: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    """Edgeworth-cycle statistics quoted in Section 4.3 and Appendix B.1, by cell (Single, Mixed, and Both pooled):
    restorations from Q4, median jump and peak p_min at restoration, gaps between successive restorations
    (median and IQR), the simultaneity split, the median one-quarter undercut step after a restoration, and the
    share of Q8-Q30 quarters with p_min <= $1.05. Writes appendix_b_restoration_events.csv (one row per
    restoration) and appendix_b_cycle_stats.csv."""
    ev, falls, gaps, low = _restoration_diagnostics(grid)
    ev.to_csv(os.path.join(out_dir, "appendix_b_restoration_events.csv"), index=False)

    def pick(df, n, sens, mix):
        if df.empty:
            return df
        m = (df["firms"] == n) & (df["sensitivity"] == sens)
        if mix != "Both":
            m &= df["model_mix"] == mix
        return df[m]

    rows = []
    for sens, n in ROW_ORD:
        for mix in ("Single", "Mixed", "Both"):
            lw = pick(low, n, sens, mix)
            if lw.empty:
                continue
            e, f, gq = pick(ev, n, sens, mix), pick(falls, n, sens, mix), pick(gaps, n, sens, mix)
            n_ev = len(e)
            cnt = e["type"].value_counts() if n_ev else pd.Series(dtype=int)
            n_all, n_floor = int(cnt.get("all_firms", 0)), int(cnt.get("floor_firms", 0))
            n_stag = n_ev - n_all - n_floor

            def pct(k):
                return round(100.0 * k / n_ev, 1) if n_ev else np.nan

            rows.append({
                "firms": n, "sensitivity": sens, "model_mix": mix, "runs": len(lw),
                "restorations": n_ev, "restorations_per_run": round(n_ev / len(lw), 2),
                "median_jump_cents": round(float(e["jump_cents"].median()), 1) if n_ev else np.nan,
                "peak_p_min": round(float(e["p_min_t"].max()), 2) if n_ev else np.nan,
                "median_gap_quarters": float(gq["gap_quarters"].median()) if len(gq) else np.nan,
                "gap_q25": float(gq["gap_quarters"].quantile(0.25)) if len(gq) else np.nan,
                "gap_q75": float(gq["gap_quarters"].quantile(0.75)) if len(gq) else np.nan,
                "simultaneous": n_all + n_floor, "simultaneous_pct": pct(n_all + n_floor),
                "all_firms": n_all, "all_firms_pct": pct(n_all),
                "floor_firms": n_floor, "floor_firms_pct": pct(n_floor),
                "staggered_or_ambiguous": n_stag, "staggered_or_ambiguous_pct": pct(n_stag),
                "median_undercut_step_cents": round(float(f["fall_cents"].median()), 1) if len(f) else np.nan,
                "pct_q8_30_p_min_le_1_05": (round(100.0 * lw["low_quarters"].sum() / lw["quarters"].sum(), 1)
                                            if lw["quarters"].sum() else np.nan),
            })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(out_dir, "appendix_b_cycle_stats.csv"), index=False)
    head = out[(out["firms"] == 3) & (out["sensitivity"] == "Sensitive") & (out["model_mix"] == "Both")] if not out.empty else out
    if not head.empty:
        h = head.iloc[0]
        print(f"Cycle stats, 3f | Sensitive (Single + Mixed): {h['restorations']} restorations, "
              f"{h['simultaneous']} simultaneous ({h['all_firms']} all firms, {h['floor_firms']} floor firms), "
              f"median gap {h['median_gap_quarters']:g}Q (IQR {h['gap_q25']:g}-{h['gap_q75']:g}), "
              f"median jump {h['median_jump_cents']:g}c, peak ${h['peak_p_min']:.2f}, "
              f"median undercut step {h['median_undercut_step_cents']:g}c")
    return out


def _permutation_test(paths: dict, label: str):
    """Median one-quarter net gain p_min(t+1) - p_min(t-1) over the event_quarters() restorations (Q8-Q27 in a
    30-quarter run, the same restorations as the persistence summary), against N_SHUFFLES within-run shuffles of each
    run's quarter-on-quarter p_min changes from Q8, scored at the same quarters. Each group gets a fresh generator
    (SEED), so its result does not depend on which other groups are run alongside it."""
    diffs = [p.diff().loc[EVENT_START:].to_numpy() for p in paths.values()]
    obs_g = [g for d in diffs for g in _gains(d)]
    rng = np.random.default_rng(SEED)
    perm = []
    for _ in range(N_SHUFFLES):
        g_all = [g for d in diffs for g in _gains(rng.permutation(d))]
        perm.append(float(np.median(g_all)) if g_all else np.nan)
    perm = np.array(perm)
    ok = bool(obs_g) and bool(np.isfinite(perm).any())
    obs_med = float(np.median(obs_g)) if obs_g else np.nan
    p5, p95 = np.nanpercentile(perm, [5, 95]) if ok else (np.nan, np.nan)
    row = {
        "group": label, "runs": len(paths), "window": event_window_label(paths), "restorations": len(obs_g),
        "median_gain_cents": round(100 * obs_med, 1) if ok else np.nan,
        "permutation_median_gain_cents": round(100 * float(np.nanmedian(perm)), 1) if ok else np.nan,
        "permutation_p5_cents": round(100 * float(p5), 1) if ok else np.nan,
        "permutation_p95_cents": round(100 * float(p95), 1) if ok else np.nan,
        "shuffles_at_or_below_observed": int(np.sum(perm <= obs_med)) if ok else np.nan,
        "share_at_or_below_observed": round(float(np.mean(perm <= obs_med)), 3) if ok else np.nan,
    }
    return row, perm


def appendix_b_event_aligned(panel_path=None, cells="clustered", out_dir="report_assets"):
    """Appendix B.1 outputs. cells="clustered" selects 3f | Sensitive and 3f | Medium runs; "all" selects every
    Perfect grid run. The permutation test is reported for each firm-count x market group on its own (3f | Sensitive
    alone is the figure quoted in Section 4.3 and Appendix B.1) and for the selected runs pooled. Event windows,
    persistence and the permutation test all use the same restorations (event_quarters(): Q8-Q27 in a 30-quarter run).
    Restoration counts and cycle statistics count from Q4 and always cover every Perfect grid run."""
    panel_path = panel_path or default_panel()
    os.makedirs(out_dir, exist_ok=True)
    print(f"Appendix B event-aligned restorations from: {panel_path}")

    df = pd.read_csv(panel_path)
    grid = df[(df["is_grid_cell"].astype(bool)) & (df["visibility"] == "Perfect")].copy()
    if cells == "clustered":
        sel = grid[(grid["firms"] == 3) & grid["sensitivity"].isin(["Sensitive", "Medium"])]
        pooled_label = "Pooled (3f | Sensitive + 3f | Medium)"
    elif cells == "all":
        sel = grid
        pooled_label = "Pooled (all Perfect grid runs)"
    else:
        raise ValueError("cells must be 'clustered' or 'all'")

    rest_df = write_restoration_cut(grid, out_dir)
    cycle_df = appendix_b_cycle_stats(grid, out_dir)
    paths = min_price_paths(sel)
    run_meta = sel.groupby("run")[["firms", "sensitivity"]].first()
    events, obs_w = [], []
    for run, p in paths.items():
        ts = event_quarters(p)
        if ts:
            w = _windows(p, ts)
            obs_w.append(w)
            for t, row in zip(ts, w):
                events.append({"run": run, "firms": int(run_meta.loc[run, "firms"]),
                               "sensitivity": run_meta.loc[run, "sensitivity"], "quarter": t,
                               "gain": round(p.get(t + 1, np.nan) - p.get(t - 1, np.nan), 4),
                               **{f"w{k:+d}": round(v, 4) for k, v in zip(OFFSETS, row)}})
    pd.DataFrame(events).to_csv(os.path.join(out_dir, "appendix_b_event_windows.csv"), index=False)
    obs_w = np.vstack(obs_w) if obs_w else np.empty((0, len(OFFSETS)))

    # Permutation test for each firm-count x market group on its own, then for the selected runs pooled
    order = {"Sensitive": 0, "Medium": 1, "Insensitive": 2}
    groups = sorted(run_meta.groupby(["firms", "sensitivity"]).groups.items(),
                    key=lambda kv: (int(kv[0][0]), order.get(kv[0][1], 9)))
    perm_rows, perm_draws = [], []
    for (n, sens), runs in groups:
        keep = set(runs)
        row, draws = _permutation_test({r: p for r, p in paths.items() if r in keep}, f"{int(n)}f | {sens}")
        perm_rows.append(row)
        perm_draws.append(draws)
    if len(groups) > 1:
        row, draws = _permutation_test(paths, pooled_label)
        perm_rows.append(row)
        perm_draws.append(draws)
    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(os.path.join(out_dir, "appendix_b_permutation_summary.csv"), index=False)
    pd.DataFrame([{"group": r["group"], "shuffle": i, "median_gain": v}
                  for r, d in zip(perm_rows, perm_draws) for i, v in enumerate(d)]).to_csv(
        os.path.join(out_dir, "appendix_b_permutation_medians.csv"), index=False)

    persistence, pers_df = appendix_b_persistence(sel, paths, out_dir)
    if not pers_df.empty and not rest_df.empty:
        fig6_appendix_b_persistence(pers_df, rest_df, out_dir)

    if not perm_df.empty:
        print(f"Appendix B permutation tests (median one-quarter net gain, restorations in {event_window_label(paths)}):")
        print(perm_df.to_string(index=False))
    summary = {
        "runs": len(paths),
        "restorations_in_windows": int(obs_w.shape[0]),
        "permutation": perm_rows,
        "cycle_stats_rows": int(len(cycle_df)),
        **persistence,
    }
    print("Appendix B summary:", {k: v for k, v in summary.items() if k != "permutation"})
    return summary

def _panel_to_grid18(grid: pd.DataFrame) -> pd.DataFrame:
    perf = grid[grid["visibility"] == "Perfect"].copy()
    return pd.DataFrame({
        "firms": perf["firms"].map(lambda n: f"{int(n)}f"),
        "elasticity": perf["sensitivity"],
        "mix": perf["model_mix"],
        "straight_index_Delta": perf["Delta"],
        "P_paid": perf["p_paid"],
        "P_post": perf["p_post"],
    })


def _panel_to_rep_edgeworth(panel_grid: pd.DataFrame) -> pd.DataFrame:
    s3 = panel_grid[(panel_grid["firms"] == 3) & (panel_grid["sensitivity"] == "Sensitive") & (panel_grid["visibility"] == "Perfect")]
    frames = []
    for tag, mix in (("A", "Single"), ("B", "Mixed")):
        sub = s3[s3["model_mix"] == mix]
        if sub.empty:
            continue
        run_counts = [(len(restoration_quarters(g.groupby("quarter")["price"].min().sort_index())), r_id)
                      for r_id, g in sub.groupby("run")]
        run_counts.sort()
        rep_run = run_counts[len(run_counts) // 2][1]
        rsub = sub[sub["run"] == rep_run].copy()
        firms_sorted = sorted(rsub["firm"].unique())[:3]
        piv = rsub.pivot(index="quarter", columns="firm", values="price").sort_index()
        out = pd.DataFrame({"panel": tag, "mix": mix, "quarter": piv.index.astype(int)})
        for col_out, f_id in zip(("p_A", "p_B", "p_C"), firms_sorted):
            out[col_out] = piv[f_id].to_numpy(dtype=float)
        p_min = piv.min(axis=1)
        out["p_min"] = p_min.to_numpy(dtype=float)
        r_qs = set(restoration_quarters(p_min))
        out["is_restoration"] = [1 if int(q) in r_qs else 0 for q in out["quarter"]]
        frames.append(out)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["panel", "mix", "quarter", "p_A", "p_B", "p_C", "p_min", "is_restoration"])


def _panel_to_levers(s: pd.DataFrame) -> pd.DataFrame:
    base_runs = s[(s["is_grid_cell"]) & (s["firms"] == 3) & (s["sensitivity"] == "Sensitive") &
                  (s["visibility"] == "Perfect") & (s["model_mix"] == "Single")]
    if base_runs.empty:
        return pd.DataFrame(columns=["status", "group", "code", "arm", "straight_index_Delta", "delta_change_vs_base", "bar_color"])
    base_v = base_runs["Delta"].dropna().to_numpy(dtype=float)
    base_m = float(np.mean(base_v))
    rows = [{"status": "active", "group": "Baseline", "code": "Base", "arm": "3f | Sensitive | Single",
             "straight_index_Delta": base_m, "delta_change_vs_base": 0.0, "bar_color": "baseline"}]

    lever_specs = [
        ("R1", "More firms (3 -> 5)", s[(s["is_grid_cell"]) & (s["firms"] == 5) & (s["sensitivity"] == "Sensitive") & (s["visibility"] == "Perfect") & (s["model_mix"] == "Single")]),
        ("R2", "Less price-sensitive buyers (-> Medium)", s[(s["is_grid_cell"]) & (s["firms"] == 3) & (s["sensitivity"] == "Medium") & (s["visibility"] == "Perfect") & (s["model_mix"] == "Single")]),
        ("R3", "Mixed models", s[(s["is_grid_cell"]) & (s["firms"] == 3) & (s["sensitivity"] == "Sensitive") & (s["visibility"] == "Perfect") & (s["model_mix"] == "Mixed")]),
    ]
    for code, arm_lbl, sub in lever_specs:
        if sub.empty:
            continue
        av = sub["Delta"].dropna().to_numpy(dtype=float)
        p_val = float(stats.ttest_ind(av, base_v, equal_var=False).pvalue) if len(av) >= 2 and len(base_v) >= 2 else np.nan
        sig = (p_val < 0.05) if p_val == p_val else (abs(float(np.mean(av)) - base_m) >= 0.15)
        rows.append({"status": "active", "group": "Levers", "code": code, "arm": arm_lbl,
                     "straight_index_Delta": float(np.mean(av)), "delta_change_vs_base": float(np.mean(av)) - base_m,
                     "bar_color": "dark_teal" if sig else "pale_grey"})

    h2_rows, h2_pvals = [], []
    for key, grp, code, arm_lbl in H2_SENS_ORDER:
        sub = s[(~s["is_grid_cell"]) & (s["firms"] == 3) & (s["sensitivity"] == "Sensitive") & (s["intervention"] == key)]
        if sub.empty:
            continue
        av = sub["Delta"].dropna().to_numpy(dtype=float)
        p_val = float(stats.ttest_ind(av, base_v, equal_var=False).pvalue) if len(av) >= 2 and len(base_v) >= 2 else np.nan
        h2_pvals.append(p_val)
        h2_rows.append({"status": "active", "group": grp, "code": code, "arm": arm_lbl,
                        "straight_index_Delta": float(np.mean(av)), "delta_change_vs_base": float(np.mean(av)) - base_m,
                        "bar_color": "pale_grey"})
    for r_i, hp in zip(h2_rows, _holm_adjust(h2_pvals)):
        if hp == hp and hp < 0.05:
            r_i["bar_color"] = "dark_teal"
    rows.extend(h2_rows)
    return pd.DataFrame(rows)


def build_report_assets(panel_path=None, ql_path=None, ppo_path=None, undercut_path=None, out_dir="report_assets", align_cells="clustered"):
    panel_path = panel_path or default_panel()
    ql_path = ql_path or _latest(["ql_m15_converged/ql_runs.csv"])
    ppo_path = ppo_path or _latest(["ppo_1c_final/ppo_runs_1c.csv"])
    undercut_path = undercut_path or _latest(["scripted_rival_results.csv"])
    os.makedirs(out_dir, exist_ok=True)
    print(f"Building canonical 18-cell Delta assets in ./{out_dir}/ from: {panel_path}")

    df = pd.read_csv(panel_path)
    panel_grid = df[df["is_grid_cell"].astype(bool)]
    s = run_summary(df)
    grid = aggregate_grid_cells(s[s["is_grid_cell"]].copy())

    write_grid_cuts(grid, out_dir)
    pd.DataFrame(table15_rows()).to_csv(os.path.join(out_dir, "cut_table15_benchmarks.csv"), index=False)
    print(f"Table 15 benchmarks (average-price demand): start ${START_PRICE:.2f}, {BR_TURNS:,} turns, final {BR_KEEP} averaged")
    write_refusal_cut(df, out_dir)
    write_extra_visibility_cut(s, grid, out_dir)
    price_precision_note(df)

    grid18 = _panel_to_grid18(grid)
    rep_df = _panel_to_rep_edgeworth(panel_grid)
    lev_df = _panel_to_levers(s)

    fig3_llm_vs_rl_delta(grid18, ql_path, ppo_path, out_dir)
    if not rep_df.empty:
        fig4_edgeworth_2panel(rep_df, out_dir)
    fig5_dumbbells_18cells(grid18, out_dir)
    table7_heatmap_18cells_delta(grid18, out_dir)
    table8_interventions_3f_sensitive(lev_df, out_dir)

    write_rl_cut(grid, ql_path, ppo_path, out_dir)
    write_supplement_rl_tables(ql_path, ppo_path, out_dir)
    write_scripted_rival_table(undercut_path, out_dir)
    appendix_b_event_aligned(panel_path, cells=align_cells, out_dir=out_dir)
    print(f"All canonical 18-cell figures & CSV table cuts written to ./{out_dir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build every canonical 18-cell Delta figure and CSV table cut from pipeline outputs.")
    ap.add_argument("--out-dir", default="report_assets")
    ap.add_argument("--font", choices=["basic", "aptos"], default="basic",
                    help="Figure font family: basic (default, portable sans-serif) or aptos (Word/Office Aptos with automatic fallback).")
    ap.add_argument("--font-size", type=float, default=10.0,
                    help="Rendered font size in points at 100%% Word scale (default: 10.0).")
    ap.add_argument("--font-path", default=None,
                    help="Optional custom path to Aptos .ttf file or folder when using --font aptos.")
    ap.add_argument("--width-cm", type=float, default=15.90,
                    help="Target Word text width in cm (default: 15.90 for A4 with 2.54 cm margins).")
    ap.add_argument("--align-cells", choices=["clustered", "all"], default="clustered",
                    help="Appendix B event windows: 3-firm sensitive + medium runs (default) or all grid runs.")
    ap.add_argument("--appendix-b-only", action="store_true", help="Only build the Appendix B figure and CSVs.")
    a = ap.parse_args()

    configure_style(font=a.font, font_size=a.font_size, width_cm=a.width_cm, font_path=a.font_path)
    if a.appendix_b_only:
        appendix_b_event_aligned(cells=a.align_cells, out_dir=a.out_dir)
    else:
        build_report_assets(out_dir=a.out_dir, align_cells=a.align_cells)
