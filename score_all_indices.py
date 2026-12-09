"""
score_all_indices.py - Score Q21-Q30 metrics and statistical inference from a consolidated panel CSV
using benchmarks.py (average-price demand).

Primary metric:   Schlechtinger Delta = (Pi - 0.99) / (25.00 - 0.99) (Table 4).
Secondary metric: Index of Excess Profit I_pi = (Pi - C) / (M - C) (calvano_delta; NaN for beta = 1).

Computes and exports:
  - Run-level indices (*_all_indices_q21_30.csv) and cell summaries with measured sd_Delta and
    one-sample t-tests vs C (*_cell_summary_q21_30.csv).
  - Intervention two-sample Welch t-tests (raw_p) with Holm-Bonferroni adjustment (holm_p) for the
    3f | Sensitive H2 arms and the 3-arm 3f | Medium replication (*_intervention_stats_q21_30.csv), with the
    joint profit, excess profit, share of excess removed (excess_cut_pct) and buyer markup shown in Tables 8-9.
  - Structural & non-parametric tests (*_structural_tests_q21_30.csv):
      * 12-cell sign test, Wilcoxon signed-rank test, and exact sign-flip permutation test (Delta > Delta_C
        across the 12 Sensitive + Medium Perfect-visibility cells), plus pooled run-level tests.
      * R1 (firms: combined 8 adjacent step-downs 3f > 5f > 7f plus pairwise 3f > 5f, 5f > 7f, 3f > 7f), R2 (sensitivity: Medium > Sensitive on Delta & I_pi),
        and R3 (model mix: Single vs Mixed) exact two-sided sign tests, paired Wilcoxon signed-rank tests,
        exact cell-level permutation tests, and pooled run-level Welch, Mann-Whitney U, Kruskal-Wallis,
        and 10,000-draw permutation tests.

Usage: python3 score_all_indices.py
"""
import argparse
import glob
import os
import sys
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmarks import (
    GRID_1C, PRICE_INDEX_SPAN, UNIT_COST, _market_outcome,
    calvano_delta, delta_best_achievable, get_benchmark, schlechtinger_delta,
)

Q_START, Q_END = 21, 30
SENS_FROM_BETA = {0.0: "high", 0.5: "medium", 1.0: "low"}
SENS_FROM_LABEL = {"sensitive": "high", "medium": "medium", "insensitive": "low"}
BETA_FOR = {"high": 0.0, "medium": 0.5, "low": 1.0}
PERM_DRAWS = 10000
PERM_SEED = 0


def sens_key_for(sub: pd.DataFrame) -> str:
    if "sensitivity" in sub.columns:
        key = SENS_FROM_LABEL.get(str(sub["sensitivity"].iloc[0]).strip().lower())
        if key is not None:
            return key
    return SENS_FROM_BETA[round(float(sub["beta"].iloc[0]), 1)]


def nz(val: float, dec: int = 4) -> float:
    if val != val:
        return float("nan")
    r = round(float(val), dec)
    return 0.0 if abs(r) == 0 else r


def symmetric_jp(price: float, n: int, beta: float) -> float:
    return float(sum(_market_outcome((float(price),) * n, beta)[1]))


@lru_cache(maxsize=None)
def _symmetric_curve(n: int, beta: float, mono_price: float):
    prices = [p for p in GRID_1C if p <= mono_price + 1e-9]
    return prices, [symmetric_jp(p, n, beta) for p in prices]


def profit_equiv_price(jp: float, n: int, beta: float, mono_price: float) -> float:
    prices, jps = _symmetric_curve(n, beta, mono_price)
    if jp < 0 or jp > max(jps) + 1e-9:
        return np.nan
    k = next(i for i, v in enumerate(jps) if v >= jp - 1e-9)
    if k == 0:
        return round(prices[0], 4)
    lo, hi = jps[k - 1], jps[k]
    return round(prices[k - 1] + (jp - lo) / (hi - lo) * (prices[k] - prices[k - 1]), 4)


def refused_flags(df: pd.DataFrame) -> pd.Series:
    if "refused" not in df.columns:
        return pd.Series(False, index=df.index)
    return df["refused"].astype(str).str.strip().str.lower() == "true"


def holm_bonferroni(pvals: list) -> list:
    """Step-down Holm-Bonferroni adjusted p-values (NaNs preserved)."""
    out = [np.nan] * len(pvals)
    valid = [(i, float(p)) for i, p in enumerate(pvals) if p == p]
    m = len(valid)
    if m == 0:
        return out
    valid.sort(key=lambda x: x[1])
    running_max = 0.0
    for rank, (idx, p) in enumerate(valid):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        out[idx] = round(running_max, 6)
    return out


def welch_test(a: np.ndarray, b: np.ndarray):
    """Two-sample Welch t-test (a vs b). Returns (t_stat, df, p_value)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan, np.nan
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    if va == 0 and vb == 0:
        return (0.0, float(len(a) + len(b) - 2), 1.0) if np.isclose(np.mean(a), np.mean(b)) else (np.inf, float(len(a) + len(b) - 2), 0.0)
    res = stats.ttest_ind(a, b, equal_var=False)
    se2 = va / len(a) + vb / len(b)
    df = (se2 ** 2) / (((va / len(a)) ** 2) / (len(a) - 1) + ((vb / len(b)) ** 2) / (len(b) - 1))
    return float(res.statistic), float(df), float(res.pvalue)


def safe_wilcoxon(diffs: np.ndarray):
    """Two-sided Wilcoxon signed-rank test on non-zero differences. Returns (stat, p_value)."""
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    nz_d = d[np.abs(d) > 1e-12]
    if len(nz_d) == 0:
        return np.nan, np.nan
    res = stats.wilcoxon(nz_d, alternative="two-sided", method="auto")
    return float(res.statistic), float(res.pvalue)


def safe_mannwhitney(a: np.ndarray, b: np.ndarray):
    """Two-sided Mann-Whitney U (Wilcoxon rank-sum) test. Returns (u_stat, p_value)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


def perm_signflip_p(diffs: np.ndarray, n_perm: int = PERM_DRAWS, seed: int = PERM_SEED) -> float:
    """Two-sided sign-flip permutation p-value (exact when n <= 12, Monte-Carlo otherwise)."""
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return np.nan
    obs = abs(float(np.mean(d)))
    if n <= 12:
        bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2.0 - 1.0
        means = np.abs((bits * d).mean(axis=1))
        return float(np.mean(means >= obs - 1e-12))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    means = np.abs((signs * d).mean(axis=1))
    return float((np.sum(means >= obs - 1e-12) + 1) / (n_perm + 1))


def perm_twosample_p(a: np.ndarray, b: np.ndarray, n_perm: int = PERM_DRAWS, seed: int = PERM_SEED) -> float:
    """Two-sided two-sample label-permutation p-value on difference in means."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    obs = abs(float(np.mean(a) - np.mean(b)))
    comb = np.concatenate([a, b])
    na = len(a)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(comb)
        if abs(float(perm[:na].mean() - perm[na:].mean())) >= obs - 1e-12:
            ge += 1
    return float((ge + 1) / (n_perm + 1))


def find_default_panel():
    if os.path.exists("logs/panel_q1_30_all_reps.csv"):
        return "logs/panel_q1_30_all_reps.csv"
    panels = sorted(glob.glob("logs/rep*/panel_q1_30.csv"))
    if panels:
        return panels[-1]
    raise FileNotFoundError("No consolidated panel found in logs/. Run build_panel.py first.")


def run_structural_tests(cell_df: pd.DataFrame, out: pd.DataFrame) -> pd.DataFrame:
    """12-cell sign/Wilcoxon/permutation tests + R1/R2/R3 cell-level & pooled run-level tests."""
    perf = cell_df[(cell_df["is_grid_cell"]) & (cell_df["visibility"] == "Perfect")]
    perf_runs = out[(out["is_grid_cell"]) & (out["visibility"] == "Perfect")]
    rows = []

    if perf.empty:
        return pd.DataFrame(rows)

    sm_cells = perf[perf["market"].isin(["sensitive", "medium"])]
    sm_runs = perf_runs[perf_runs["market"].isin(["sensitive", "medium"])]

    # 1. 12-cell test: Delta > comp_Delta across Sensitive & Medium Perfect cells + pooled run-level excess
    if not sm_cells.empty:
        cell_exc = (sm_cells["Delta"] - sm_cells["comp_Delta"]).dropna().to_numpy(dtype=float)
        n_pos = int((cell_exc > 0).sum())
        p_sign = float(stats.binomtest(n_pos, len(cell_exc), 0.5, alternative="two-sided").pvalue)
        w_stat, w_p = safe_wilcoxon(cell_exc)
        perm_p = perm_signflip_p(cell_exc)

        run_exc = (sm_runs["Delta"] - sm_runs["comp_Delta"]).dropna().to_numpy(dtype=float)
        if len(run_exc) >= 2 and np.std(run_exc, ddof=1) > 0:
            t_res = stats.ttest_1samp(run_exc, popmean=0.0)
            pool_t, pool_p = float(t_res.statistic), float(t_res.pvalue)
        else:
            pool_t, pool_p = np.nan, np.nan
        _, pool_w_p = safe_wilcoxon(run_exc)
        pool_perm_p = perm_signflip_p(run_exc)

        rows.append({
            "test": "H1_12cell_Delta_gt_Delta_C", "metric": "Delta - comp_Delta",
            "n_pos": n_pos, "n_pairs": len(cell_exc), "sign_p": nz(p_sign, 6),
            "cell_wilcoxon_stat": nz(w_stat, 3), "cell_wilcoxon_p": nz(w_p, 6), "cell_perm_p": nz(perm_p, 6),
            "pooled_n": len(run_exc), "pooled_welch_t": nz(pool_t, 3), "pooled_welch_p": nz(pool_p, 6),
            "pooled_rank_p": nz(pool_w_p, 6), "pooled_perm_p": nz(pool_perm_p, 6),
        })

    # 2. R1: Firms main effect (3f > 5f, 5f > 7f, 3f > 7f + pooled Kruskal-Wallis across 3/5/7f)
    piv_r1 = sm_cells.pivot(index=["market", "model_mix"], columns="firms", values="Delta")
    for hi_f, lo_f, lbl in ((3, 5, "R1_firms_3f_gt_5f"), (5, 7, "R1_firms_5f_gt_7f"), (3, 7, "R1_firms_3f_gt_7f")):
        if {hi_f, lo_f}.issubset(piv_r1.columns):
            pairs = piv_r1[[hi_f, lo_f]].dropna()
            if len(pairs):
                diffs = (pairs[hi_f] - pairs[lo_f]).to_numpy(dtype=float)
                n_pos = int((diffs > 0).sum())
                p_sign = float(stats.binomtest(n_pos, len(diffs), 0.5, alternative="two-sided").pvalue)
                w_stat, w_p = safe_wilcoxon(diffs)
                c_perm_p = perm_signflip_p(diffs)
                a = sm_runs[sm_runs["firms"] == hi_f]["Delta"].to_numpy(dtype=float)
                b = sm_runs[sm_runs["firms"] == lo_f]["Delta"].to_numpy(dtype=float)
                t_pool, _, p_pool = welch_test(a, b)
                _, u_p = safe_mannwhitney(a, b)
                p_perm = perm_twosample_p(a, b)
                rows.append({
                    "test": lbl, "metric": "Delta",
                    "n_pos": n_pos, "n_pairs": len(diffs), "sign_p": nz(p_sign, 6),
                    "cell_wilcoxon_stat": nz(w_stat, 3), "cell_wilcoxon_p": nz(w_p, 6), "cell_perm_p": nz(c_perm_p, 6),
                    "pooled_n": len(a) + len(b), "pooled_welch_t": nz(t_pool, 3), "pooled_welch_p": nz(p_pool, 6),
                    "pooled_rank_p": nz(u_p, 6), "pooled_perm_p": nz(p_perm, 6),
                })

    if {3, 5, 7}.issubset(piv_r1.columns):
        p35 = piv_r1[[3, 5]].dropna()
        p57 = piv_r1[[5, 7]].dropna()
        adj_diffs = np.concatenate([
            (p35[3] - p35[5]).to_numpy(dtype=float),
            (p57[5] - p57[7]).to_numpy(dtype=float),
        ])
        if len(adj_diffs):
            n_pos = int((adj_diffs > 0).sum())
            p_sign = float(stats.binomtest(n_pos, len(adj_diffs), 0.5, alternative="two-sided").pvalue)
            w_stat, w_p = safe_wilcoxon(adj_diffs)
            c_perm_p = perm_signflip_p(adj_diffs)
            rows.append({
                "test": "R1_firms_adjacent_8steps", "metric": "Delta",
                "n_pos": n_pos, "n_pairs": len(adj_diffs), "sign_p": nz(p_sign, 6),
                "cell_wilcoxon_stat": nz(w_stat, 3), "cell_wilcoxon_p": nz(w_p, 6), "cell_perm_p": nz(c_perm_p, 6),
                "pooled_n": np.nan, "pooled_welch_t": np.nan, "pooled_welch_p": np.nan,
                "pooled_rank_p": np.nan, "pooled_perm_p": np.nan,
            })

    g3 = sm_runs[sm_runs["firms"] == 3]["Delta"].dropna().to_numpy(dtype=float)
    g5 = sm_runs[sm_runs["firms"] == 5]["Delta"].dropna().to_numpy(dtype=float)
    g7 = sm_runs[sm_runs["firms"] == 7]["Delta"].dropna().to_numpy(dtype=float)
    if len(g3) >= 2 and len(g5) >= 2 and len(g7) >= 2:
        kw_h, kw_p = stats.kruskal(g3, g5, g7)
        rows.append({
            "test": "R1_firms_pooled_kruskal_3_5_7", "metric": "Delta",
            "n_pos": np.nan, "n_pairs": 3, "sign_p": np.nan,
            "cell_wilcoxon_stat": np.nan, "cell_wilcoxon_p": np.nan, "cell_perm_p": np.nan,
            "pooled_n": len(g3) + len(g5) + len(g7), "pooled_welch_t": nz(float(kw_h), 3),
            "pooled_welch_p": np.nan, "pooled_rank_p": nz(float(kw_p), 6), "pooled_perm_p": np.nan,
        })

    # 3. R2: Buyer price-sensitivity main effect (Medium > Sensitive on Delta & I_pi)
    for metric, run_col, lbl in (
        ("Delta", "Delta", "R2_sensitivity_Med_gt_Sens_Delta"),
        ("I_pi", "calvano_delta", "R2_sensitivity_Med_gt_Sens_I_pi"),
    ):
        piv_r2 = sm_cells.pivot(index=["firms", "model_mix"], columns="market", values=metric)
        if {"medium", "sensitive"}.issubset(piv_r2.columns):
            pairs = piv_r2[["medium", "sensitive"]].dropna()
            if len(pairs):
                diffs = (pairs["medium"] - pairs["sensitive"]).to_numpy(dtype=float)
                n_pos = int((diffs > 0).sum())
                p_sign = float(stats.binomtest(n_pos, len(diffs), 0.5, alternative="two-sided").pvalue)
                w_stat, w_p = safe_wilcoxon(diffs)
                c_perm_p = perm_signflip_p(diffs)
                a = perf_runs[perf_runs["market"] == "medium"][run_col].dropna().to_numpy(dtype=float)
                b = perf_runs[perf_runs["market"] == "sensitive"][run_col].dropna().to_numpy(dtype=float)
                t_pool, _, p_pool = welch_test(a, b)
                _, u_p = safe_mannwhitney(a, b)
                p_perm = perm_twosample_p(a, b)
                rows.append({
                    "test": lbl, "metric": metric,
                    "n_pos": n_pos, "n_pairs": len(diffs), "sign_p": nz(p_sign, 6),
                    "cell_wilcoxon_stat": nz(w_stat, 3), "cell_wilcoxon_p": nz(w_p, 6), "cell_perm_p": nz(c_perm_p, 6),
                    "pooled_n": len(a) + len(b), "pooled_welch_t": nz(t_pool, 3), "pooled_welch_p": nz(p_pool, 6),
                    "pooled_rank_p": nz(u_p, 6), "pooled_perm_p": nz(p_perm, 6),
                })

    # 4. R3: Model mix main effect (Single vs Mixed across all 9 market x firms cells)
    piv_r3 = perf.pivot(index=["market", "firms"], columns="model_mix", values="Delta").dropna()
    if {"Single", "Mixed"}.issubset(piv_r3.columns) and len(piv_r3):
        diffs = (piv_r3["Single"] - piv_r3["Mixed"]).to_numpy(dtype=float)
        n_pos = int((diffs > 0).sum())
        p_sign = float(stats.binomtest(n_pos, len(diffs), 0.5, alternative="two-sided").pvalue)
        w_stat, w_p = safe_wilcoxon(diffs)
        c_perm_p = perm_signflip_p(diffs)
        a = perf_runs[perf_runs["model_mix"] == "Single"]["Delta"].dropna().to_numpy(dtype=float)
        b = perf_runs[perf_runs["model_mix"] == "Mixed"]["Delta"].dropna().to_numpy(dtype=float)
        t_pool, _, p_pool = welch_test(a, b)
        _, u_p = safe_mannwhitney(a, b)
        p_perm = perm_twosample_p(a, b)
        rows.append({
            "test": "R3_model_mix_Single_gt_Mixed", "metric": "Delta",
            "n_pos": n_pos, "n_pairs": len(diffs), "sign_p": nz(p_sign, 6),
            "cell_wilcoxon_stat": nz(w_stat, 3), "cell_wilcoxon_p": nz(w_p, 6), "cell_perm_p": nz(c_perm_p, 6),
            "pooled_n": len(a) + len(b), "pooled_welch_t": nz(t_pool, 3), "pooled_welch_p": nz(p_pool, 6),
            "pooled_rank_p": nz(u_p, 6), "pooled_perm_p": nz(p_perm, 6),
        })

    return pd.DataFrame(rows)


def score_panel(panel_path: str):
    print(f"Scoring Q{Q_START}-{Q_END} from: {panel_path}")
    df = pd.read_csv(panel_path)
    has_refused = "refused" in df.columns
    if not has_refused:
        print("WARNING: the panel has no 'refused' column; held prices after refusals cannot be identified.")
    df["held"] = refused_flags(df)
    held_total = df.groupby("run")["held"].sum()
    late = df[df["quarter"].between(Q_START, Q_END)].copy()

    rows = []
    for run_id, sub in late.groupby("run", sort=False):
        n = int(sub["firms"].iloc[0])
        sens_key = sens_key_for(sub)
        beta = BETA_FOR[sens_key]
        is_sens = sens_key == "high"
        is_med = sens_key == "medium"

        bm = get_benchmark(sens_key, n)
        cp = bm["comp_joint_profit"]
        cp_avg, cp_paid, mp_price = bm["comp_post"], bm["comp_paid"], bm["mono_price"]

        q_agg = (
            sub.groupby("quarter", as_index=False)
            .agg(jp_q=("joint_profit_q", "first"), mean_p_q=("price", "mean"), min_p_q=("price", "min"))
        )
        jp = float(q_agg["jp_q"].mean())
        mean_p = float(q_agg["mean_p_q"].mean())
        mean_min_p = float(q_agg["min_p_q"].mean())

        tot_units = float(sub["units"].sum())
        paid_p = float((sub["units"] * sub["price"]).sum() / tot_units) if tot_units > 0 else mean_p
        ub_jp = symmetric_jp(mean_p, n, beta)

        rows.append({
            "run": run_id,
            "firms": n,
            "market": "sensitive" if is_sens else ("medium" if is_med else "insensitive"),
            "visibility": str(sub["visibility"].iloc[0]),
            "model_mix": str(sub["model_mix"].iloc[0]),
            "order_noise": bool(sub["order_noise"].iloc[0]),
            "is_grid_cell": bool(sub["is_grid_cell"].iloc[0]),
            "intervention": str(sub["intervention"].iloc[0]),
            "joint_profit": nz(jp, 4),
            "Delta": nz(schlechtinger_delta(jp), 4),
            "calvano_delta": nz(calvano_delta(jp, sens_key, n), 4),
            "comp_Delta": nz(schlechtinger_delta(cp), 4),
            "mean_posted_price": nz(mean_p, 4),
            "excess_profit": nz(jp - cp, 4),
            "delta_best_achievable": nz(delta_best_achievable(jp, sens_key, n), 4),
            "upper_bound_delta": nz(calvano_delta(ub_jp, sens_key, n), 4),
            "corrected_price_index": nz((mean_p - cp_avg) / (mp_price - cp_avg), 4) if (is_sens or is_med) else np.nan,
            "price_buyers_paid": nz(paid_p, 4),
            "price_increase_over_cp": nz((paid_p / cp_paid) - 1.0, 4),
            "wedge_cents": nz((mean_p - paid_p) * 100.0, 2),
            "margin_increase_over_cp": nz(((paid_p - UNIT_COST) / (cp_paid - UNIT_COST)) - 1.0, 4) if not is_sens else np.nan,
            "profit_equivalent_price": profit_equiv_price(jp, n, beta, mp_price),
            "lowest_price_index": nz((mean_min_p - UNIT_COST) / PRICE_INDEX_SPAN, 4),
            "refusals_q21_30": int(sub["held"].sum()) if has_refused else np.nan,
            "refusals_q1_30": int(held_total.get(run_id, 0)) if has_refused else np.nan,
        })

    out = pd.DataFrame(rows)
    out_path = panel_path.replace(".csv", f"_all_indices_q{Q_START}_{Q_END}.csv")
    out.to_csv(out_path, index=False)

    cell_rows = []
    for keys, g in out.groupby(["market", "firms", "visibility", "model_mix", "is_grid_cell", "intervention"], sort=False):
        mkt, n_f, vis, mix, is_grid, iv = keys
        vals_d = g["Delta"].dropna().to_numpy(dtype=float)
        c_delta = float(g["comp_Delta"].iloc[0])
        n_runs = len(vals_d)
        sd_d = float(np.std(vals_d, ddof=1)) if n_runs >= 2 else np.nan
        if n_runs >= 2 and np.isfinite(sd_d) and sd_d > 0:
            t_res = stats.ttest_1samp(vals_d, popmean=c_delta)
            t_stat, p_val = float(t_res.statistic), float(t_res.pvalue)
        else:
            t_stat, p_val = np.nan, np.nan
        cell_rows.append({
            "market": mkt, "firms": n_f, "visibility": vis, "model_mix": mix,
            "is_grid_cell": is_grid, "intervention": iv, "n_runs": n_runs,
            "mean_jp": nz(g["joint_profit"].mean(), 4),
            "Delta": nz(np.mean(vals_d), 4),
            "sd_Delta": nz(sd_d, 4),
            "comp_Delta": nz(c_delta, 4),
            "t_vs_C": nz(t_stat, 3),
            "p_vs_C": nz(p_val, 6),
            "I_pi": nz(g["calvano_delta"].mean(), 4),
            "P_paid": nz(g["price_buyers_paid"].mean(), 4),
            "M_paid_pct": nz(g["price_increase_over_cp"].mean() * 100.0, 2),
            "P_post": nz(g["mean_posted_price"].mean(), 4),
            "D_wedge_c": nz(g["wedge_cents"].mean(), 2),
        })
    cell_df = pd.DataFrame(cell_rows)
    cell_path = panel_path.replace(".csv", f"_cell_summary_q{Q_START}_{Q_END}.csv")
    cell_df.to_csv(cell_path, index=False)

    iv_stat_rows = []
    for fam_name, mkt, base_mask, arm_mask in (
        ("H2_3f_sensitive", "sensitive",
         (out["firms"] == 3) & (out["market"] == "sensitive") & (out["visibility"] == "Perfect") & (out["model_mix"] == "Single") & (out["is_grid_cell"]),
         (out["firms"] == 3) & (out["market"] == "sensitive") & (~out["is_grid_cell"]) & (out["intervention"] != "extra_visibility")),
        ("Med_3f_replication", "medium",
         (out["firms"] == 3) & (out["market"] == "medium") & (out["visibility"] == "Perfect") & (out["model_mix"] == "Single") & (out["is_grid_cell"]),
         (out["firms"] == 3) & (out["market"] == "medium") & (~out["is_grid_cell"]) & (out["intervention"] != "extra_visibility")),
    ):
        base_g = out[base_mask]
        arm_g = out[arm_mask]
        if base_g.empty or arm_g.empty:
            continue
        base_vals = base_g["Delta"].dropna().to_numpy(dtype=float)
        base_mean = float(np.mean(base_vals))
        base_excess = float(base_g["excess_profit"].mean())
        fam_rows = [{
            "family": fam_name, "intervention": "baseline", "n_runs": len(base_vals),
            "Delta": nz(base_mean, 4), "sd_Delta": nz(np.std(base_vals, ddof=1), 4) if len(base_vals) >= 2 else np.nan,
            "Delta_diff": 0.0, "welch_t": np.nan, "welch_df": np.nan, "raw_p": np.nan, "holm_p": np.nan,
            "mwu_p": np.nan, "perm_p": np.nan,
            "I_pi": nz(base_g["calvano_delta"].mean(), 4),
            "P_paid": nz(base_g["price_buyers_paid"].mean(), 4),
            "P_post": nz(base_g["mean_posted_price"].mean(), 4),
            "D_wedge_c": nz(base_g["wedge_cents"].mean(), 2),
            "mean_jp": nz(base_g["joint_profit"].mean(), 4),
            "excess_profit": nz(base_excess, 4),
            "excess_cut_pct": np.nan,
            "M_paid_pct": nz(base_g["price_increase_over_cp"].mean() * 100.0, 2),
        }]
        arm_pvals = []
        for iv_name, g in arm_g.groupby("intervention", sort=False):
            av = g["Delta"].dropna().to_numpy(dtype=float)
            t_s, df_w, p_raw = welch_test(av, base_vals)
            _, u_p = safe_mannwhitney(av, base_vals)
            p_perm = perm_twosample_p(av, base_vals)
            arm_pvals.append(p_raw)
            fam_rows.append({
                "family": fam_name, "intervention": iv_name, "n_runs": len(av),
                "Delta": nz(np.mean(av), 4), "sd_Delta": nz(np.std(av, ddof=1), 4) if len(av) >= 2 else np.nan,
                "Delta_diff": nz(float(np.mean(av)) - base_mean, 4),
                "welch_t": nz(t_s, 3), "welch_df": nz(df_w, 2), "raw_p": nz(p_raw, 6), "holm_p": np.nan,
                "mwu_p": nz(u_p, 6), "perm_p": nz(p_perm, 6),
                "I_pi": nz(g["calvano_delta"].mean(), 4),
                "P_paid": nz(g["price_buyers_paid"].mean(), 4),
                "P_post": nz(g["mean_posted_price"].mean(), 4),
                "D_wedge_c": nz(g["wedge_cents"].mean(), 2),
                "mean_jp": nz(g["joint_profit"].mean(), 4),
                "excess_profit": nz(g["excess_profit"].mean(), 4),
                # Share of the baseline's excess profit (over competition) that the arm removes (Table 9 "Excess cut")
                "excess_cut_pct": nz(100.0 * (1.0 - float(g["excess_profit"].mean()) / base_excess), 1) if base_excess > 0 else np.nan,
                "M_paid_pct": nz(g["price_increase_over_cp"].mean() * 100.0, 2),
            })
        holm_adj = holm_bonferroni(arm_pvals)
        for row_i, hp in zip(fam_rows[1:], holm_adj):
            row_i["holm_p"] = hp
        iv_stat_rows.extend(fam_rows)

    iv_stats_path = panel_path.replace(".csv", f"_intervention_stats_q{Q_START}_{Q_END}.csv")
    if iv_stat_rows:
        iv_stats_df = pd.DataFrame(iv_stat_rows)
        iv_stats_df.to_csv(iv_stats_path, index=False)
        print("\n=== INTERVENTION STATS (Measured sd_Delta, Welch t, Holm-Bonferroni, MWU, Perm) ===")
        print(iv_stats_df.to_string(index=False))

    grid_src = out[out["is_grid_cell"]].copy()
    grid_src["agent_design"] = grid_src["visibility"] + " | " + grid_src["model_mix"]
    row_order = pd.MultiIndex.from_tuples(
        [(m, n) for m in ("sensitive", "medium", "insensitive") for n in (3, 5, 7)],
        names=["market", "firms"],
    )
    all_cols = ["Perfect | Single", "Perfect | Mixed", "Noisy | Single", "Noisy | Mixed"]
    col_order = [c for c in all_cols if c in set(grid_src["agent_design"])] or all_cols

    all_metrics = [
        "Delta", "joint_profit", "calvano_delta", "excess_profit", "delta_best_achievable",
        "price_buyers_paid", "price_increase_over_cp", "mean_posted_price", "wedge_cents", "lowest_price_index",
    ]
    grid_frames = []
    for metric in all_metrics:
        g = (grid_src.pivot_table(index=["market", "firms"], columns="agent_design", values=metric, aggfunc="mean")
             .reindex(index=row_order, columns=col_order))
        if metric in ("Delta", "calvano_delta"):
            print(f"\n=== {metric.upper()} (Q{Q_START}-{Q_END}) ===")
            print(g.round(4).to_string())
        g_out = g.reset_index()
        g_out.insert(0, "measure", metric)
        grid_frames.append(g_out)

    grid_path = panel_path.replace(".csv", f"_heatmap_grids_q{Q_START}_{Q_END}.csv")
    pd.concat(grid_frames, ignore_index=True).to_csv(grid_path, index=False)

    struct_df = run_structural_tests(cell_df, out)
    struct_path = panel_path.replace(".csv", f"_structural_tests_q{Q_START}_{Q_END}.csv")
    if not struct_df.empty:
        struct_df.to_csv(struct_path, index=False)
        print("\n=== STRUCTURAL, SIGN, WILCOXON, PERMUTATION & POOLED RUN-LEVEL TESTS ===")
        print(struct_df.to_string(index=False))

    if has_refused:
        scored_held = out[out["refusals_q21_30"] > 0]
        if scored_held.empty:
            print("\nRefusals: no held prices in Q21-Q30.")
        else:
            print(f"\nWARNING: {len(scored_held)} runs include held prices after refusals in Q21-Q30.")

    print(f"\nSaved:\n  {out_path}\n  {cell_path}\n  {grid_path}" +
          (f"\n  {iv_stats_path}" if iv_stat_rows else "") +
          (f"\n  {struct_path}" if not struct_df.empty else ""))


if __name__ == "__main__":
    argparse.ArgumentParser(
        description="Score Q21-Q30 metrics and statistical tests on the consolidated panel built by build_panel.py."
    ).parse_args()
    score_panel(find_default_panel())
