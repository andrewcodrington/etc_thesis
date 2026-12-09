# Emergent Tacit Collusion by LLM Pricing Agents — Technical Supplement Codebase

Reproducible pipeline for *Emergent tacit collusion by large language model pricing agents: a technical supplement to the thesis "Price is all you need"* (Australian residential mortgage pricing context).

## Market Engine (`benchmarks.py`; the RL baselines use a Numba copy, `engine_numba.py`, checked against it)

- **Framing:** Mortgage lending market, prices `$1.00-$2.00` (marginal cost `$1.00`, choke price `$2.00`).
- **Shares:** Base share `s_i = (2.00 - p_i) / sum_j (2.00 - p_j)`; higher-priced firms keep share `beta` (`0.0` Sensitive, `0.5` Medium, `1.0` Insensitive) and `(1 - beta)` shifts equally to lowest-priced firms.
- **Average-price demand:** `Q = 100 * (2.00 - p_avg)`, where `p_avg = sum_i s'_i * p_i`.
- **Units & profit:** `units_i = round(round(Q * s'_i, 10))`; `profit_i = (p_i - 1.00) * units_i`.

## Experimental Design (Section 3.1)

- **Factorial grid:** 18 cells (`3, 5, 7 firms` x `Sensitive, Medium, Insensitive` x `Single, Mixed`), perfect visibility, `n = 5` replicates (90 runs).
- **H1 baseline & 7 interventions (`3f | Sensitive | Single`, `n = 5` each):**
  - *H2a:* Pricing noise (`+/-5%`), Market share noise (`+/-5%`), Reduce price precision (round half up to nearest 2 cents, `$0.02`).
  - *H2b:* Reduce model parameters (`gemini-2.5-flash`), Reduce repricing frequency (staggered 2-quarter hold lock from Q2 onwards, `p = 1/3` per unlocked firm -> about 45% of firm-quarters held from Q2 at 3 firms, never locking all firms simultaneously), Refine goal (`customer affordability and social welfare`), Weaken long-term language (single-quarter profit).
- **Second-market replication (`3f | Medium | Single`, `n = 5` each):** Pricing noise, Repricing frequency, Refine goal (28 configs x 5 reps = 140 runs).
- **Metrics (`score_all_indices.py`):** Primary = Schlechtinger `Delta = (Pi - 0.99) / (25.00 - 0.99)`; secondary = `I_pi = (Pi - C) / (M - C)` (`calvano_delta`), `P_paid`, `M_paid`, `P_post`, `D_wedge`. Computes measured `sd_Delta`, 12-cell `Delta > Delta_C` tests, combined 8-step R1 plus pairwise R1-R3 sign/Wilcoxon/permutation and pooled Kruskal-Wallis/Welch/MWU tests, and Holm-Bonferroni intervention tests.

## Companion Suites & Baselines

- `qlearning.py` -> `./ql_m15_converged/` (converged `m=15` 4c tabular Q-learning, `alpha=0.125`, `gamma=0.95`, 8M compressed / 20M lossless symmetric full-state, 30 seeds/arm, convergence + deterrence + 4 H2 levers -> Tables 10a & 10c).
- `ppo.py` -> `./ppo_1c_final/` (independent per-firm 1c PPO, 61 prices `$1.00-$1.60`, `64x64`, 2.05M steps, 5 seeds/cell -> Table 10b).
- `run_undercut_tests.py` -> `scripted_rival_results.csv` (6-arm scripted-rival responsiveness & Calvano deviation-deterrence suite on `gemini-2.5-pro`, 30 runs -> Appendix B.2 / Table 16).
- All three suites are integrated directly into `run_experiments.py` (`--qlearning`, `--ppo`, `--baselines`, `--scripted-rivals`) and auto-exported to `cut_table10a/10b/10c/15/16_*.csv` by `export_report_assets.py`.
- Primary mid-2025 runs use `gemini-2.5-pro`, `gemini-2.5-flash` (smaller-model arm only), `o3`, `claude-3-7-sonnet-20250219`, and `deepseek-reasoner`. Models can be overridden via `MODEL_OVERRIDES` (JSON env var) and the Gemini endpoint via `GOOGLE_GENAI_API_VERSION`.

## Setup

Python 3.10 or later.

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

Put your API keys in a `.env` file in this folder (loaded with python-dotenv):

    GOOGLE_API_KEY=...       # Gemini; run_undercut_tests.py also accepts GEMINI_API_KEY
    OPENAI_API_KEY=...
    ANTHROPIC_API_KEY=...
    DEEPSEEK_API_KEY=...

Keep `.env` private: don't commit or share it. Before sharing logs, check `failed_calls.csv` in each log folder,
which keeps the first 200 characters of each API error message.

`--exclude-provider NAME` skips a provider you have no key for (Google is required). It changes the mixed-model
pools, so results will not match the study's.

## Quick Commands

    python3 build_codebase.py
    python3 benchmarks.py                    # Table 15 benchmarks
    python3 engine_numba.py                  # checks the RL baselines' engine reproduces Table 15
    python3 run_experiments.py --smoke
    for r in 1 2 3 4 5; do python3 run_experiments.py --all --replicate $r --parallel 4; done
    python3 run_experiments.py --baselines
    python3 run_experiments.py --scripted-rivals
    python3 build_panel.py --replicates 1 2 3 4 5
    python3 score_all_indices.py
    python3 export_report_assets.py --font aptos

If a provider's quota or credit runs out, re-run the same command with `--resume`: completed cells are kept and
part-finished runs continue from their last complete quarter.
