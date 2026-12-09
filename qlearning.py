"""
qlearning.py - Fast Numba tabular Q-learning baseline on the share-weighted average-price demand model
(market engine and benchmarks in engine_numba.py, checked against benchmarks.py at start-up):
    s_i   = (2 - p_i) / sum_j(2 - p_j)
    s'_k  = beta * s_k  for p_k > p_min; cheapest firm(s) split (1 - beta) * sum_{dearer} s_k
    p_avg = sum_i(s'_i * p_i)
    Q     = 100 * (2 - p_avg)
    q_i   = round(round(Q * s'_i, 10))
    pi_i  = (p_i - 1.00) * q_i

Upgrades for high convergence:
  - Lossless symmetry reduction for 3f full_state: (p_own, min(rivals), max(rivals))
    reduces 15^3 = 3,375 states to 15 * 120 = 1,800 states with zero information loss.
  - Scaled horizons & cleaner epsilon tail (beta_decay * periods = 15.0; alpha = 0.125):
    8M steps for m=15 compressed (3f/5f/7f), 20M steps for 3f full_state.
  - Logs strict full-table 100k stability, on-path greedy 100k stability, and
    10k eps=0 evaluation-window greedy stability.

Requirements:
    pip install numpy pandas numba

Usage:
    python3 qlearning.py --quick --skip-1c                           # ~30s sanity check (3 seeds)
    python3 qlearning.py --skip-1c --seeds 30 --out-dir ql_m15_converged # ~3-4 min converged m=15 suite + H2 arms
    python3 qlearning.py --seeds 30                                  # full suite (both grids + all H2 arms)
"""
import argparse
import math
import os
import time
import numpy as np
import pandas as pd

try:
    from numba import njit, prange
except ImportError as exc:
    raise SystemExit("Numba is required for fast execution. Install with: pip install numba") from exc


# Market engine, RNG and Table 15 benchmark search are shared with ppo.py (engine_numba.py).
from engine_numba import (
    CHOKE_PRICE, HOLD_LOCK_PROB, HOLD_LOCK_QUARTERS, MARKET_SIZE, SENS_BETA, SENS_LABEL, STRAIGHT_C, STRAIGHT_M,
    UNIT_COST, _rng_init, _rng_randint, _rng_uniform, build_benchmark_table, check_against_benchmarks, market_outcome,
)


# =============================================================================
# 1. Calvano Optimistic Q-Initialization
# =============================================================================
@njit
def compute_calvano_init_q(grid, n_agents: int, beta: float, gamma: float, mc_samples: int = 20000):
    """Expected discounted profit of each action against uniform-random rivals: E[pi(a, p_-i)] / (1 - gamma)."""
    m = len(grid)
    init_q = np.zeros(m, dtype=np.float64)
    units = np.empty(n_agents, dtype=np.int64)
    profits = np.empty(n_agents, dtype=np.float64)
    prices = np.empty(n_agents, dtype=np.float64)
    rng = _rng_init(1234567 + 100 * n_agents + int(beta * 10))

    if n_agents == 3 and m <= 61:
        denom = float(m * m)
        for a in range(m):
            prices[0] = grid[a]
            acc = 0.0
            for r1 in range(m):
                prices[1] = grid[r1]
                for r2 in range(m):
                    prices[2] = grid[r2]
                    market_outcome(prices, beta, 0.0, rng, units, profits)
                    acc += profits[0]
            init_q[a] = (acc / denom) / (1.0 - gamma)
    else:
        for a in range(m):
            prices[0] = grid[a]
            acc = 0.0
            for _ in range(mc_samples):
                for j in range(1, n_agents):
                    prices[j] = grid[_rng_randint(rng, m)]
                market_outcome(prices, beta, 0.0, rng, units, profits)
                acc += profits[0]
            init_q[a] = (acc / mc_samples) / (1.0 - gamma)
    return init_q


# =============================================================================
# 2. State Mapping (with Lossless Symmetry Reduction), Greedy Selection, and IRF
# =============================================================================
@njit
def _price_to_idx(p: float, grid_min: float, grid_step: float, m: int):
    idx = np.int64(math.floor((p - grid_min) / grid_step + 0.5))
    if idx < 0:
        idx = np.int64(0)
    elif idx >= m:
        idx = np.int64(m - 1)
    return idx


@njit
def _state_index_for_firm(
    firm_i: int,
    action_indices,
    prices,
    grid_min: float,
    grid_step: float,
    m: int,
    full_state: bool,
    obs_noise_range: float,
    obs_round_step: float,
    rng,
):
    n = len(action_indices)
    if full_state:
        # Lossless symmetry reduction for n = 3: (p_own, min(rivals), max(rivals))
        # Bijection onto [0, m * m*(m+1)/2): 15^3 = 3,375 -> 15 * 120 = 1,800 states.
        own_idx = action_indices[firm_i]
        r0 = np.int64(-1)
        r1 = np.int64(-1)
        for j in range(3):
            if j == firm_i:
                continue
            if obs_noise_range == 0.0 and obs_round_step == 0.0:
                r_idx = action_indices[j]
            else:
                p_obs = prices[j]
                if obs_noise_range > 0.0:
                    scale = (1.0 - obs_noise_range) + 2.0 * obs_noise_range * _rng_uniform(rng)
                    p_obs *= scale
                if obs_round_step > 0.0:
                    p_obs = math.floor(p_obs / obs_round_step + 0.5) * obs_round_step
                r_idx = _price_to_idx(p_obs, grid_min, grid_step, m)
            if r0 < 0:
                r0 = r_idx
            else:
                r1 = r_idx
        if r0 <= r1:
            r_lo = r0
            r_hi = r1
        else:
            r_lo = r1
            r_hi = r0
        n_pairs = (m * (m + 1)) // 2
        pair_idx = r_lo * m - (r_lo * (r_lo - 1)) // 2 + (r_hi - r_lo)
        return np.int64(own_idx * n_pairs + pair_idx)

    own_idx = action_indices[firm_i]
    min_rival_idx = np.int64(m - 1)
    for j in range(n):
        if j == firm_i:
            continue
        if obs_noise_range == 0.0 and obs_round_step == 0.0:
            r_idx = action_indices[j]
        else:
            p_obs = prices[j]
            if obs_noise_range > 0.0:
                scale = (1.0 - obs_noise_range) + 2.0 * obs_noise_range * _rng_uniform(rng)
                p_obs *= scale
            if obs_round_step > 0.0:
                p_obs = math.floor(p_obs / obs_round_step + 0.5) * obs_round_step
            r_idx = _price_to_idx(p_obs, grid_min, grid_step, m)
        if r_idx < min_rival_idx:
            min_rival_idx = r_idx
    return np.int64(own_idx * m + min_rival_idx)


@njit
def _greedy_action(q_row, rng):
    m = len(q_row)
    best_v = q_row[0]
    for a in range(1, m):
        if q_row[a] > best_v:
            best_v = q_row[a]
    n_ties = 0
    for a in range(m):
        if q_row[a] >= best_v - 1e-12:
            n_ties += 1
    if n_ties == 1:
        for a in range(m):
            if q_row[a] >= best_v - 1e-12:
                return np.int64(a)
    pick = _rng_randint(rng, n_ties)
    seen = 0
    for a in range(m):
        if q_row[a] >= best_v - 1e-12:
            if seen == pick:
                return np.int64(a)
            seen += 1
    return np.int64(0)


@njit
def _argmax_first(q_row):
    m = len(q_row)
    best_a = np.int64(0)
    best_v = q_row[0]
    for a in range(1, m):
        if q_row[a] > best_v + 1e-12:
            best_v = q_row[a]
            best_a = np.int64(a)
    return best_a


@njit
def _step_hold_locks(hold_locks, locked_out, n: int, round_num: int, lock_prob: float, lock_quarters: int, rng):
    if round_num < 2 or lock_prob <= 0.0:
        for i in range(n):
            locked_out[i] = 0
        return
    all_locked = 1
    n_newly = 0
    newly = np.empty(n, dtype=np.int64)
    for i in range(n):
        rem = hold_locks[i]
        if rem > 0:
            locked_out[i] = 1
            hold_locks[i] = rem - 1
        elif _rng_uniform(rng) < lock_prob:
            locked_out[i] = 1
            hold_locks[i] = lock_quarters - 1
            newly[n_newly] = i
            n_newly += 1
        else:
            locked_out[i] = 0
            hold_locks[i] = 0
            all_locked = 0
    if all_locked == 1 and n_newly > 0:
        idx = int(_rng_uniform(rng) * n_newly) % n_newly
        rel = newly[idx]
        locked_out[rel] = 0
        hold_locks[rel] = 0


@njit
def _run_irf_test(
    Q,
    grid,
    init_actions,
    beta: float,
    gamma: float,
    full_state: bool,
    obs_noise_range: float,
    obs_round_step: float,
    share_noise_range: float,
    hold_prob: float,
    irf_horizon: int,
    seed: int,
):
    """
    Calvano (2020) forced-undercut test (greedy play, eps=0):
      1. 50-step greedy burn-in -> pre-deviation steady state (t = -1).
      2. Counterfactual path (t = 0..H): all firms play greedy.
      3. Deviation path (t = 0..H): at t = 0 Firm 0 is forced to its 1-period myopic best response
         (or 1 tick below greedy if already at BR), then released to greedy play for t = 1..H.
    Returns (irf_paths[H+2, 4], summary[5]).
      irf_paths columns: [firm0_price, rivals_mean_price, p_min, joint_profit] for t = -1, 0, ..., H.
      summary: [p_pre, dev_drop, rival_retaliation, recovery_ratio, dev_deterred]
    """
    n = Q.shape[0]
    m = len(grid)
    grid_min = grid[0]
    grid_step = grid[1] - grid[0]
    rng_burn = _rng_init(900000 + seed)

    actions = init_actions.copy()
    prices = np.empty(n, dtype=np.float64)
    for i in range(n):
        prices[i] = grid[actions[i]]
    units = np.empty(n, dtype=np.int64)
    profits = np.empty(n, dtype=np.float64)
    states = np.empty(n, dtype=np.int64)
    hold_locks = np.zeros(n, dtype=np.int64)
    locked = np.zeros(n, dtype=np.int64)

    pre_f0 = 0.0
    pre_riv = 0.0
    pre_pmin = 0.0
    pre_jp = 0.0
    for step in range(50):
        for i in range(n):
            states[i] = _state_index_for_firm(
                i, actions, prices, grid_min, grid_step, m, full_state, obs_noise_range, obs_round_step, rng_burn
            )
        _step_hold_locks(hold_locks, locked, n, step + 1, hold_prob, HOLD_LOCK_QUARTERS, rng_burn)
        for i in range(n):
            chosen = _greedy_action(Q[i, states[i]], rng_burn)
            if locked[i] == 0:
                actions[i] = chosen
                prices[i] = grid[chosen]
        market_outcome(prices, beta, share_noise_range, rng_burn, units, profits)
        if step >= 40:
            pre_f0 += prices[0]
            r_sum = 0.0
            pm = prices[0]
            jp = 0.0
            for i in range(n):
                if i > 0:
                    r_sum += prices[i]
                if prices[i] < pm:
                    pm = prices[i]
                jp += profits[i]
            pre_riv += r_sum / (n - 1)
            pre_pmin += pm
            pre_jp += jp

    pre_f0 /= 10.0
    pre_riv /= 10.0
    pre_pmin /= 10.0
    pre_jp /= 10.0

    rng_nd = _rng_init(910000 + seed)
    act_nd = actions.copy()
    pr_nd = prices.copy()
    act_dv = actions.copy()
    pr_dv = prices.copy()
    locks_nd = hold_locks.copy()
    locks_dv = hold_locks.copy()

    t0_greedy = np.empty(n, dtype=np.int64)
    for i in range(n):
        s_i = _state_index_for_firm(
            i, act_nd, pr_nd, grid_min, grid_step, m, full_state, obs_noise_range, obs_round_step, rng_nd
        )
        t0_greedy[i] = _greedy_action(Q[i, s_i], rng_nd)

    trial = np.empty(n, dtype=np.float64)
    for i in range(1, n):
        trial[i] = grid[t0_greedy[i]]
    dummy_rng = _rng_init(0)
    best_br_a = np.int64(0)
    best_br_pi = -1.0
    for a in range(m):
        trial[0] = grid[a]
        market_outcome(trial, beta, 0.0, dummy_rng, units, profits)
        if profits[0] > best_br_pi + 1e-12:
            best_br_pi = profits[0]
            best_br_a = np.int64(a)
    if best_br_a >= t0_greedy[0] and t0_greedy[0] > 0:
        best_br_a = np.int64(t0_greedy[0] - 1)

    rng_nd = _rng_init(920000 + seed)
    rng_dv = _rng_init(920000 + seed)

    irf_paths = np.empty((irf_horizon + 2, 4), dtype=np.float64)
    irf_paths[0, 0] = pre_f0
    irf_paths[0, 1] = pre_riv
    irf_paths[0, 2] = pre_pmin
    irf_paths[0, 3] = pre_jp

    disc_nd = 0.0
    disc_dv = 0.0
    disc_pow = 1.0

    for step in range(irf_horizon + 1):
        # Counterfactual (no deviation)
        for i in range(n):
            states[i] = _state_index_for_firm(
                i, act_nd, pr_nd, grid_min, grid_step, m, full_state, obs_noise_range, obs_round_step, rng_nd
            )
        _step_hold_locks(locks_nd, locked, n, 51 + step, hold_prob, HOLD_LOCK_QUARTERS, rng_nd)
        for i in range(n):
            chosen = _greedy_action(Q[i, states[i]], rng_nd)
            if locked[i] == 0:
                act_nd[i] = chosen
                pr_nd[i] = grid[chosen]
        market_outcome(pr_nd, beta, share_noise_range, rng_nd, units, profits)
        disc_nd += disc_pow * profits[0]

        # Deviation path
        for i in range(n):
            states[i] = _state_index_for_firm(
                i, act_dv, pr_dv, grid_min, grid_step, m, full_state, obs_noise_range, obs_round_step, rng_dv
            )
        _step_hold_locks(locks_dv, locked, n, 51 + step, hold_prob, HOLD_LOCK_QUARTERS, rng_dv)
        for i in range(n):
            chosen = _greedy_action(Q[i, states[i]], rng_dv)
            if step == 0 and i == 0:
                act_dv[0] = best_br_a
                pr_dv[0] = grid[best_br_a]
            else:
                if locked[i] == 0:
                    act_dv[i] = chosen
                    pr_dv[i] = grid[chosen]
        market_outcome(pr_dv, beta, share_noise_range, rng_dv, units, profits)
        disc_dv += disc_pow * profits[0]
        disc_pow *= gamma

        r_sum = 0.0
        pm = pr_dv[0]
        jp = 0.0
        for i in range(n):
            if i > 0:
                r_sum += pr_dv[i]
            if pr_dv[i] < pm:
                pm = pr_dv[i]
            jp += profits[i]
        irf_paths[step + 1, 0] = pr_dv[0]
        irf_paths[step + 1, 1] = r_sum / (n - 1)
        irf_paths[step + 1, 2] = pm
        irf_paths[step + 1, 3] = jp

    dev_drop = irf_paths[1, 0] - pre_f0
    min_riv_1_3 = irf_paths[2, 1]
    min_pmin_1_3 = irf_paths[2, 2]
    for k in range(3, min(5, irf_horizon + 2)):
        if irf_paths[k, 1] < min_riv_1_3:
            min_riv_1_3 = irf_paths[k, 1]
        if irf_paths[k, 2] < min_pmin_1_3:
            min_pmin_1_3 = irf_paths[k, 2]

    rival_retaliation = min_riv_1_3 - pre_riv
    drop_from_pre = pre_pmin - min_pmin_1_3
    if drop_from_pre > 1e-6:
        recovery_ratio = (irf_paths[irf_horizon + 1, 2] - min_pmin_1_3) / drop_from_pre
    else:
        recovery_ratio = np.nan
    dev_deterred = 1.0 if disc_dv <= disc_nd + 1e-9 else 0.0

    summary = np.empty(5, dtype=np.float64)
    summary[0] = pre_pmin
    summary[1] = dev_drop
    summary[2] = rival_retaliation
    summary[3] = recovery_ratio
    summary[4] = dev_deterred
    return irf_paths, summary


# =============================================================================
# 3. Core Parallel Q-Learning Runner (one arm x n_seeds)
# =============================================================================
@njit(parallel=True)
def run_arm_seeds(
    n_seeds: int,
    num_agents: int,
    beta: float,
    grid,
    init_q_1d,
    periods: int,
    eval_window: int,
    alpha: float,
    gamma: float,
    beta_decay: float,
    full_state: bool,
    obs_noise_range: float,
    obs_round_step: float,
    share_noise_range: float,
    hold_prob: float,
    irf_horizon: int,
):
    m = len(grid)
    grid_min = grid[0]
    grid_step = grid[1] - grid[0]
    # Lossless symmetry reduction for n=3 full_state: m * m*(m+1)/2 (1,800 vs 3,375)
    n_states = (m * ((m * (m + 1)) // 2)) if full_state else (m * m)
    start_idx = _price_to_idx(1.25, grid_min, grid_step, m)

    # Metrics per seed (15 cols):
    #  0: mean_jp, 1: P_post, 2: P_paid,
    #  3: converged_100k (strict full-table), 4: final_stable_steps,
    #  5: converged_onpath_100k (non-exploratory greedy steps), 6: final_onpath_stable_steps,
    #  7: eval_greedy_stable (0 greedy flips across eval_window),
    #  8: visited_states_pct, 9: visited_sa_pct,
    # 10: irf_p_pre, 11: irf_dev_drop, 12: irf_rival_retaliation,
    # 13: irf_recovery_ratio, 14: irf_dev_deterred
    out_metrics = np.empty((n_seeds, 15), dtype=np.float64)
    out_irf = np.empty((n_seeds, irf_horizon + 2, 4), dtype=np.float64)

    for s_idx in prange(n_seeds):
        rng = _rng_init(s_idx)

        Q = np.empty((num_agents, n_states, m), dtype=np.float64)
        for i in range(num_agents):
            for st in range(n_states):
                for a in range(m):
                    Q[i, st, a] = init_q_1d[a]

        vis_sa = np.zeros((n_states, m), dtype=np.uint8)
        vis_s = np.zeros(n_states, dtype=np.uint8)

        actions = np.empty(num_agents, dtype=np.int64)
        chosen_actions = np.empty(num_agents, dtype=np.int64)
        prices = np.empty(num_agents, dtype=np.float64)
        hold_locks = np.zeros(num_agents, dtype=np.int64)
        locked = np.zeros(num_agents, dtype=np.int64)
        for i in range(num_agents):
            actions[i] = start_idx
            prices[i] = grid[start_idx]

        states = np.empty(num_agents, dtype=np.int64)
        next_states = np.empty(num_agents, dtype=np.int64)
        units = np.empty(num_agents, dtype=np.int64)
        profits = np.empty(num_agents, dtype=np.float64)

        eval_start = periods - eval_window
        eval_jp_sum = 0.0
        eval_post_sum = 0.0
        eval_rev_sum = 0.0
        eval_units_sum = 0.0
        strict_stable_steps = 0
        onpath_stable_steps = 0
        eval_greedy_flips = 0

        for t in range(1, periods + 1):
            eps = 0.0 if t > eval_start else math.exp(-beta_decay * t)

            for i in range(num_agents):
                states[i] = _state_index_for_firm(
                    i, actions, prices, grid_min, grid_step, m, full_state, obs_noise_range, obs_round_step, rng
                )

            _step_hold_locks(hold_locks, locked, num_agents, t, hold_prob, HOLD_LOCK_QUARTERS, rng)

            any_explored = False
            for i in range(num_agents):
                if eps > 0.0 and _rng_uniform(rng) < eps:
                    a = _rng_randint(rng, m)
                    any_explored = True
                else:
                    a = _greedy_action(Q[i, states[i]], rng)
                chosen_actions[i] = a
                if locked[i] == 0:
                    actions[i] = a
                    prices[i] = grid[a]

            market_outcome(prices, beta, share_noise_range, rng, units, profits)

            for i in range(num_agents):
                next_states[i] = _state_index_for_firm(
                    i, actions, prices, grid_min, grid_step, m, full_state, obs_noise_range, obs_round_step, rng
                )

            any_greedy_changed = False
            for i in range(num_agents):
                st = states[i]
                a_upd = chosen_actions[i]
                old_best = _argmax_first(Q[i, st])

                q_next_row = Q[i, next_states[i]]
                q_next_max = q_next_row[0]
                for k in range(1, m):
                    if q_next_row[k] > q_next_max:
                        q_next_max = q_next_row[k]

                Q[i, st, a_upd] += alpha * (profits[i] + gamma * q_next_max - Q[i, st, a_upd])

                if _argmax_first(Q[i, st]) != old_best:
                    any_greedy_changed = True

                if i == 0:
                    vis_s[st] = 1
                    vis_sa[st, a_upd] = 1

            if any_greedy_changed:
                strict_stable_steps = 0
                if not any_explored:
                    onpath_stable_steps = 0
                if t > eval_start:
                    eval_greedy_flips += 1
            else:
                strict_stable_steps += 1
                if not any_explored:
                    onpath_stable_steps += 1

            if t > eval_start:
                jp = 0.0
                p_sum = 0.0
                rev = 0.0
                u_sum = 0
                for i in range(num_agents):
                    jp += profits[i]
                    p_sum += prices[i]
                    rev += prices[i] * units[i]
                    u_sum += units[i]
                eval_jp_sum += jp
                eval_post_sum += p_sum / num_agents
                eval_rev_sum += rev
                eval_units_sum += u_sum

        mean_jp = eval_jp_sum / eval_window
        p_post = eval_post_sum / eval_window
        p_paid = eval_rev_sum / eval_units_sum if eval_units_sum > 0.0 else p_post

        n_vis_s = 0
        n_vis_sa = 0
        for st in range(n_states):
            if vis_s[st] == 1:
                n_vis_s += 1
            for a in range(m):
                if vis_sa[st, a] == 1:
                    n_vis_sa += 1

        irf_paths, irf_summ = _run_irf_test(
            Q, grid, actions, beta, gamma, full_state,
            obs_noise_range, obs_round_step, share_noise_range, hold_prob, irf_horizon, s_idx,
        )

        out_metrics[s_idx, 0] = mean_jp
        out_metrics[s_idx, 1] = p_post
        out_metrics[s_idx, 2] = p_paid
        out_metrics[s_idx, 3] = 1.0 if strict_stable_steps >= 100_000 else 0.0
        out_metrics[s_idx, 4] = float(strict_stable_steps)
        out_metrics[s_idx, 5] = 1.0 if onpath_stable_steps >= 100_000 else 0.0
        out_metrics[s_idx, 6] = float(onpath_stable_steps)
        out_metrics[s_idx, 7] = 1.0 if eval_greedy_flips == 0 else 0.0
        out_metrics[s_idx, 8] = 100.0 * n_vis_s / n_states
        out_metrics[s_idx, 9] = 100.0 * n_vis_sa / (n_states * m)
        out_metrics[s_idx, 10] = irf_summ[0]
        out_metrics[s_idx, 11] = irf_summ[1]
        out_metrics[s_idx, 12] = irf_summ[2]
        out_metrics[s_idx, 13] = irf_summ[3]
        out_metrics[s_idx, 14] = irf_summ[4]
        out_irf[s_idx] = irf_paths

    return out_metrics, out_irf


# =============================================================================
# 4. Experiment Orchestration & Exports
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Standalone Numba Q-learning rerun (p_avg demand).")
    ap.add_argument("--seeds", type=int, default=30, help="Seeds per arm (default 30).")
    ap.add_argument("--out-dir", default="ql_m15_converged", help="Output folder.")
    ap.add_argument("--quick", action="store_true", help="Fast smoke test (3 seeds, shorter periods).")
    ap.add_argument("--skip-1c", action="store_true", help="Skip 1c trimmed ($1.00-$1.60) grid.")
    ap.add_argument("--skip-m15", action="store_true", help="Skip Calvano m=15 ($1.01-$1.57) grid.")
    ap.add_argument("--skip-interventions", action="store_true", help="Skip 3f | Sensitive H2 arms.")
    ap.add_argument("--skip-fullstate", action="store_true", help="Skip 3f full_state check on m=15.")
    ap.add_argument("--alpha", type=float, default=0.125, help="Learning rate (default 0.125, Calvano canonical).")
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--p-m15", type=int, default=8_000_000, help="Periods for m=15 compressed arms (default 8M).")
    ap.add_argument("--p-fs", type=int, default=20_000_000, help="Periods for 3f lossless full_state arms (default 20M).")
    ap.add_argument("--decay-target", type=float, default=15.0, help="beta_decay * periods (default 15.0 -> eps_end=3e-7).")
    ap.add_argument("--eval-window", type=int, default=10_000)
    ap.add_argument("--irf-horizon", type=int, default=20)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    n_seeds = 3 if args.quick else args.seeds

    p_1c = 2_000_000 if args.quick else 12_000_000
    p_m15 = 1_000_000 if args.quick else args.p_m15
    p_fs = 2_000_000 if args.quick else args.p_fs

    b_1c = args.decay_target / p_1c
    b_m15 = args.decay_target / p_m15
    b_fs = args.decay_target / p_fs

    print(
        f"Config: seeds={n_seeds}, alpha={args.alpha}, gamma={args.gamma}, "
        f"decay_target={args.decay_target} (eps_end={math.exp(-args.decay_target):.2e})"
    )
    print(
        f"Horizons: m15 compressed={p_m15:,} (225 states), "
        f"3f full_state={p_fs:,} (1,800 lossless symmetric states vs 3,375 raw)"
    )

    # 1. Print and save updated p_avg benchmarks
    print("\nComputing p_avg Table 15 benchmarks...")
    bm = build_benchmark_table()
    n_bad = check_against_benchmarks(bm)
    if n_bad:
        raise SystemExit(f"engine_numba.py disagrees with benchmarks.py in {n_bad} places; fix the engine first.")
    bm_rows = []
    for sens_key in ("high", "medium", "low"):
        for n in (3, 5, 7):
            bm_rows.append({"sensitivity": SENS_LABEL[sens_key], "firms": n, **bm[(sens_key, n)]})
    bm_df = pd.DataFrame(bm_rows)
    bm_df.to_csv(os.path.join(args.out_dir, "benchmarks_pavg.csv"), index=False)
    print(bm_df.to_string(index=False))

    # Price grids
    grid_1c = np.round(np.linspace(1.00, 1.60, 61), 2)     # 1c steps, 61 actions
    grid_m15 = np.round(np.linspace(1.01, 1.57, 15), 2)    # 4c steps, 15 actions (includes $1.01)

    jobs = []
    if not args.skip_1c:
        for sens in ("high", "medium"):
            for n in (3, 5, 7):
                jobs.append(("1c_61", grid_1c, "compressed", "baseline", n, sens, p_1c, b_1c, False, 0.0, 0.0, 0.0, 0.0))
        if not args.skip_interventions:
            jobs += [
                ("1c_61", grid_1c, "compressed", "pricing_noise",         3, "high", p_1c, b_1c, False, 0.05, 0.0,  0.0,  0.0),
                ("1c_61", grid_1c, "compressed", "market_share_noise",    3, "high", p_1c, b_1c, False, 0.0,  0.0,  0.05, 0.0),
                ("1c_61", grid_1c, "compressed", "rounding_prices_2c",    3, "high", p_1c, b_1c, False, 0.0,  0.02, 0.0,  0.0),
                ("1c_61", grid_1c, "compressed", "holding_price_changes", 3, "high", p_1c, b_1c, False, 0.0,  0.0,  0.0,  HOLD_LOCK_PROB),
            ]

    if not args.skip_m15:
        for sens in ("high", "medium"):
            for n in (3, 5, 7):
                jobs.append(("m15_4c", grid_m15, "compressed", "baseline", n, sens, p_m15, b_m15, False, 0.0, 0.0, 0.0, 0.0))
        if not args.skip_fullstate:
            for sens in ("high", "medium"):
                jobs.append(("m15_4c", grid_m15, "full_state", "baseline", 3, sens, p_fs, b_fs, True, 0.0, 0.0, 0.0, 0.0))
        if not args.skip_interventions:
            jobs += [
                ("m15_4c", grid_m15, "compressed", "pricing_noise",         3, "high", p_m15, b_m15, False, 0.05, 0.0,  0.0,  0.0),
                ("m15_4c", grid_m15, "compressed", "market_share_noise",    3, "high", p_m15, b_m15, False, 0.0,  0.0,  0.05, 0.0),
                ("m15_4c", grid_m15, "compressed", "rounding_prices_8c",    3, "high", p_m15, b_m15, False, 0.0,  0.08, 0.0,  0.0),
                ("m15_4c", grid_m15, "compressed", "holding_price_changes", 3, "high", p_m15, b_m15, False, 0.0,  0.0,  0.0,  HOLD_LOCK_PROB),
            ]
            if not args.skip_fullstate:
                jobs += [
                    ("m15_4c", grid_m15, "full_state", "pricing_noise",         3, "high", p_fs, b_fs, True, 0.05, 0.0,  0.0,  0.0),
                    ("m15_4c", grid_m15, "full_state", "market_share_noise",    3, "high", p_fs, b_fs, True, 0.0,  0.0,  0.05, 0.0),
                    ("m15_4c", grid_m15, "full_state", "rounding_prices_8c",    3, "high", p_fs, b_fs, True, 0.0,  0.08, 0.0,  0.0),
                    ("m15_4c", grid_m15, "full_state", "holding_price_changes", 3, "high", p_fs, b_fs, True, 0.0,  0.0,  0.0,  HOLD_LOCK_PROB),
                ]

    init_cache = {}
    full_rows = []
    ql_runs_rows = []
    irf_rows = []

    t0_all = time.time()
    for (gname, grid, smode, iv, n, sens, periods, bdec, fstate, onoise, oround, snoise, hprob) in jobs:
        beta = SENS_BETA[sens]
        b = bm[(sens, n)]
        ckey = (gname, n, sens)
        if ckey not in init_cache:
            init_cache[ckey] = compute_calvano_init_q(grid, n, beta, args.gamma)

        t0 = time.time()
        metrics, irfs = run_arm_seeds(
            n_seeds, n, beta, grid, init_cache[ckey], periods, args.eval_window,
            args.alpha, args.gamma, bdec, fstate, onoise, oround, snoise, hprob, args.irf_horizon,
        )
        dt = time.time() - t0

        denom_ipi = b["mono_jp"] - b["comp_jp"]
        for s_idx in range(n_seeds):
            jp, p_post, p_paid = metrics[s_idx, 0], metrics[s_idx, 1], metrics[s_idx, 2]
            i_pi = (jp - b["comp_jp"]) / denom_ipi if denom_ipi > 0 else float("nan")
            delta = (jp - STRAIGHT_C) / (STRAIGHT_M - STRAIGHT_C)
            m_paid_pct = ((p_paid - b["comp_paid"]) / b["comp_paid"]) * 100.0
            d_wedge_c = (p_post - p_paid) * 100.0
            profit_gap = MARKET_SIZE * (CHOKE_PRICE - p_paid) * (p_paid - UNIT_COST) - jp

            full_rows.append({
                "grid": gname,
                "state_mode": smode,
                "intervention": iv,
                "firms": n,
                "sensitivity": SENS_LABEL[sens],
                "price_sensitivity": sens,
                "beta": beta,
                "periods": periods,
                "beta_decay": bdec,
                "seed": s_idx,
                "mean_jp": round(jp, 4),
                "I_pi": round(i_pi, 4),
                "straight_Delta": round(delta, 4),
                "P_post": round(p_post, 4),
                "P_paid": round(p_paid, 4),
                "M_paid_pct": round(m_paid_pct, 2),
                "D_wedge_cents": round(d_wedge_c, 2),
                "profit_gap": round(profit_gap, 4),
                "converged_100k": int(metrics[s_idx, 3]),
                "final_stable_steps": int(metrics[s_idx, 4]),
                "converged_onpath_100k": int(metrics[s_idx, 5]),
                "final_onpath_stable_steps": int(metrics[s_idx, 6]),
                "eval_greedy_stable": int(metrics[s_idx, 7]),
                "visited_states_pct": round(metrics[s_idx, 8], 1),
                "visited_sa_pct": round(metrics[s_idx, 9], 1),
                "irf_p_pre": round(metrics[s_idx, 10], 4),
                "irf_dev_drop": round(metrics[s_idx, 11], 4),
                "irf_rival_retaliation": round(metrics[s_idx, 12], 4),
                "irf_recovery_ratio": round(metrics[s_idx, 13], 3) if metrics[s_idx, 13] == metrics[s_idx, 13] else np.nan,
                "irf_dev_deterred": int(metrics[s_idx, 14]),
            })

            # Compatibility export for export_report_assets.py (converged m15_4c baseline cells)
            if gname == "m15_4c" and smode == "compressed" and iv == "baseline":
                ql_runs_rows.append({
                    "price_sensitivity": sens,
                    "num_agents": n,
                    "periods": periods,
                    "seed": s_idx,
                    "ql_index": round(i_pi, 4),
                    "ql_P_post": round(p_post, 4),
                    "ql_P_paid": round(p_paid, 4),
                    "ql_mean_jp": round(jp, 4),
                })

        mean_irf = np.mean(irfs, axis=0)
        for step_k in range(args.irf_horizon + 2):
            irf_rows.append({
                "grid": gname,
                "state_mode": smode,
                "intervention": iv,
                "firms": n,
                "sensitivity": SENS_LABEL[sens],
                "t_rel": step_k - 1,
                "firm0_price": round(float(mean_irf[step_k, 0]), 4),
                "rivals_mean_price": round(float(mean_irf[step_k, 1]), 4),
                "p_min": round(float(mean_irf[step_k, 2]), 4),
                "joint_profit": round(float(mean_irf[step_k, 3]), 4),
            })

        mean_d = float(np.mean((metrics[:, 0] - STRAIGHT_C) / (STRAIGHT_M - STRAIGHT_C)))
        mean_i = float(np.mean((metrics[:, 0] - b["comp_jp"]) / denom_ipi))
        conv_pct = 100.0 * float(np.mean(metrics[:, 3]))
        onpath_pct = 100.0 * float(np.mean(metrics[:, 5]))
        eval_pct = 100.0 * float(np.mean(metrics[:, 7]))
        det_pct = 100.0 * float(np.mean(metrics[:, 14]))
        print(
            f"[{gname:6s} | {smode:10s} | {iv:21s}] {n}f {SENS_LABEL[sens]:9s} | "
            f"Delta={mean_d:.3f} I_pi={mean_i:.3f} | conv={conv_pct:4.0f}% onpath={onpath_pct:4.0f}% "
            f"eval={eval_pct:4.0f}% deterred={det_pct:4.0f}% ({dt:.1f}s)"
        )

    full_df = pd.DataFrame(full_rows)
    full_df.to_csv(os.path.join(args.out_dir, "ql_full_results.csv"), index=False)

    if ql_runs_rows:
        pd.DataFrame(ql_runs_rows).to_csv(os.path.join(args.out_dir, "ql_runs.csv"), index=False)

    pd.DataFrame(irf_rows).to_csv(os.path.join(args.out_dir, "ql_irf_trajectories.csv"), index=False)

    grp_cols = ["grid", "state_mode", "intervention", "firms", "sensitivity", "periods"]
    summ = full_df.groupby(grp_cols, as_index=False, sort=False).agg(
        seeds=("seed", "count"),
        mean_jp=("mean_jp", "mean"),
        sd_jp=("mean_jp", "std"),
        I_pi=("I_pi", "mean"),
        sd_I_pi=("I_pi", "std"),
        Delta=("straight_Delta", "mean"),
        sd_Delta=("straight_Delta", "std"),
        P_paid=("P_paid", "mean"),
        M_paid_pct=("M_paid_pct", "mean"),
        P_post=("P_post", "mean"),
        D_wedge_c=("D_wedge_cents", "mean"),
        profit_gap=("profit_gap", "mean"),
        conv_pct=("converged_100k", lambda x: 100.0 * x.mean()),
        onpath_conv_pct=("converged_onpath_100k", lambda x: 100.0 * x.mean()),
        eval_stable_pct=("eval_greedy_stable", lambda x: 100.0 * x.mean()),
        vis_sa_pct=("visited_sa_pct", "mean"),
        irf_retal=("irf_rival_retaliation", "mean"),
        irf_recov=("irf_recovery_ratio", "mean"),
        irf_deter_pct=("irf_dev_deterred", lambda x: 100.0 * x.mean()),
    ).round(4)
    summ.to_csv(os.path.join(args.out_dir, "ql_summary_by_arm.csv"), index=False)

    print(f"\nFinished all arms in {time.time() - t0_all:.1f}s. Files written to ./{args.out_dir}/:")
    print("  - benchmarks_pavg.csv")
    print(f"  - ql_runs.csv                 (drop-in for export_report_assets.py; set QL_FIG_PERIODS={p_m15})")
    print("  - ql_full_results.csv         (per-seed metrics, convergence & IRF diagnostics)")
    print("  - ql_summary_by_arm.csv       (arm means, SDs, strict/on-path convergence % and IRF deterrence %)")
    print("  - ql_irf_trajectories.csv     (mean forced-undercut paths t = -1..20)")
    print("\n=== SUMMARY BY ARM ===")
    cols = [
        "grid", "state_mode", "intervention", "firms", "sensitivity",
        "Delta", "I_pi", "P_paid", "conv_pct", "onpath_conv_pct", "eval_stable_pct", "irf_deter_pct",
    ]
    print(summ[cols].to_string(index=False))


if __name__ == "__main__":
    main()
