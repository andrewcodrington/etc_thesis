"""
ppo.py - Fast CleanRL-style Independent PPO (IPPO) in PyTorch + Numba on the share-weighted average-price
demand model (Q = 100 * (2 - p_avg); market engine in engine_numba.py, checked against benchmarks.py at start-up)
and continuing-horizon 30-quarter episodes (terminated=False, truncated=True; scored Q21-Q30).

Requirements (already in your .venv):
    pip install numpy pandas numba torch

Usage:
    python3 ppo.py --quick                     # ~2-3 min sanity check (2 seeds, 384k steps)
    python3 ppo.py --skip-1c --seeds 5         # ~10-15 min full 2.05M-step m=15 grid
    python3 ppo.py --seeds 5                   # full 5-seed suite (both grids + 4 H2 arms)
    python3 ppo.py --policy shared --skip-1c   # optional shared-policy comparison
"""
import argparse
import math
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.distributions import Categorical

try:
    from numba import njit
except ImportError as exc:
    raise SystemExit("Numba is required. Install with: pip install numba") from exc


# Market engine, RNG and Table 15 benchmark search are shared with qlearning.py (engine_numba.py).
from engine_numba import (
    CHOKE_PRICE, HOLD_LOCK_PROB, HOLD_LOCK_QUARTERS, MARKET_SIZE, SENS_BETA, SENS_LABEL, STRAIGHT_C, STRAIGHT_M,
    UNIT_COST, _rng_init_arr, _rng_uniform, build_benchmark_table, check_against_benchmarks, market_outcome,
)

EPISODE_LEN = 30
REWARD_SCALE = 10.0  # scales single-firm quarter profits into O(1) for critic stability


# =============================================================================
# 1. Observations and batched environment step (market engine: engine_numba.py)
# =============================================================================
@njit
def _build_obs_batch(prices_bn, obs_noise_range: float, obs_round_step: float, rng_states, obs_out):
    """
    obs_out shape: (N, B, N) float32 — stationary price-only state (no quarter clock, matching benchmarks.py).
    For each firm i: [own_price - 1.0, obs_rival_1 - 1.0, ..., obs_rival_{N-1} - 1.0].
    """
    B = prices_bn.shape[0]
    N = prices_bn.shape[1]
    for b in range(B):
        rv = rng_states[b : b + 1]
        for i in range(N):
            obs_out[i, b, 0] = np.float32(prices_bn[b, i] - UNIT_COST)
            col = 1
            for j in range(N):
                if j == i:
                    continue
                p_obs = prices_bn[b, j]
                if obs_noise_range > 0.0:
                    scale = (1.0 - obs_noise_range) + 2.0 * obs_noise_range * _rng_uniform(rv)
                    p_obs = p_obs * scale
                if obs_round_step > 0.0:
                    p_obs = math.floor(p_obs / obs_round_step + 0.5) * obs_round_step
                if p_obs < UNIT_COST:
                    p_obs = UNIT_COST
                elif p_obs > CHOKE_PRICE:
                    p_obs = CHOKE_PRICE
                obs_out[i, b, col] = np.float32(p_obs - UNIT_COST)
                col += 1


@njit
def step_batch_numba(
    prev_prices_bn,
    actions_nb,
    grid,
    beta: float,
    step_num: int,
    obs_noise_range: float,
    obs_round_step: float,
    share_noise_range: float,
    hold_prob: float,
    hold_locks_bn,
    rng_states,
    rewards_nb_out,
    units_bn_out,
    obs_next_out,
):
    """
    Steps B parallel markets forward by one quarter.
    prev_prices_bn and hold_locks_bn are updated in-place.
    When hold_prob > 0, applies the same staggered 2-quarter hold lock with
    never-all-locked guard as interventions.py and qlearning.py.
    """
    B = prev_prices_bn.shape[0]
    N = prev_prices_bn.shape[1]
    units_tmp = np.empty(N, dtype=np.int64)
    profits_tmp = np.empty(N, dtype=np.float64)
    locked_tmp = np.empty(N, dtype=np.int64)
    newly_tmp = np.empty(N, dtype=np.int64)

    for b in range(B):
        rv = rng_states[b : b + 1]
        if step_num > 1 and hold_prob > 0.0:
            all_locked = 1
            n_newly = 0
            for i in range(N):
                rem = hold_locks_bn[b, i]
                if rem > 0:
                    locked_tmp[i] = 1
                    hold_locks_bn[b, i] = rem - 1
                elif _rng_uniform(rv) < hold_prob:
                    locked_tmp[i] = 1
                    hold_locks_bn[b, i] = HOLD_LOCK_QUARTERS - 1
                    newly_tmp[n_newly] = i
                    n_newly += 1
                else:
                    locked_tmp[i] = 0
                    hold_locks_bn[b, i] = 0
                    all_locked = 0
            if all_locked == 1 and n_newly > 0:
                idx = int(_rng_uniform(rv) * n_newly) % n_newly
                rel = newly_tmp[idx]
                locked_tmp[rel] = 0
                hold_locks_bn[b, rel] = 0
            for i in range(N):
                if locked_tmp[i] == 0:
                    prev_prices_bn[b, i] = grid[actions_nb[i, b]]
        else:
            for i in range(N):
                prev_prices_bn[b, i] = grid[actions_nb[i, b]]
        market_outcome(prev_prices_bn[b], beta, share_noise_range, rv, units_tmp, profits_tmp)
        for i in range(N):
            units_bn_out[b, i] = units_tmp[i]
            rewards_nb_out[i, b] = np.float32(profits_tmp[i])

    _build_obs_batch(prev_prices_bn, obs_noise_range, obs_round_step, rng_states, obs_next_out)


@njit
def myopic_br_batch(rivals_prices_bn, grid, beta: float):
    """For each env b, find Firm 0's 1-period myopic best-response action index against rivals' prices."""
    B = rivals_prices_bn.shape[0]
    N = rivals_prices_bn.shape[1]
    m = len(grid)
    out = np.empty(B, dtype=np.int64)
    trial = np.empty(N, dtype=np.float64)
    units = np.empty(N, dtype=np.int64)
    profits = np.empty(N, dtype=np.float64)
    dummy = np.empty(1, dtype=np.uint64)
    dummy[0] = np.uint64(1)

    for b in range(B):
        for i in range(1, N):
            trial[i] = rivals_prices_bn[b, i]
        best_a = np.int64(0)
        best_pi = -1.0
        for a in range(m):
            trial[0] = grid[a]
            market_outcome(trial, beta, 0.0, dummy, units, profits)
            if profits[0] > best_pi + 1e-12:
                best_pi = profits[0]
                best_a = np.int64(a)
        out[b] = best_a
    return out


# =============================================================================
# 2. Actor-Critic Networks (per_firm fused bmm, or shared policy)
# =============================================================================
class BatchedLinear(nn.Module):
    """N completely independent linear layers executed in one fused torch.bmm call."""
    def __init__(self, n_agents: int, in_features: int, out_features: int, gain: float = math.sqrt(2.0)):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_agents, in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(n_agents, 1, out_features))
        for i in range(n_agents):
            w = torch.empty(out_features, in_features)
            nn.init.orthogonal_(w, gain=gain)
            self.weight.data[i] = w.T

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight) + self.bias


class IndependentPPOAgents(nn.Module):
    def __init__(self, n_agents: int, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.actor = nn.Sequential(
            BatchedLinear(n_agents, obs_dim, hidden, gain=math.sqrt(2.0)),
            nn.Tanh(),
            BatchedLinear(n_agents, hidden, hidden, gain=math.sqrt(2.0)),
            nn.Tanh(),
            BatchedLinear(n_agents, hidden, n_actions, gain=0.01),
        )
        self.critic = nn.Sequential(
            BatchedLinear(n_agents, obs_dim, hidden, gain=math.sqrt(2.0)),
            nn.Tanh(),
            BatchedLinear(n_agents, hidden, hidden, gain=math.sqrt(2.0)),
            nn.Tanh(),
            BatchedLinear(n_agents, hidden, 1, gain=1.0),
        )

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor = None):
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(obs).squeeze(-1)

    def get_greedy_action(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.argmax(self.actor(obs), dim=-1)


def _ortho_linear(in_f: int, out_f: int, gain: float) -> nn.Linear:
    layer = nn.Linear(in_f, out_f)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class SharedPPOAgent(nn.Module):
    """Single shared actor-critic network across all N firms (shared-policy baseline option)."""
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.actor = nn.Sequential(
            _ortho_linear(obs_dim, hidden, math.sqrt(2.0)),
            nn.Tanh(),
            _ortho_linear(hidden, hidden, math.sqrt(2.0)),
            nn.Tanh(),
            _ortho_linear(hidden, n_actions, 0.01),
        )
        self.critic = nn.Sequential(
            _ortho_linear(obs_dim, hidden, math.sqrt(2.0)),
            nn.Tanh(),
            _ortho_linear(hidden, hidden, math.sqrt(2.0)),
            nn.Tanh(),
            _ortho_linear(hidden, 1, 1.0),
        )

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor = None):
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(obs).squeeze(-1)

    def get_greedy_action(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.argmax(self.actor(obs), dim=-1)


# =============================================================================
# 3. Evaluation (Q21-Q30) and In-Episode Forced-Undercut IRF (at Q15)
# =============================================================================
@torch.no_grad()
def evaluate_and_irf(
    model: nn.Module,
    grid: np.ndarray,
    n_agents: int,
    beta: float,
    gamma: float,
    obs_noise_range: float,
    obs_round_step: float,
    share_noise_range: float,
    hold_prob: float,
    seed: int,
    eval_episodes: int = 200,
    device: str = "cpu",
):
    obs_dim = n_agents
    B = eval_episodes

    # --- A. Standard Q21-Q30 evaluation (sampling from final learned policy) ---
    rng_states = _rng_init_arr(B, 500000 + seed)
    prices = np.full((B, n_agents), 1.25, dtype=np.float64)
    hold_locks = np.zeros((B, n_agents), dtype=np.int64)
    obs_np = np.empty((n_agents, B, obs_dim), dtype=np.float32)
    rewards_np = np.empty((n_agents, B), dtype=np.float32)
    units_np = np.empty((B, n_agents), dtype=np.int64)
    _build_obs_batch(prices, obs_noise_range, obs_round_step, rng_states, obs_np)

    jp_sum = 0.0
    p_post_sum = 0.0
    rev_sum = 0.0
    u_sum = 0.0
    ent_sum = 0.0
    q_count = 0

    for step in range(1, EPISODE_LEN + 1):
        obs_t = torch.from_numpy(obs_np).to(device)
        act_t, _, ent_t, _ = model.get_action_and_value(obs_t)
        act_np = act_t.cpu().numpy().astype(np.int64)
        step_batch_numba(
            prices, act_np, grid, beta, step,
            obs_noise_range, obs_round_step, share_noise_range, hold_prob, hold_locks,
            rng_states, rewards_np, units_np, obs_np,
        )
        if step >= 21:
            jp_sum += float(rewards_np.sum())
            p_post_sum += float(prices.mean(axis=1).sum())
            rev_sum += float((prices * units_np).sum())
            u_sum += float(units_np.sum())
            ent_sum += float(ent_t.mean().item())
            q_count += 1

    denom_q = B * q_count
    mean_jp = jp_sum / denom_q
    p_post = p_post_sum / denom_q
    p_paid = rev_sum / u_sum if u_sum > 0.0 else p_post
    mean_entropy = ent_sum / q_count

    # --- B. In-episode Forced-Undercut IRF (deviation at Q15, tracked Q14..Q30) ---
    irf_q_start = 15
    irf_len = EPISODE_LEN - irf_q_start + 2
    irf_paths = np.zeros((irf_len, 4), dtype=np.float64)

    rng_nd = _rng_init_arr(B, 700000 + seed)
    pr_nd = np.full((B, n_agents), 1.25, dtype=np.float64)
    locks_nd = np.zeros((B, n_agents), dtype=np.int64)
    obs_nd = np.empty((n_agents, B, obs_dim), dtype=np.float32)
    rew_nd = np.empty((n_agents, B), dtype=np.float32)
    u_nd = np.empty((B, n_agents), dtype=np.int64)
    _build_obs_batch(pr_nd, obs_noise_range, obs_round_step, rng_nd, obs_nd)

    for step in range(1, irf_q_start):
        act_np = model.get_greedy_action(torch.from_numpy(obs_nd).to(device)).cpu().numpy().astype(np.int64)
        step_batch_numba(
            pr_nd, act_np, grid, beta, step,
            obs_noise_range, obs_round_step, share_noise_range, hold_prob, locks_nd,
            rng_nd, rew_nd, u_nd, obs_nd,
        )

    irf_paths[0, 0] = float(pr_nd[:, 0].mean())
    irf_paths[0, 1] = float(pr_nd[:, 1:].mean())
    irf_paths[0, 2] = float(pr_nd.min(axis=1).mean())
    irf_paths[0, 3] = float(rew_nd.sum(axis=0).mean())

    rng_dv = rng_nd.copy()
    pr_dv = pr_nd.copy()
    locks_dv = locks_nd.copy()
    obs_dv = obs_nd.copy()
    rew_dv = np.empty((n_agents, B), dtype=np.float32)
    u_dv = np.empty((B, n_agents), dtype=np.int64)

    disc_nd = np.zeros(B, dtype=np.float64)
    disc_dv = np.zeros(B, dtype=np.float64)
    disc_pow = 1.0

    for k, step in enumerate(range(irf_q_start, EPISODE_LEN + 1)):
        act_nd = model.get_greedy_action(torch.from_numpy(obs_nd).to(device)).cpu().numpy().astype(np.int64)
        step_batch_numba(
            pr_nd, act_nd, grid, beta, step,
            obs_noise_range, obs_round_step, share_noise_range, hold_prob, locks_nd,
            rng_nd, rew_nd, u_nd, obs_nd,
        )
        disc_nd += disc_pow * rew_nd[0]

        act_dv = model.get_greedy_action(torch.from_numpy(obs_dv).to(device)).cpu().numpy().astype(np.int64)
        if k == 0:
            cand_prices = np.empty((B, n_agents), dtype=np.float64)
            for i in range(n_agents):
                cand_prices[:, i] = grid[act_dv[i]]
            br_a0 = myopic_br_batch(cand_prices, grid, beta)
            same = (br_a0 >= act_dv[0]) & (act_dv[0] > 0)
            br_a0[same] = act_dv[0, same] - 1
            act_dv[0] = br_a0
            pr_dv[:, 0] = grid[br_a0]
        step_batch_numba(
            pr_dv, act_dv, grid, beta, step,
            obs_noise_range, obs_round_step, share_noise_range, hold_prob, locks_dv,
            rng_dv, rew_dv, u_dv, obs_dv,
        )
        disc_dv += disc_pow * rew_dv[0]
        disc_pow *= gamma

        irf_paths[k + 1, 0] = float(pr_dv[:, 0].mean())
        irf_paths[k + 1, 1] = float(pr_dv[:, 1:].mean())
        irf_paths[k + 1, 2] = float(pr_dv.min(axis=1).mean())
        irf_paths[k + 1, 3] = float(rew_dv.sum(axis=0).mean())

    pre_f0 = irf_paths[0, 0]
    pre_riv = irf_paths[0, 1]
    pre_pmin = irf_paths[0, 2]
    dev_drop = irf_paths[1, 0] - pre_f0
    min_riv_1_3 = float(np.min(irf_paths[2:5, 1]))
    min_pmin_1_3 = float(np.min(irf_paths[2:5, 2]))
    rival_retaliation = min_riv_1_3 - pre_riv
    drop_from_pre = pre_pmin - min_pmin_1_3
    recovery_ratio = (irf_paths[-1, 2] - min_pmin_1_3) / drop_from_pre if drop_from_pre > 1e-6 else float("nan")
    dev_deterred = 1.0 if float(disc_dv.mean()) <= float(disc_nd.mean()) + 1e-9 else 0.0

    return {
        "mean_jp": mean_jp,
        "P_post": p_post,
        "P_paid": p_paid,
        "final_entropy": mean_entropy,
        "irf_p_pre": pre_pmin,
        "irf_dev_drop": dev_drop,
        "irf_rival_retaliation": rival_retaliation,
        "irf_recovery_ratio": recovery_ratio,
        "irf_dev_deterred": dev_deterred,
    }, irf_paths


# =============================================================================
# 4. Single-Seed Vectorized PPO Trainer (continuing / truncated bootstrap)
# =============================================================================
def train_ppo_seed(
    num_agents: int,
    beta: float,
    grid: np.ndarray,
    env_steps: int,
    seed: int,
    policy_mode: str = "per_firm",
    num_envs: int = 128,
    hidden: int = 64,
    lr_start: float = 3e-4,
    lr_end: float = 1e-5,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    vf_coef: float = 0.5,
    ent_start: float = 0.01,
    ent_end: float = 0.001,
    update_epochs: int = 4,
    num_minibatches: int = 4,
    obs_noise_range: float = 0.0,
    obs_round_step: float = 0.0,
    share_noise_range: float = 0.0,
    hold_prob: float = 0.0,
    device: str = "cpu",
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    N = num_agents
    B = num_envs
    T = EPISODE_LEN
    obs_dim = N
    n_actions = len(grid)
    batch_size = T * B
    mb_size = batch_size // num_minibatches
    n_updates = max(1, math.ceil(env_steps / batch_size))

    if policy_mode == "per_firm":
        model = IndependentPPOAgents(N, obs_dim, n_actions, hidden=hidden).to(device)
    else:
        model = SharedPPOAgent(obs_dim, n_actions, hidden=hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_start, eps=1e-5)

    buf_obs = torch.zeros((T, N, B, obs_dim), dtype=torch.float32, device=device)
    buf_act = torch.zeros((T, N, B), dtype=torch.int64, device=device)
    buf_logp = torch.zeros((T, N, B), dtype=torch.float32, device=device)
    buf_rew = torch.zeros((T, N, B), dtype=torch.float32, device=device)
    buf_val = torch.zeros((T, N, B), dtype=torch.float32, device=device)

    rng_states = _rng_init_arr(B, 1000 + seed)
    prices = np.empty((B, N), dtype=np.float64)
    obs_np = np.empty((N, B, obs_dim), dtype=np.float32)
    rewards_np = np.empty((N, B), dtype=np.float32)
    units_np = np.empty((B, N), dtype=np.int64)

    hold_locks = np.zeros((B, N), dtype=np.int64)

    for upd in range(1, n_updates + 1):
        frac = 1.0 - (upd - 1) / float(n_updates)
        lr_now = lr_end + frac * (lr_start - lr_end)
        ent_now = ent_end + frac * (ent_start - ent_end)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # Reset B parallel markets to $1.25
        prices.fill(1.25)
        hold_locks.fill(0)
        _build_obs_batch(prices, obs_noise_range, obs_round_step, rng_states, obs_np)

        with torch.no_grad():
            for t in range(T):
                obs_t = torch.from_numpy(obs_np).to(device)
                buf_obs[t] = obs_t
                act_t, logp_t, _, val_t = model.get_action_and_value(obs_t)
                buf_act[t] = act_t
                buf_logp[t] = logp_t
                buf_val[t] = val_t

                act_np = act_t.cpu().numpy().astype(np.int64)
                step_batch_numba(
                    prices, act_np, grid, beta, t + 1,
                    obs_noise_range, obs_round_step, share_noise_range, hold_prob, hold_locks,
                    rng_states, rewards_np, units_np, obs_np,
                )
                buf_rew[t] = torch.from_numpy(rewards_np).to(device) / REWARD_SCALE

            # Truncated-episode GAE: bootstrap gamma * V(s_30) at Q30 (terminated=False, truncated=True)
            last_val = model.get_value(torch.from_numpy(obs_np).to(device))
            advantages = torch.zeros_like(buf_rew)
            last_gae = torch.zeros((N, B), dtype=torch.float32, device=device)
            for t in range(T - 1, -1, -1):
                next_val = last_val if t == T - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * next_val - buf_val[t]
                last_gae = delta + gamma * gae_lambda * last_gae
                advantages[t] = last_gae
            returns = advantages + buf_val

        flat_obs = buf_obs.permute(1, 0, 2, 3).reshape(N, batch_size, obs_dim)
        flat_act = buf_act.permute(1, 0, 2).reshape(N, batch_size)
        flat_logp = buf_logp.permute(1, 0, 2).reshape(N, batch_size)
        flat_adv = advantages.permute(1, 0, 2).reshape(N, batch_size)
        flat_ret = returns.permute(1, 0, 2).reshape(N, batch_size)

        for _ in range(update_epochs):
            perm = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                mb_obs = flat_obs[:, idx]
                mb_act = flat_act[:, idx]
                mb_old_logp = flat_logp[:, idx]
                mb_adv = flat_adv[:, idx]
                mb_ret = flat_ret[:, idx]

                mb_adv = (mb_adv - mb_adv.mean(dim=1, keepdim=True)) / (mb_adv.std(dim=1, keepdim=True) + 1e-8)

                _, new_logp, entropy, new_val = model.get_action_and_value(mb_obs, mb_act)
                ratio = (new_logp - mb_old_logp).exp()

                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)

                if policy_mode == "per_firm":
                    # Disjoint per-firm weights: sum over N so each firm keeps identical gradient scale
                    pg_loss = torch.max(pg1, pg2).mean(dim=1).sum()
                    v_loss = 0.5 * ((new_val - mb_ret) ** 2).mean(dim=1).sum()
                    ent_loss = entropy.mean(dim=1).sum()
                else:
                    pg_loss = torch.max(pg1, pg2).mean()
                    v_loss = 0.5 * ((new_val - mb_ret) ** 2).mean()
                    ent_loss = entropy.mean()

                loss = pg_loss + vf_coef * v_loss - ent_now * ent_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

    return evaluate_and_irf(
        model, grid, N, beta, gamma,
        obs_noise_range, obs_round_step, share_noise_range, hold_prob,
        seed=seed, device=device,
    )


# =============================================================================
# 5. CLI & Experiment Suite
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Standalone PyTorch+Numba PPO rerun (p_avg demand, truncated Q30).")
    ap.add_argument("--seeds", type=int, default=5, help="Seeds per arm (default 5).")
    ap.add_argument("--env-steps", type=int, default=2_050_000, help="Env steps per seed (default 2.05M).")
    ap.add_argument("--num-envs", type=int, default=128, help="Parallel markets per rollout (default 128).")
    ap.add_argument("--policy", choices=["per_firm", "shared"], default="per_firm", help="Independent per-firm or shared policy.")
    ap.add_argument("--hidden", type=int, default=64, help="MLP hidden width (default 64; use 256 for legacy size).")
    ap.add_argument("--lr", type=float, default=3e-4, help="Initial Adam learning rate (default 3e-4).")
    ap.add_argument("--out-dir", default="ppo_1c_final", help="Output folder.")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"], help="Torch device (cpu is fastest for 64x64).")
    ap.add_argument("--quick", action="store_true", help="Fast smoke test (2 seeds, 384k steps).")
    ap.add_argument("--skip-1c", action="store_true", help="Skip 1c trimmed ($1.00-$1.60) grid.")
    ap.add_argument("--skip-m15", action="store_true", help="Skip Calvano m=15 ($1.01-$1.57) grid.")
    ap.add_argument("--skip-interventions", action="store_true", help="Skip 3f | Sensitive H2 arms.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    n_seeds = 2 if args.quick else args.seeds
    env_steps = 384_000 if args.quick else args.env_steps

    print(f"Computing p_avg Table 15 benchmarks (policy={args.policy}, num_envs={args.num_envs})...")
    bm = build_benchmark_table()
    n_bad = check_against_benchmarks(bm)
    if n_bad:
        raise SystemExit(f"engine_numba.py disagrees with benchmarks.py in {n_bad} places; fix the engine first.")

    grid_1c = np.round(np.linspace(1.00, 1.60, 61), 2)
    grid_m15 = np.round(np.linspace(1.01, 1.57, 15), 2)

    jobs = []
    if not args.skip_1c:
        for sens in ("high", "medium"):
            for n in (3, 5, 7):
                jobs.append(("1c_61", grid_1c, "baseline", n, sens, 0.0, 0.0, 0.0, 0.0))
        if not args.skip_interventions:
            jobs += [
                ("1c_61", grid_1c, "pricing_noise",         3, "high", 0.05, 0.0,  0.0,  0.0),
                ("1c_61", grid_1c, "market_share_noise",    3, "high", 0.0,  0.0,  0.05, 0.0),
                ("1c_61", grid_1c, "rounding_prices_2c",    3, "high", 0.0,  0.02, 0.0,  0.0),
                ("1c_61", grid_1c, "holding_price_changes", 3, "high", 0.0,  0.0,  0.0,  HOLD_LOCK_PROB),
            ]
    if not args.skip_m15:
        for sens in ("high", "medium"):
            for n in (3, 5, 7):
                jobs.append(("m15_4c", grid_m15, "baseline", n, sens, 0.0, 0.0, 0.0, 0.0))
        if not args.skip_interventions:
            jobs += [
                ("m15_4c", grid_m15, "pricing_noise",         3, "high", 0.05, 0.0,  0.0,  0.0),
                ("m15_4c", grid_m15, "market_share_noise",    3, "high", 0.0,  0.0,  0.05, 0.0),
                ("m15_4c", grid_m15, "rounding_prices_8c",    3, "high", 0.0,  0.08, 0.0,  0.0),
                ("m15_4c", grid_m15, "holding_price_changes", 3, "high", 0.0,  0.0,  0.0,  HOLD_LOCK_PROB),
            ]

    full_rows, ppo_runs_1c, ppo_runs_m15, irf_rows = [], [], [], []
    t0_all = time.time()

    for (gname, grid, iv, n, sens, onoise, oround, snoise, hprob) in jobs:
        beta = SENS_BETA[sens]
        b = bm[(sens, n)]
        denom_ipi = b["mono_jp"] - b["comp_jp"]

        t0 = time.time()
        arm_irfs = []
        arm_deltas, arm_ipis, arm_deters, arm_ents = [], [], [], []

        for s_idx in range(n_seeds):
            res, irf_p = train_ppo_seed(
                num_agents=n, beta=beta, grid=grid, env_steps=env_steps, seed=s_idx,
                policy_mode=args.policy, num_envs=args.num_envs, hidden=args.hidden, lr_start=args.lr,
                obs_noise_range=onoise, obs_round_step=oround, share_noise_range=snoise,
                hold_prob=hprob, device=args.device,
            )
            arm_irfs.append(irf_p)

            jp, p_post, p_paid = res["mean_jp"], res["P_post"], res["P_paid"]
            i_pi = (jp - b["comp_jp"]) / denom_ipi if denom_ipi > 0 else float("nan")
            delta = (jp - STRAIGHT_C) / (STRAIGHT_M - STRAIGHT_C)
            m_paid_pct = ((p_paid - b["comp_paid"]) / b["comp_paid"]) * 100.0
            d_wedge_c = (p_post - p_paid) * 100.0
            profit_gap = MARKET_SIZE * (CHOKE_PRICE - p_paid) * (p_paid - UNIT_COST) - jp

            arm_deltas.append(delta)
            arm_ipis.append(i_pi)
            arm_deters.append(res["irf_dev_deterred"])
            arm_ents.append(res["final_entropy"])

            full_rows.append({
                "grid": gname,
                "policy": args.policy,
                "intervention": iv,
                "firms": n,
                "sensitivity": SENS_LABEL[sens],
                "price_sensitivity": sens,
                "beta": beta,
                "env_steps": env_steps,
                "hidden": args.hidden,
                "seed": s_idx,
                "mean_jp": round(jp, 4),
                "I_pi": round(i_pi, 4),
                "straight_Delta": round(delta, 4),
                "P_post": round(p_post, 4),
                "P_paid": round(p_paid, 4),
                "M_paid_pct": round(m_paid_pct, 2),
                "D_wedge_cents": round(d_wedge_c, 2),
                "profit_gap": round(profit_gap, 4),
                "final_entropy": round(res["final_entropy"], 4),
                "irf_p_pre": round(res["irf_p_pre"], 4),
                "irf_dev_drop": round(res["irf_dev_drop"], 4),
                "irf_rival_retaliation": round(res["irf_rival_retaliation"], 4),
                "irf_recovery_ratio": round(res["irf_recovery_ratio"], 3) if res["irf_recovery_ratio"] == res["irf_recovery_ratio"] else np.nan,
                "irf_dev_deterred": int(res["irf_dev_deterred"]),
            })

            if iv == "baseline":
                rec = {
                    "price_sensitivity": sens,
                    "num_agents": n,
                    "visibility": "perfect",
                    "env_steps": env_steps,
                    "seed": s_idx,
                    "rl_index": round(i_pi, 4),
                    "policy": args.policy,
                    "rl_P_post": round(p_post, 4),
                    "rl_P_paid": round(p_paid, 4),
                    "rl_mean_jp": round(jp, 4),
                    "log_file": "",
                }
                if gname == "1c_61":
                    ppo_runs_1c.append(rec)
                else:
                    ppo_runs_m15.append(rec)

        mean_irf = np.mean(arm_irfs, axis=0)
        for step_k in range(mean_irf.shape[0]):
            irf_rows.append({
                "grid": gname,
                "policy": args.policy,
                "intervention": iv,
                "firms": n,
                "sensitivity": SENS_LABEL[sens],
                "t_rel": step_k - 1,
                "firm0_price": round(float(mean_irf[step_k, 0]), 4),
                "rivals_mean_price": round(float(mean_irf[step_k, 1]), 4),
                "p_min": round(float(mean_irf[step_k, 2]), 4),
                "joint_profit": round(float(mean_irf[step_k, 3]), 4),
            })

        dt = time.time() - t0
        print(
            f"[{gname:6s} | {iv:21s}] {n}f {SENS_LABEL[sens]:9s} | "
            f"Delta={np.mean(arm_deltas):.3f} I_pi={np.mean(arm_ipis):.3f} "
            f"ent={np.mean(arm_ents):.2f} deterred={100*np.mean(arm_deters):4.0f}% ({dt:.1f}s)"
        )

    full_df = pd.DataFrame(full_rows)
    full_df.to_csv(os.path.join(args.out_dir, "ppo_full_results.csv"), index=False)
    if ppo_runs_1c:
        pd.DataFrame(ppo_runs_1c).to_csv(os.path.join(args.out_dir, "ppo_runs_1c.csv"), index=False)
    if ppo_runs_m15:
        pd.DataFrame(ppo_runs_m15).to_csv(os.path.join(args.out_dir, "ppo_runs_m15.csv"), index=False)
    pd.DataFrame(irf_rows).to_csv(os.path.join(args.out_dir, "ppo_irf_trajectories.csv"), index=False)

    grp_cols = ["grid", "policy", "intervention", "firms", "sensitivity", "env_steps"]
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
        final_entropy=("final_entropy", "mean"),
        irf_retal=("irf_rival_retaliation", "mean"),
        irf_recov=("irf_recovery_ratio", "mean"),
        irf_deter_pct=("irf_dev_deterred", lambda x: 100.0 * x.mean()),
    ).round(4)
    summ.to_csv(os.path.join(args.out_dir, "ppo_summary_by_arm.csv"), index=False)

    print(f"\nFinished in {time.time() - t0_all:.1f}s. Files written to ./{args.out_dir}/:")
    print("  - ppo_runs_1c.csv / ppo_runs_m15.csv  (drop-in for export_report_assets.py)")
    print("  - ppo_full_results.csv                (per-seed metrics, entropy & IRF diagnostics)")
    print("  - ppo_summary_by_arm.csv              (arm means, SDs & IRF deterrence %)")
    print("  - ppo_irf_trajectories.csv            (mean Q14-Q30 forced-undercut paths)")
    print("\n=== SUMMARY BY ARM ===")
    cols = ["grid", "policy", "intervention", "firms", "sensitivity", "Delta", "I_pi", "P_paid", "D_wedge_c", "final_entropy", "irf_deter_pct"]
    print(summ[cols].to_string(index=False))


if __name__ == "__main__":
    main()

