"""
engine_numba.py - Numba copy of the average-price market engine, RNG and Table 15 benchmark search, shared by
qlearning.py and ppo.py. benchmarks.py is the plain-Python reference (used by the LLM harness, the scripted-rival
suite and scoring); qlearning.py and ppo.py check this engine against it at start-up.

    s_i   = (2 - p_i) / sum_j(2 - p_j)
    s'_k  = beta * s_k  for p_k > p_min; cheapest firm(s) split (1 - beta) * sum_{dearer} s_k
    p_avg = sum_i(s'_i * p_i)
    Q     = 100 * (2 - p_avg)
    q_i   = whole units, rounded half to even after dropping float error
    pi_i  = (p_i - 1.00) * q_i

Usage: python3 engine_numba.py   -> checks this engine against benchmarks.py's Table 15 benchmarks
"""
import numpy as np

try:
    from numba import njit
except ImportError as exc:
    raise SystemExit("Numba is required. Install with: pip install numba") from exc


UNIT_COST = 1.00
CHOKE_PRICE = 2.00
MARKET_SIZE = 100.0
STRAIGHT_C = 0.99
STRAIGHT_M = 25.00

SENS_BETA = {"high": 0.0, "medium": 0.5, "low": 1.0}
SENS_LABEL = {"high": "Sensitive", "medium": "Medium", "low": "Insensitive"}

HOLD_LOCK_QUARTERS = 2
HOLD_LOCK_PROB = 1.0 / 3.0


# =============================================================================
# 1. Deterministic Numba PRNG (xorshift64* + splitmix64)
# =============================================================================
@njit
def _rng_init(seed: int):
    z = np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    if z == np.uint64(0):
        z = np.uint64(1)
    out = np.empty(1, dtype=np.uint64)
    out[0] = z
    return out


@njit
def _rng_next_u64(state):
    x = state[0]
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    state[0] = x
    return x * np.uint64(2685821657736338717)


@njit
def _rng_uniform(state):
    return np.float64(_rng_next_u64(state) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit
def _rng_randint(state, high: int):
    return np.int64(_rng_next_u64(state) % np.uint64(high))


# =============================================================================
# 2. Updated Market Engine (share-weighted average-price demand)
# =============================================================================
@njit
def market_outcome(prices, beta: float, share_noise_range: float, rng, units_out, profits_out):
    n = len(prices)
    min_p = prices[0]
    for i in range(1, n):
        if prices[i] < min_p:
            min_p = prices[i]

    probs = np.empty(n, dtype=np.float64)
    w_sum = 0.0
    for i in range(n):
        w = CHOKE_PRICE - prices[i]
        if w < 0.0:
            w = 0.0
        probs[i] = w
        w_sum += w

    if w_sum > 0.0:
        inv = 1.0 / w_sum
        for i in range(n):
            probs[i] *= inv
    else:
        eq = 1.0 / n
        for i in range(n):
            probs[i] = eq

    # Step 2: buyer switching
    if beta < 1.0:
        n_low = 0
        high_sum = 0.0
        for i in range(n):
            if prices[i] <= min_p + 1e-12:
                n_low += 1
            else:
                high_sum += probs[i]
        if high_sum > 0.0 and n_low > 0:
            shift_each = high_sum * (1.0 - beta) / n_low
            for i in range(n):
                if prices[i] <= min_p + 1e-12:
                    probs[i] += shift_each
                else:
                    probs[i] *= beta

    # Optional H2 market-share noise
    if share_noise_range > 0.0:
        s_sum = 0.0
        for i in range(n):
            scale = (1.0 - share_noise_range) + 2.0 * share_noise_range * _rng_uniform(rng)
            probs[i] *= scale
            s_sum += probs[i]
        if s_sum > 0.0:
            inv_s = 1.0 / s_sum
            for i in range(n):
                probs[i] *= inv_s

    # Step 3: total demand from share-weighted average price buyers pay
    p_avg = 0.0
    for i in range(n):
        p_avg += probs[i] * prices[i]
    q_total = MARKET_SIZE * (CHOKE_PRICE - p_avg)
    if q_total < 0.0:
        q_total = 0.0

    # Step 4: whole-unit rounding (drop float error at 10 dp, then round-half-to-even)
    for i in range(n):
        q_clean = np.rint(q_total * probs[i] * 1e10) * 1e-10
        u = np.int64(np.rint(q_clean))
        units_out[i] = u
        profits_out[i] = (prices[i] - UNIT_COST) * u


# =============================================================================
# 3. Table 15 Benchmarks (computed directly from the p_avg market engine)
# =============================================================================
@njit
def _compute_benchmarks_cell(n: int, beta: float, start_price: float = 1.50, br_turns: int = 3000, br_keep: int = 600):
    grid_1c = np.empty(101, dtype=np.float64)
    for k in range(101):
        grid_1c[k] = round(UNIT_COST + 0.01 * k, 2)

    dummy_rng = _rng_init(0)
    units = np.empty(n, dtype=np.int64)
    profits = np.empty(n, dtype=np.float64)
    trial = np.empty(n, dtype=np.float64)

    # Monopoly (common price on interior $1.01-$1.99)
    mono_p = 1.01
    mono_jp = -1.0
    for k in range(1, 100):
        p = grid_1c[k]
        for j in range(n):
            trial[j] = p
        market_outcome(trial, beta, 0.0, dummy_rng, units, profits)
        jp = 0.0
        for j in range(n):
            jp += profits[j]
        if jp > mono_jp:
            mono_jp = jp
            mono_p = p

    # Turn-based myopic best response path
    state = np.empty(n, dtype=np.float64)
    for j in range(n):
        state[j] = start_price

    tot_p = 0.0
    tot_u = 0
    tot_rev = 0.0
    tot_jp = 0.0
    keep_from = br_turns - br_keep

    for t in range(br_turns):
        i = t % n
        best_pi = -1.0
        best_p = state[i]
        for j in range(n):
            trial[j] = state[j]
        for k in range(101):
            trial[i] = grid_1c[k]
            market_outcome(trial, beta, 0.0, dummy_rng, units, profits)
            if profits[i] > best_pi + 1e-12:
                best_pi = profits[i]
                best_p = grid_1c[k]
        state[i] = best_p

        if t >= keep_from:
            market_outcome(state, beta, 0.0, dummy_rng, units, profits)
            for j in range(n):
                tot_p += state[j]
                tot_u += units[j]
                tot_rev += state[j] * units[j]
                tot_jp += profits[j]

    comp_post = tot_p / (br_keep * n)
    comp_paid = tot_rev / tot_u if tot_u > 0 else comp_post
    comp_jp = tot_jp / br_keep
    return comp_post, comp_paid, comp_jp, mono_p, mono_jp


def build_benchmark_table():
    bm = {}
    for sens_key in ("high", "medium", "low"):
        beta = SENS_BETA[sens_key]
        for n in (3, 5, 7):
            cp, cpaid, cjp, mp, mjp = _compute_benchmarks_cell(n, beta)
            bm[(sens_key, n)] = {
                "comp_post": round(float(cp), 2),
                "comp_paid": round(float(cpaid), 2),
                "comp_jp": round(float(cjp), 2),
                "mono_price": round(float(mp), 2),
                "mono_jp": round(float(mjp), 2),
            }
    return bm


# =============================================================================
# 4. Batched RNG streams (one per parallel market; used by ppo.py)
# =============================================================================
@njit
def _rng_init_u64(seed: int):
    z = np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    if z == np.uint64(0):
        z = np.uint64(1)
    return z


@njit
def _rng_init_arr(n_envs: int, base_seed: int):
    states = np.empty(n_envs, dtype=np.uint64)
    for b in range(n_envs):
        states[b] = _rng_init_u64(base_seed * 100003 + b + 1)
    return states


def check_against_benchmarks(bm=None) -> int:
    """Compare this engine's competitive and monopoly benchmarks with benchmarks.py (Table 15). Returns the number of
    mismatches (0 = the two engines agree)."""
    from benchmarks import get_benchmark
    bm = bm if bm is not None else build_benchmark_table()
    pairs = (("comp_post", "comp_post"), ("comp_paid", "comp_paid"), ("comp_jp", "comp_joint_profit"),
             ("mono_price", "mono_price"), ("mono_jp", "mono_joint_profit"))
    bad = 0
    for (sens, n), row in bm.items():
        ref = get_benchmark(sens, n)
        for k, rk in pairs:
            if abs(row[k] - ref[rk]) > 1e-9:
                bad += 1
                print(f"  mismatch {SENS_LABEL[sens]} {n}f {k}: engine_numba {row[k]} vs benchmarks.py {ref[rk]}")
    return bad


if __name__ == "__main__":
    n_bad = check_against_benchmarks()
    print("engine_numba.py reproduces benchmarks.py's Table 15 benchmarks." if not n_bad
          else f"engine_numba.py disagrees with benchmarks.py in {n_bad} places.")
    raise SystemExit(1 if n_bad else 0)
