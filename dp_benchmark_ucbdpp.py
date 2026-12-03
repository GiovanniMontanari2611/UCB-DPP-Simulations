"""
Tightness of the static benchmark: exact dynamic optimum vs T * OPT.

On a K=2 instance, for several horizons T, this script computes
1. T * OPT(theta): the static LP lower bound (Theorem 2),
2. the exact dynamic optimum inf_pi E[C_T^pi], by backward dynamic programming
   with known parameters,
3. the expected cost of DPP with known parameters (Monte Carlo),
4. the expected cost of UCB-DPP (Monte Carlo),
and plots expected cost minus T * OPT(theta) as a function of T.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))
import matplotlib.pyplot as plt

K = 2
HORIZONS = [25, 50, 100, 200, 400, 800, 1600]  # the DP for T=1600 takes a few minutes
N_RUNS = 20_000
BASE_SEED = 20260626
DUAL_WEIGHT_MARGIN = 0.20

LAMBDA = np.array([0.5, 0.5])
P_TRUE = np.array([0.8, 0.4])
MU_TRUE = np.array([0.6, 0.5])


def solve_static_benchmark(
    lam: np.ndarray,
    p: np.ndarray,
    mu: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve the static benchmark LP for the linear chatbot model."""

    c = np.zeros_like(lam)
    load_without_chatbot = np.sum(lam / mu)
    load_to_remove = max(0.0, load_without_chatbot - 1.0)

    reduction_if_c_equals_one = lam * p / mu
    order = np.argsort(-(p / mu))

    for k in order:
        if load_to_remove <= 1e-12:
            break
        if reduction_if_c_equals_one[k] <= 0:
            continue

        c[k] = min(1.0, load_to_remove / reduction_if_c_equals_one[k])
        load_to_remove -= c[k] * reduction_if_c_equals_one[k]

    if load_to_remove > 1e-8:
        raise ValueError("Static benchmark is infeasible for this instance.")

    residual_load = lam * (1.0 - p * c)
    rho = residual_load / mu
    opt_stat = float(lam @ c)
    return c, rho, opt_stat


def static_dual_shadow_prices(
    lam: np.ndarray,
    p: np.ndarray,
    mu: np.ndarray,
    c_static: np.ndarray,
) -> np.ndarray:

    load_without_chatbot = np.sum(lam / mu)
    if load_without_chatbot <= 1.0 + 1e-12:
        return np.zeros_like(lam)

    ratio = mu / p
    fractional = (c_static > 1e-10) & (c_static < 1.0 - 1e-10)
    if np.any(fractional):
        nu_star = float(ratio[np.flatnonzero(fractional)[0]])
    else:
        fully_active = c_static >= 1.0 - 1e-10
        if np.any(fully_active):
            nu_star = float(np.max(ratio[fully_active]))
        else:
            nu_star = 0.0

    return nu_star / mu


# ---------------------------------------------------------------------------
# Exact dynamic optimum (known parameters)
# ---------------------------------------------------------------------------

def _shift(values: np.ndarray, d1: int, d2: int) -> np.ndarray:
    """Return values[q1 + d1, q2 + d2], clipping indices at the grid boundary.

    Clipping only affects states that are not reachable within the horizon.
    """

    n = values.shape[0]
    i = np.clip(np.arange(n) + d1, 0, n - 1)
    j = np.clip(np.arange(n) + d2, 0, n - 1)
    return values[np.ix_(i, j)]


def dynamic_optimum(
    horizon: int,
    lam: np.ndarray,
    p: np.ndarray,
    mu: np.ndarray,
    r_weights: np.ndarray,
) -> float:
    """Exact inf_pi E[C_T^pi] for K=2, by backward induction from Q_1 = 0.

    Bellman recursion:
        V_{T+1}(Q) = sum_k r_k Q_k,
        V_t(Q) = sum_k lam_k min_{c in {0,1}, a} { c + E[V_{t+1}(Q + A - D) | X_t = k, c, a] },
    where the task joins queue k w.p. 1 - p_k c and queue a is served w.p. mu_a if Q_a > 0.
    Restricting to c in {0,1} is without loss since the objective is linear in c.
    """

    n = horizon + 2
    q1, q2 = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    queues = [q1, q2]
    unit = [(1, 0), (0, 1)]

    value = r_weights[0] * q1 + r_weights[1] * q2.astype(float)

    for _ in range(horizon, 0, -1):
        cache: dict[tuple[int, int], np.ndarray] = {}

        def shifted(d: tuple[int, int]) -> np.ndarray:
            if d not in cache:
                cache[d] = _shift(value, *d)
            return cache[d]

        new_value = np.zeros_like(value)
        for k in range(K):
            best = None
            for c in (0, 1):
                p_arrival = 1.0 - p[k] * c
                for a in range(K):
                    busy = queues[a] > 0
                    down = (-unit[a][0], -unit[a][1])
                    up_down = (unit[k][0] - unit[a][0], unit[k][1] - unit[a][1])
                    no_arrival = np.where(busy, mu[a] * shifted(down) + (1 - mu[a]) * value, value)
                    arrival = np.where(
                        busy,
                        mu[a] * shifted(up_down) + (1 - mu[a]) * shifted(unit[k]),
                        shifted(unit[k]),
                    )
                    candidate = c + p_arrival * arrival + (1 - p_arrival) * no_arrival
                    best = candidate if best is None else np.minimum(best, candidate)
            new_value += lam[k] * best
        value = new_value

    return float(value[0, 0])


# ---------------------------------------------------------------------------
# Monte Carlo simulation of DPP-type policies (vectorized over runs)
# ---------------------------------------------------------------------------

def _ucb_batch(successes: np.ndarray, counts: np.ndarray, elapsed_slots: int, delta: float) -> np.ndarray:
    mean = np.where(counts > 0, successes / np.maximum(counts, 1), 0.0)
    log_term = np.log(4 * K * max(elapsed_slots, 1) / delta)
    beta = np.where(counts > 0, np.sqrt(log_term / (2 * np.maximum(counts, 1))), 1.0)
    return np.minimum(1.0, mean + beta)


def simulate_cost(
    policy: str,
    horizon: int,
    n_runs: int,
    seed: int,
    r_weights: np.ndarray,
) -> tuple[float, float]:
    """Mean and standard error of the total cost C_T for 'UCB-DPP' or 'Known DPP'."""

    rng = np.random.default_rng(seed)
    v_parameter = np.sqrt(horizon)
    delta = horizon ** -2.0
    runs = np.arange(n_runs)

    q = np.zeros((n_runs, K))
    p_trials = np.zeros((n_runs, K))
    p_successes = np.zeros((n_runs, K))
    mu_trials = np.zeros((n_runs, K))
    mu_successes = np.zeros((n_runs, K))
    cost = np.zeros(n_runs)

    for t in range(horizon):
        if policy == "UCB-DPP":
            p_est = _ucb_batch(p_successes, p_trials, t, delta)
            mu_est = _ucb_batch(mu_successes, mu_trials, t, delta)
        elif policy == "Known DPP":
            p_est = np.broadcast_to(P_TRUE, (n_runs, K))
            mu_est = np.broadcast_to(MU_TRUE, (n_runs, K))
        else:
            raise ValueError(f"Unknown policy: {policy}")

        k = rng.choice(K, size=n_runs, p=LAMBDA)
        applied_c = (r_weights[k] * q[runs, k] * p_est[runs, k] >= v_parameter).astype(float)
        scheduled = np.argmax(r_weights * q * mu_est, axis=1)

        chatbot_success = rng.random(n_runs) < P_TRUE[k] * applied_c
        service_attempted = q[runs, scheduled] > 0
        service_success = service_attempted & (rng.random(n_runs) < MU_TRUE[scheduled])

        q[runs, scheduled] -= service_success
        q[runs, k] += ~chatbot_success

        mu_trials[runs, scheduled] += service_attempted
        mu_successes[runs, scheduled] += service_success
        p_trials[runs, k] += applied_c
        p_successes[runs, k] += chatbot_success * applied_c

        cost += applied_c

    cost += q @ r_weights
    return float(cost.mean()), float(cost.std(ddof=1) / np.sqrt(n_runs))


def run_experiment() -> dict[str, np.ndarray | float]:

    c_static, rho_static, opt_stat = solve_static_benchmark(LAMBDA, P_TRUE, MU_TRUE)
    y_star = static_dual_shadow_prices(LAMBDA, P_TRUE, MU_TRUE, c_static)
    r_weights = (1.0 + DUAL_WEIGHT_MARGIN) * y_star

    print(f"OPT = {opt_stat:.4f}, c* = {c_static}, rho* = {rho_static}")
    print(f"y* = {y_star}, r = {r_weights}")

    rows = []
    for index, horizon in enumerate(HORIZONS):
        dp_value = dynamic_optimum(horizon, LAMBDA, P_TRUE, MU_TRUE, r_weights)
        ucb_mean, ucb_se = simulate_cost("UCB-DPP", horizon, N_RUNS, BASE_SEED + 2 * index, r_weights)
        known_mean, known_se = simulate_cost("Known DPP", horizon, N_RUNS, BASE_SEED + 2 * index + 1, r_weights)
        benchmark = horizon * opt_stat
        rows.append((horizon, benchmark, dp_value, known_mean, known_se, ucb_mean, ucb_se))
        print(
            f"T={horizon:5d}  T*OPT={benchmark:9.2f}  "
            f"gap DP={dp_value - benchmark:6.2f}  "
            f"gap known DPP={known_mean - benchmark:6.2f} (SE {known_se:.2f})  "
            f"gap UCB-DPP={ucb_mean - benchmark:6.2f} (SE {ucb_se:.2f})"
        )

    table = np.array(rows)
    return {
        "horizons": table[:, 0],
        "benchmark": table[:, 1],
        "dp": table[:, 2],
        "known_mean": table[:, 3],
        "known_se": table[:, 4],
        "ucb_mean": table[:, 5],
        "ucb_se": table[:, 6],
        "opt_stat": opt_stat,
    }


def plot_gap_to_benchmark(results: dict[str, np.ndarray | float], path: str = "dp_gap.png") -> None:

    horizons = results["horizons"]
    benchmark = results["benchmark"]
    series = [
        ("UCB-DPP", results["ucb_mean"] - benchmark, results["ucb_se"], "#257de0"),
        ("DPP, known parameters", results["known_mean"] - benchmark, results["known_se"], "#f47230"),
        ("Dynamic optimum (exact DP)", results["dp"] - benchmark, None, "#00b894"),
    ]

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
    for name, gap, se, color in series:
        ax.plot(horizons, gap, "-o", color=color, lw=2, ms=5, label=name,
                markeredgecolor="white", markeredgewidth=1.2)
        if se is not None:
            ax.fill_between(horizons, gap - 1.96 * se, gap + 1.96 * se, color=color, alpha=0.18, lw=0)
        ax.annotate(name, (horizons[-1], gap[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color="#333333")

    ax.set_xscale("log", base=2)
    ax.set_xticks(horizons)
    ax.set_xticklabels([str(int(h)) for h in horizons])
    ax.set_xlim(horizons[0] * 0.85, horizons[-1] * 4.2)
    ax.set_ylim(0, None)
    ax.set_xlabel("Horizon $T$", color="#555555")
    ax.set_ylabel(r"Expected cost $-\ T\cdot\mathrm{OPT}(\theta)$", color="#555555")
    ax.set_title("Gap to the static LP benchmark ($K=2$)", loc="left", fontsize=11, color="#222222")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors="#555555", labelsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.show()


def main() -> None:
    results = run_experiment()
    plot_gap_to_benchmark(results)


if __name__ == "__main__":
    main()
