"""
1. UCB-DPP:
   DPP with optimistic UCB estimates for p and mu.
2. Plug-in DPP:
   same DPP structure, but using empirical estimates without confidence bounds.
   It starts with an initialization phase: each class is automated at its first
   N_INIT_PLUGIN arrivals, and each nonempty queue with fewer than N_INIT_PLUGIN
   service attempts is served first. Without it, the initial estimates
   p_hat = mu_hat = 0 would prevent automation from ever being activated.
3. Always c=1 + greedy mu-hat scheduling:
   the chatbot is always active and scheduling uses argmax_k r_k * mu_hat_k.
4. Always c=0 + greedy mu-hat scheduling:
   the chatbot is never active and scheduling uses argmax_k r_k * mu_hat_k.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))
import matplotlib.pyplot as plt

K = 5
T = 10_000 
N_RUNS = 100
BASE_SEED = 20260626
DUAL_WEIGHT_MARGIN = 0.05
N_INIT_PLUGIN = 20  # initialization phase of the plug-in baseline (per class)

LAMBDA = np.array([0.32, 0.08, 0.25, 0.20, 0.15])

P_TRUE = np.array([0.82, 0.35, 0.68, 0.25, 0.90])
MU_TRUE = np.array([0.30, 0.85, 0.45, 0.75, 0.28])

POLICIES = ["UCB-DPP","Plug-in DPP","Always c=1","Always c=0",]

def solve_static_benchmark(
    lam: np.ndarray,
    p: np.ndarray,
    mu: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:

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


def feasibility_loads(lam: np.ndarray, p: np.ndarray, mu: np.ndarray) -> tuple[float, float]:
    load_c0 = float(np.sum(lam / mu))
    load_c1 = float(np.sum(lam * (1.0 - p) / mu))
    return load_c0, load_c1

def empirical_mean(successes: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Return empirical means, equal to zero for unobserved classes."""

    mean = np.zeros(K)
    observed = counts > 0
    mean[observed] = successes[observed] / counts[observed]
    return mean


def ucb(
    successes: np.ndarray,
    counts: np.ndarray,
    elapsed_slots: int,
    delta: float,
) -> np.ndarray:

    mean = empirical_mean(successes, counts)
    beta = np.ones(K)
    observed = counts > 0
    log_term = np.log(4 * K * max(elapsed_slots, 1) / delta)
    beta[observed] = np.sqrt(log_term / (2 * counts[observed]))
    return np.minimum(1.0, mean + beta)


def standard_error(samples: np.ndarray) -> np.ndarray:

    if samples.shape[0] <= 1:
        return np.zeros(samples.shape[1])
    return samples.std(axis=0, ddof=1) / np.sqrt(samples.shape[0])


def choose_greedy_mu_hat_schedule(
    r_weights: np.ndarray,
    mu_successes: np.ndarray,
    mu_trials: np.ndarray,
    rng: np.random.Generator,
) -> int:

    mu_hat = empirical_mean(mu_successes, mu_trials)
    scores = r_weights * mu_hat
    candidates = np.flatnonzero(scores == scores.max())
    return int(rng.choice(candidates))


def run_one_policy(
    policy: str,
    seed: int,
    p_true: np.ndarray,
    mu_true: np.ndarray,
    r_weights: np.ndarray,
    opt_stat: float,
    delta: float,
    v_parameter: float,
) -> np.ndarray:

    rng = np.random.default_rng(seed)
    policy_rng = np.random.default_rng(seed + 1_000_000)

    arrivals = rng.choice(K, size=T, p=LAMBDA)
    chatbot_randomness = rng.random(T)
    service_randomness = rng.random(T)

    q = np.zeros(K, dtype=int)
    cumulative_chatbot_cost = 0.0
    regret = np.zeros(T)

    p_trials = np.zeros(K)
    p_successes = np.zeros(K)
    mu_trials = np.zeros(K)
    mu_successes = np.zeros(K)

    for t in range(T):
        k = int(arrivals[t])

        if policy == "UCB-DPP":
            p_est = ucb(p_successes, p_trials, t, delta)
            mu_est = ucb(mu_successes, mu_trials, t, delta)
            applied_c = float(r_weights[k] * q[k] * p_est[k] >= v_parameter)
            scores = r_weights * q * mu_est
            if scores.max() <= 0:
                scheduled = int(policy_rng.integers(K))
            else:
                scheduled = int(policy_rng.choice(np.flatnonzero(scores == scores.max())))

        elif policy == "Plug-in DPP":
            p_est = empirical_mean(p_successes, p_trials)
            mu_est = empirical_mean(mu_successes, mu_trials)
            if p_trials[k] < N_INIT_PLUGIN:
                applied_c = 1.0  # initialization: automate the first arrivals of each class
            else:
                applied_c = float(r_weights[k] * q[k] * p_est[k] >= v_parameter)
            to_explore = np.flatnonzero((q > 0) & (mu_trials < N_INIT_PLUGIN))
            if to_explore.size > 0:
                # initialization: serve nonempty queues with few service attempts first
                scheduled = int(to_explore[np.argmin(mu_trials[to_explore])])
            else:
                scores = r_weights * q * mu_est
                if scores.max() <= 0:
                    scheduled = int(policy_rng.integers(K))
                else:
                    scheduled = int(policy_rng.choice(np.flatnonzero(scores == scores.max())))

        elif policy == "Always c=1":
            applied_c = 1.0
            scheduled = choose_greedy_mu_hat_schedule(
                r_weights,
                mu_successes,
                mu_trials,
                policy_rng,
            )

        elif policy == "Always c=0":
            applied_c = 0.0
            scheduled = choose_greedy_mu_hat_schedule(
                r_weights,
                mu_successes,
                mu_trials,
                policy_rng,
            )

        else:
            raise ValueError(f"Unknown policy: {policy}")

        chatbot_success = chatbot_randomness[t] < p_true[k] * applied_c

        service_attempted = q[scheduled] > 0
        service_success = False
        if service_attempted:
            service_success = service_randomness[t] < mu_true[scheduled]
            if service_success:
                q[scheduled] -= 1

        if not chatbot_success:
            q[k] += 1

        if service_attempted:
            mu_trials[scheduled] += 1
            mu_successes[scheduled] += int(service_success)

        if applied_c == 1.0:
            p_trials[k] += 1
            p_successes[k] += int(chatbot_success)

        cumulative_chatbot_cost += applied_c
        current_cost = cumulative_chatbot_cost + float(r_weights @ q)
        regret[t] = current_cost - (t + 1) * opt_stat

    return regret


def run_experiment() -> dict[str, dict[str, np.ndarray] | np.ndarray | float]:

    delta = T ** -2
    v_parameter = np.sqrt(T)
    c_static, rho_static, opt_stat = solve_static_benchmark(LAMBDA, P_TRUE, MU_TRUE)
    y_star = static_dual_shadow_prices(LAMBDA, P_TRUE, MU_TRUE, c_static)
    r_weights = (1.0 + DUAL_WEIGHT_MARGIN) * y_star
    load_c0, load_c1 = feasibility_loads(LAMBDA, P_TRUE, MU_TRUE)

    policy_results = {}

    for policy_index, policy in enumerate(POLICIES):
        regret_runs = np.zeros((N_RUNS, T))
        for run in range(N_RUNS):
            seed = BASE_SEED + 10_000 * policy_index + run
            regret_runs[run] = run_one_policy(
                policy=policy,
                seed=seed,
                p_true=P_TRUE,
                mu_true=MU_TRUE,
                r_weights=r_weights,
                opt_stat=opt_stat,
                delta=delta,
                v_parameter=v_parameter,
            )

        policy_results[policy] = {
            "regret_mean": regret_runs.mean(axis=0),
            "regret_se": standard_error(regret_runs),
        }
        print(
            f"{policy}: final average regret = "
            f"{policy_results[policy]['regret_mean'][-1]:.2f} "
            f"(SE {policy_results[policy]['regret_se'][-1]:.2f})"
        )
    print()

    return {
        "p_true": P_TRUE,
        "mu_true": MU_TRUE,
        "c_static": c_static,
        "rho_static": rho_static,
        "y_star": y_star,
        "r_weights": r_weights,
        "opt_stat": opt_stat,
        "policies": policy_results,
    }

def plot_regret_comparisons(
    results: dict[str, dict[str, np.ndarray] | np.ndarray | float],
) -> None:
    """Left: all policies. Right: zoom on UCB-DPP and Plug-in DPP."""

    time = np.arange(1, T + 1)
    style = {
        "UCB-DPP": {"linewidth": 2.2, "color": "C0"},
        "Plug-in DPP": {"linewidth": 1.8, "linestyle": "--", "color": "C1"},
        "Always c=1": {"linewidth": 1.8, "linestyle": "-.", "color": "C2"},
        "Always c=0": {"linewidth": 1.8, "linestyle": ":", "color": "C3"},
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
    panels = [
        (axes[0], POLICIES, "All policies"),
        (axes[1], ["UCB-DPP", "Plug-in DPP"], "Zoom: UCB-DPP vs Plug-in DPP"),
    ]

    for ax, policies, title in panels:
        for policy in policies:
            policy_results = results["policies"][policy]
            regret = policy_results["regret_mean"]
            regret_se = policy_results["regret_se"]
            ax.plot(time, regret, label=policy, **style[policy])
            ax.fill_between(
                time,
                regret - regret_se,
                regret + regret_se,
                color=style[policy]["color"],
                alpha=0.13,
                linewidth=0,
            )
        ax.set_xlabel("time")
        ax.set_ylabel("average cumulative regret")
        ax.set_title(title)
        ax.legend()

    axes[1].set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig("real_comparison.png", dpi=200)
    plt.show()


def main() -> None:
    results = run_experiment()
    plot_regret_comparisons(results)

if __name__ == "__main__":
    main()
