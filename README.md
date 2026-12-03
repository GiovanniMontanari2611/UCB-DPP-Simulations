# UCB-DPP Queue-Control Simulations

This repository contains the simulation code used to evaluate the **UCB-DPP** policy for online control of a human-chatbot service system. The experiments use synthetic data and compare the finite-horizon cost of the online policies with the optimal static benchmark and, on a small instance, with the exact dynamic optimum.

## Files

- `regret_ucbdpp.py`: runs UCB-DPP alone over a horizon of `T = 30,000` slots and plots its average cumulative cost gap.
- `comparison_ucbdpp.py`: compares UCB-DPP with three baseline policies over `T = 10,000` slots and saves the figure `real_comparison.png`.
- `dp_benchmark_ucbdpp.py`: on a two-class instance, compares the static benchmark, the exact dynamic optimum (computed by dynamic programming), DPP with known parameters and UCB-DPP, and saves the figure `dp_gap.png`.

## Requirements and usage

The scripts only require `numpy` and `matplotlib`.

```bash
python regret_ucbdpp.py
python comparison_ucbdpp.py      # about one minute
python dp_benchmark_ucbdpp.py    # a few minutes, mostly the dynamic program for T = 1600
```

All random seeds are fixed, so the results are reproducible.

## Experiments on the K = 5 instance

`regret_ucbdpp.py` and `comparison_ucbdpp.py` use `100` independent runs and display the pointwise mean together with a shaded band equal to **mean +/- 1 standard error**.

### Instance

The system has `K = 5` request classes:

```text
lambda = (0.32, 0.08, 0.25, 0.20, 0.15)
p      = (0.82, 0.35, 0.68, 0.25, 0.90)
mu     = (0.30, 0.85, 0.45, 0.75, 0.28)
```

Here, `lambda_k` is the arrival probability of class `k`, `p_k` is the chatbot success probability at full activation, and `mu_k` is the human-server success probability.

The corresponding static optimization problem is feasible. Its solution is

```text
c*       = (1.0000, 0.0000, 0.4286, 0.0000, 1.0000)
rho*     = (0.1920, 0.0941, 0.3936, 0.2667, 0.0536)
OPT_stat = 0.5771
```

The terminal backlog weights are chosen slightly above the optimal dual variables:

```text
y* = (2.2059, 0.7785, 1.4706, 0.8824, 2.3634)
r  = 1.05 y*
   = (2.3162, 0.8175, 1.5441, 0.9265, 2.4816)
```

### Regret metric

At every time `t`, the scripts compute the gap between the cost accumulated so far and the static optimum,

```text
R(t) = (sum of automation costs up to t) + sum_k r_k Q_k(t+1) - t * OPT_stat.
```

The plotted curve is the average of `R(t)` across the independent runs, labelled *average cumulative regret* in the figures. Since `T * OPT_stat` lower-bounds the cost of any admissible policy, `R(T)` is an upper bound on the regret.

### Policies

**UCB-DPP** estimates the unknown chatbot and service success probabilities online and adds upper-confidence bonuses to both estimates. It uses

```text
V = sqrt(T),    delta = T^(-2).
```

The chatbot is activated for the arriving class `k` when

```text
r_k Q_k(t) p_bar_k(t-1) >= V,
```

and the human server schedules a class maximizing

```text
r_k Q_k(t) mu_bar_k(t-1).
```

Ties are broken randomly. A failed chatbot request joins the queue after the service attempt in the same slot, so it can only be served from the following slot onward.

`comparison_ucbdpp.py` also evaluates:

- **Plug-in DPP:** uses the same queue-aware DPP decisions as UCB-DPP, but replaces the upper-confidence estimates with empirical means. Since the empirical estimates start at zero, the plug-in rule alone would never activate the chatbot. The policy therefore starts with an initialization phase (`N_INIT_PLUGIN = 20`): each class is automated at its first 20 arrivals, and each nonempty queue with fewer than 20 service attempts is served first. After that, the plug-in DPP rule is applied.
- **Always c=1:** always activates the chatbot and schedules a class greedily according to `argmax_k r_k mu_hat_k(t-1)`.
- **Always c=0:** never activates the chatbot and uses the same greedy scheduling rule.

The figure `real_comparison.png` has two panels: all policies on the left, and a zoom on UCB-DPP and Plug-in DPP on the right.

Final average regret at `T = 10,000` (mean +/- standard error):

```text
UCB-DPP       192.6 +/- 9.5
Plug-in DPP   228.4 +/- 9.2
Always c=1   7808.9 +/- 37.7
Always c=0   8714.0 +/- 195.1
```

## Exact dynamic optimum on a K = 2 instance

`dp_benchmark_ucbdpp.py` measures how tight the static benchmark is, by comparing it with the exact dynamic optimum `inf_pi E[C_T^pi]`, i.e. the minimal expected cost over all admissible policies that know the parameters.

### Instance

```text
lambda = (0.5, 0.5)
p      = (0.8, 0.4)
mu     = (0.6, 0.5)
```

Without automation the human load is `1.83 > 1`, while with full automation it is `0.77`, so part of the load must be automated. The static problem gives

```text
c*       = (1.0000, 0.4167)
rho*     = (0.1667, 0.8333)
OPT_stat = 0.7083
y*       = (2.0833, 2.5000)
r        = 1.2 y* = (2.5, 3.0)
```

### Method

- **Exact dynamic optimum.** Backward induction on the queue lengths `(Q_1, Q_2)`:

  ```text
  V_{T+1}(Q) = sum_k r_k Q_k,
  V_t(Q) = sum_k lambda_k * min_{c in {0,1}, a} { c + E[ V_{t+1}(Q + A - D) | X_t = k, c, a ] },
  ```

  where the arriving task joins queue `k` with probability `1 - p_k c`, and queue `a` is served with probability `mu_a` if it is nonempty. The decisions `(c, a)` are taken after observing the arriving class, as in the model, and restricting to `c in {0,1}` is without loss since the objective is linear in `c`. The dynamic optimum is `V_1(0)`.
- **DPP with known parameters** and **UCB-DPP** are simulated with `20,000` Monte Carlo runs per horizon, with `V = sqrt(T)` and `delta = T^(-2)`. Here the simulation is vectorized over runs, and ties in the scheduling decision are broken towards the lowest index.
- Horizons: `T = 25, 50, 100, 200, 400, 800, 1600`.

The figure `dp_gap.png` plots the expected cost minus `T * OPT_stat` for the three policies, with 95% confidence bands for the Monte Carlo estimates.

### Results

Expected cost minus `T * OPT_stat`:

```text
T       Dynamic optimum   DPP (known params)   UCB-DPP
25      4.64              9.82                 6.82
50      5.46              13.38                10.83
100     6.21              17.30                16.45
200     6.76              25.40                30.86
400     7.01              32.22                43.46
800     7.07              46.11                66.66
1600    7.07              62.12                80.46
```

The gap between the exact dynamic optimum and the static benchmark stays bounded, so the static benchmark is tight up to a constant on this instance.
