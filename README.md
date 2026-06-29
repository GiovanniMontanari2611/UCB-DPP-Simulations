# UCB-DPP Queue-Control Simulations

This repository contains the simulation code used to evaluate the **UCB-DPP** policy for online control of a human-chatbot service system. The experiments use synthetic data and compare the cumulative finite-horizon cost of the online policies with the optimal static benchmark.

## Files

- `regret_ucbdpp.py`: runs UCB-DPP alone over a horizon of `T = 30,000` slots and plots its average cumulative cost gap.
- `comparison_ucbdpp.py`: compares UCB-DPP with three natural baseline policies over `T = 10,000` slots.

Both experiments use `100` independent runs and display the pointwise mean together with a shaded uncertainty band equal to **mean +/- 1 standard error**.

## Experimental instance

The system has `K = 5` request classes. All policies in both scripts are evaluated using the same heterogeneous parameters:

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

## Regret metric

At every horizon `t`, the scripts compute the regret compared with the static optimum. The plotted curve is the average of `R(t)` across the independents runs. This quantity is labelled *average cumulative regret* in the figures.

## Policies

### UCB-DPP

UCB-DPP estimates the unknown chatbot and service success probabilities online and adds upper-confidence bonuses to both estimates. It uses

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

### Comparison policies

`comparison_ucbdpp.py` also evaluates:

- **Plug-in DPP:** uses the same queue-aware DPP decisions as UCB-DPP, but replaces the upper-confidence estimates with unboosted empirical means.
- **Always c=1:** always activates the chatbot and schedules a class greedily according to `argmax_k r_k mu_hat_k(t-1)`.
- **Always c=0:** never activates the chatbot and uses the same greedy scheduling rule.

