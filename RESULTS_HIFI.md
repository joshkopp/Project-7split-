# High-fidelity results

60 drones, 60 steps of at least 5 s, 20 seeds (1000-1019), mean ± 95% confidence interval.
Modelled, not measured or calibrated. Reproduce with `python analysis/results_hifi.py`.

## Path-loss exponent 2.7

| Scenario | Mechanism | Success % | Accuracy % | Reference % | Median latency s | Usable links |
|---|---|---|---|---|---|---|
| adversarial | ensemble | 99 ± 0 | 75.7 ± 0.7 | 69.2 ± 0.5 | 0.05 ± 0.00 | 1136 ± 10 |
| adversarial | federated | 100 ± 0 | 66.4 ± 1.5 | 70.3 ± 1.6 | 4.70 ± 0.15 | 443 ± 8 |
| adversarial | split | 100 ± 0 | 72.3 ± 1.2 | 72.2 ± 1.2 | 0.54 ± 0.25 | 999 ± 12 |
| baseline | ensemble | 99 ± 0 | 84.9 ± 0.5 | 78.9 ± 0.6 | 0.05 ± 0.00 | 1136 ± 10 |
| baseline | federated | 100 ± 0 | 89.3 ± 0.9 | 92.7 ± 0.7 | 4.70 ± 0.15 | 443 ± 8 |
| baseline | split | 100 ± 0 | 91.6 ± 0.9 | 91.6 ± 0.9 | 0.54 ± 0.25 | 999 ± 12 |
| heterogeneous | ensemble | 99 ± 1 | 84.5 ± 0.5 | 78.7 ± 0.6 | 0.06 ± 0.00 | 1119 ± 7 |
| heterogeneous | federated | 100 ± 0 | 89.0 ± 0.9 | 92.7 ± 0.7 | 5.79 ± 0.24 | 414 ± 4 |
| heterogeneous | split | 100 ± 0 | 91.6 ± 0.9 | 91.6 ± 0.9 | 0.75 ± 0.27 | 982 ± 12 |
| interference | ensemble | 70 ± 3 | 84.1 ± 0.6 | 78.9 ± 0.6 | 0.05 ± 0.00 | 95 ± 31 |
| interference | federated | 69 ± 6 | 74.6 ± 5.9 | 92.7 ± 0.7 | 9.95 ± 0.64 | 82 ± 22 |
| interference | split | 79 ± 6 | 91.5 ± 0.9 | 91.6 ± 0.9 | 0.98 ± 0.38 | 92 ± 30 |
| jammed_backhaul | ensemble | 99 ± 0 | 84.9 ± 0.5 | 78.9 ± 0.6 | 0.05 ± 0.00 | 1136 ± 10 |
| jammed_backhaul | federated | 100 ± 0 | 89.3 ± 0.8 | 92.7 ± 0.7 | 4.77 ± 0.14 | 451 ± 7 |
| jammed_backhaul | split | 100 ± 0 | 91.6 ± 0.9 | 91.6 ± 0.9 | 0.54 ± 0.25 | 999 ± 12 |
| node_loss | ensemble | 99 ± 1 | 84.7 ± 0.6 | 78.8 ± 0.7 | 0.04 ± 0.00 | 947 ± 26 |
| node_loss | federated | 100 ± 0 | 89.2 ± 0.9 | 92.7 ± 0.7 | 4.83 ± 0.22 | 369 ± 11 |
| node_loss | split | 100 ± 0 | 91.6 ± 0.9 | 91.6 ± 0.9 | 0.49 ± 0.23 | 836 ± 22 |

Accuracy covers successful steps only. Federated accuracy is the last 10 rounds.
Do not compare accuracy between mechanisms. Their inputs differ.

## Exponent 2.3 against 2.7

| Scenario, exponent | Mechanism | Success % | Accuracy % | Reference % | Median latency s | Usable links |
|---|---|---|---|---|---|---|
| baseline, 2.3 | ensemble | 99 ± 0 | 84.9 ± 0.5 | 78.9 ± 0.6 | 0.05 ± 0.00 | 1635 ± 6 |
| baseline, 2.7 | ensemble | 99 ± 0 | 84.9 ± 0.5 | 78.9 ± 0.6 | 0.05 ± 0.00 | 1136 ± 10 |
| baseline, 2.3 | federated | 100 ± 0 | 89.0 ± 1.0 | 92.7 ± 0.7 | 4.38 ± 0.11 | 1188 ± 12 |
| baseline, 2.7 | federated | 100 ± 0 | 89.3 ± 0.9 | 92.7 ± 0.7 | 4.70 ± 0.15 | 443 ± 8 |
| baseline, 2.3 | split | 100 ± 0 | 91.6 ± 0.9 | 91.6 ± 0.9 | 0.47 ± 0.23 | 1569 ± 24 |
| baseline, 2.7 | split | 100 ± 0 | 91.6 ± 0.9 | 91.6 ± 0.9 | 0.54 ± 0.25 | 999 ± 12 |
| interference, 2.3 | ensemble | 60 ± 4 | 83.9 ± 0.6 | 78.9 ± 0.6 | 0.04 ± 0.00 | 120 ± 64 |
| interference, 2.7 | ensemble | 70 ± 3 | 84.1 ± 0.6 | 78.9 ± 0.6 | 0.05 ± 0.00 | 95 ± 31 |
| interference, 2.3 | federated | 49 ± 7 | 65.3 ± 5.9 | 92.7 ± 0.7 | 6.00 ± 0.53 | 108 ± 53 |
| interference, 2.7 | federated | 69 ± 6 | 74.6 ± 5.9 | 92.7 ± 0.7 | 9.95 ± 0.64 | 82 ± 22 |
| interference, 2.3 | split | 69 ± 6 | 91.6 ± 0.9 | 91.6 ± 0.9 | 1.10 ± 0.34 | 117 ± 62 |
| interference, 2.7 | split | 79 ± 6 | 91.5 ± 0.9 | 91.6 ± 0.9 | 0.98 ± 0.38 | 92 ± 30 |

## Split inference by camera drone

| Scenario | Camera | Runs | Success % | Split latency s | One drone alone s |
|---|---|---|---|---|---|
| baseline | scout | 6 | 100 ± 0 | 1.31 ± 0.07 | 0.146 ± 0.000 |
| baseline | worker | 14 | 100 ± 0 | 0.21 ± 0.04 | 0.003 ± 0.000 |
| interference | scout | 6 | 72 ± 7 | 1.99 ± 0.59 | 0.146 ± 0.000 |
| interference | worker | 14 | 82 ± 7 | 0.55 ± 0.23 | 0.003 ± 0.000 |

## What the results support

- **Interference is the main cause of failure.** It removes most usable links and splits the swarm.
- **Splitting the model is slower than running it on one drone**, for both camera types. It only
  makes sense if a drone cannot hold the whole model.
- **A lower exponent does not help under interference.** Success is no better, or worse, at 2.3,
  probably because the interferer also carries further.
- **Federated traffic leaves fewer usable links** than the other mechanisms, apparently because
  the swarm's own transmissions interfere. Long rounds also stretch the mission time.

## What they do not support

- Any effect of `jammed_backhaul` on split or ensemble. They never use backhaul.
- Any effect of heat or battery limits. Nothing throttles or runs flat.
- The ensemble beating one model trained on all the data. That was not tested here, and in low
  fidelity it did not.
