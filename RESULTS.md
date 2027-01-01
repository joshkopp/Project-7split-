# Results

60 drones, 60 steps, 20 seeds (1000-1019). Values are mean ± 95% confidence interval
over seeds. Energy and latency are **modelled**, not measured. Reproduce with
`python analysis/validate.py` and `python analysis/results.py`.

| Scenario | Mechanism | Success % | Accuracy % | Reference % | False positive % | Median latency s (modelled) |
|---|---|---|---|---|---|---|
| baseline | federated | 100.0 ± 0.0 | 89.3 ± 0.8 | 92.8 ± 0.7 | 19.7 ± 2.8 | 7.13 ± 1.20 |
| baseline | split | 94.2 ± 7.8 | 91.8 ± 0.9 | 91.8 ± 0.9 | 6.2 ± 1.8 | 1.34 ± 1.02 |
| baseline | ensemble | 99.9 ± 0.2 | 84.1 ± 0.5 | 78.8 ± 0.6 | 15.3 ± 1.7 | 0.10 ± 0.00 |
| jammed_backhaul | federated | 99.2 ± 1.4 | 88.7 ± 1.1 | 92.8 ± 0.7 | 20.3 ± 3.3 | 7.45 ± 1.36 |
| jammed_backhaul | split | 94.2 ± 7.8 | 91.8 ± 0.9 | 91.8 ± 0.9 | 6.2 ± 1.8 | 1.34 ± 1.02 |
| jammed_backhaul | ensemble | 99.9 ± 0.2 | 84.1 ± 0.5 | 78.8 ± 0.6 | 15.3 ± 1.7 | 0.10 ± 0.00 |
| node_loss | federated | 100.0 ± 0.0 | 88.8 ± 1.0 | 92.8 ± 0.7 | 19.8 ± 2.9 | 7.36 ± 0.71 |
| node_loss | split | 93.9 ± 6.4 | 91.8 ± 0.9 | 91.8 ± 0.9 | 6.2 ± 1.8 | 1.14 ± 0.94 |
| node_loss | ensemble | 99.2 ± 0.5 | 84.1 ± 0.6 | 78.9 ± 0.7 | 15.4 ± 1.8 | 0.09 ± 0.00 |
| heterogeneous | federated | 100.0 ± 0.0 | 89.2 ± 0.9 | 92.8 ± 0.7 | 19.6 ± 2.9 | 10.60 ± 1.38 |
| heterogeneous | split | 92.9 ± 8.8 | 91.8 ± 0.9 | 91.8 ± 0.9 | 6.2 ± 1.8 | 1.92 ± 1.03 |
| heterogeneous | ensemble | 99.8 ± 0.2 | 84.0 ± 0.5 | 78.9 ± 0.6 | 15.3 ± 1.5 | 0.13 ± 0.01 |
| adversarial | federated | 100.0 ± 0.0 | 66.1 ± 1.3 | 70.2 ± 1.6 | 32.5 ± 4.0 | 7.08 ± 1.18 |
| adversarial | split | 94.2 ± 7.8 | 71.8 ± 1.4 | 72.3 ± 1.2 | 36.5 ± 6.2 | 1.34 ± 1.02 |
| adversarial | ensemble | 99.9 ± 0.2 | 74.7 ± 0.8 | 69.1 ± 0.6 | 29.4 ± 3.4 | 0.10 ± 0.00 |
| interference | federated | 89.1 ± 4.0 | 75.1 ± 4.2 | 92.8 ± 0.7 | 34.8 ± 7.6 | 5.94 ± 0.63 |
| interference | split | 57.6 ± 17.6 | 91.4 ± 1.1 | 91.8 ± 0.9 | 6.3 ± 2.0 | 0.98 ± 1.15 |
| interference | ensemble | 80.2 ± 3.7 | 83.6 ± 0.5 | 78.9 ± 0.5 | 15.7 ± 1.7 | 0.10 ± 0.00 |

Reading the table:

- Accuracy is over successful steps only, so read it next to success.
- Federated accuracy is the last 10 rounds; its false positive rate averages all rounds.
- Reference: split = the same CNN on one machine; ensemble = its average member;
  federated = centralized training on clean data.
- **Do not compare accuracy between mechanisms.** Ensemble inputs carry extra view
  noise that split inputs do not.

## What the results support

- **Interference is the scenario that hurts.** Split inference and federated
  participation drop sharply; ensemble loses quorum about one step in five.
- **Split inference depends on where the camera is.** Its latency varies widely
  between seeds, so its intervals are large.
- **The ensemble beats its average member, but not a fair single model.** One small
  CNN trained on all five members' data scored 85.9% against the ensemble's 85.2%.
  Claim a benefit only where data cannot be pooled.
- **Non-IID data slows federated learning:** 63.5% against 78.7% over rounds 1-20,
  88.4% against 93.1% over rounds 51-60 (5 seeds).

## Scenarios with weak or no effect

- `jammed_backhaul` leaves split and ensemble identical to baseline: they never use it.
- `node_loss` rarely hits a 2-3 drone chain. Use the deliberate test below.
- `heterogeneous` changes which drones are picked; it is not evidence that
  heterogeneity helps or hurts.

## Model checks

| Check | Result |
|---|---|
| Task trivial or leaking? | Brightness only 52.7%, linear 69.9%, CNN 94.1%, shuffled labels 50.8% |
| Deliberately killing a chain drone (20 trials) | 18 recovered; 0.7-6.6 s, mean 2.0 s |
| Split success after 30 / 50 / 70% node loss | 100 / 90 / 23% |
| Split success under 35 dBm interference | 35% (100% clean) |
| Split latency against a hand formula | Within 0.4%. A bookkeeping check only: it reuses the simulator's routes and constants |

Recovery time includes a fixed 0.5 s detection timeout and 0.05 s replanning delay,
so its lower end is an assumption, not a finding.

![Connectivity under node loss](results/percolation.png)

The reference is a plain random geometric graph with the same link count.

![Loss against jammer distance](results/jam_distance.png)

The transition is steep, and the frequency-offset response is nearly a step, because
the spectrum is rectangular.

![Jammer power sweep](results/jam_sweep.png)

The backhaul loses under 5% of messages in most of the sweep. Only a narrow,
very strong interferer (2 MHz, 50 dBm) pushes it to 31%.

![Traffic against swarm size](results/load_vs_size.png)

![Non-IID against IID](results/federated_iid.png)

## Open problem: no channel contention

Transfers never wait for each other. Federated learning needs 2-6 s of radio time in
each 1 s step, so its latency and success are optimistic. Fix this before making
claims about communication load or scaling.
