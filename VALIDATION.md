# Validation of the high-fidelity model

Run with `--fidelity high` (5 s steps, since 1 s is too short for the AI traffic on a shared
channel). Everything is synthetic and modelled. **Nothing is calibrated against hardware or
flight data**, so these checks show the code matches its formulas, not that it matches reality.

Full formulas, parameter ranges, sources and limits:
[flight and battery](notes/hifi_flight.md), [radio and jamming](notes/hifi_rf.md),
[sensing and compute](notes/hifi_sense.md), [metrics](notes/hifi_tools.md).

## Analytical checks (unit tests, `pytest`)

| Model | Checked against |
|---|---|
| Path loss | Friis free space, two-ray limits, log-distance slope |
| BER and packet errors | Theoretical curves, symbol-decision simulation, Rayleigh closed form |
| Jamming | Jamming-to-signal formula, processing gain, spectral overlap |
| Queues | Event simulation, M/D/1 wait |
| Flight | Momentum theory, terminal velocity, integrator step convergence |
| Battery | Monotone discharge curve, energy balance, sag, cold |
| Terrain | Wall occlusion, fast path against full ray cast |
| Compute | FLOP scaling, memory bound, throttle and recovery |

## Sanity envelopes

| Quantity | Scout 0.5 kg | Worker 1.4 kg | Gateway 3.2 kg |
|---|---|---|---|
| Hover power, 20 °C | 65 W | 161 W | 405 W |
| Hover endurance to cutoff, 25 °C | 23 min | 29 min | 20 min |
| Clear-path range with 10 dB margin | 179 m | 195 m | 252 m |

## Sensitivity (`python analysis/sensitivity.py`, 3 seeds, 30 steps)

Wind, jamming power, swarm size and compute class, for all three mechanisms.
No nonphysical results. Two trends are flagged as suspicious, both small and with only 3 seeds:

- federated: mean packet error falls from 11.2% to 10.5% as jammer power goes from 30 to 40 dBm.
  Survivor bias is the likely cause (only links that still work are counted), but this is not checked.
- split: total bytes fall from 1.35 MB to 1.21 MB as the swarm goes from 40 to 80 drones.
  The cause is not checked.

## Found by independent review and fixed

Split computing did not actually split, the heterogeneous compute spread was not billed,
battery energy was not logged, long federated rounds did not delay later steps, and links
were not reported beside latency.

## What to be careful about in a paper

- **Path-loss exponent (2.7) largely decides connectivity.** At 2.3 the mesh is nearly one hop. Sweep it.
- **Thermal throttling never happens here.** The embedded SoC needs about 185 s of *full* load
  at 25 C (315 s at the default 15 C), the MCU never throttles, and this workload is far lighter.
- **Split computing is forced.** Each drone may hold at most 70% of a frame (an assumption).
  Without that cap one drone runs the model far faster than the swarm does.
- **Wind and battery do not change any mission outcome** in runs this short: no drone runs flat.
- **Detection range is diagnostic only.** It does not decide which drones take part.
- **`jammed_backhaul` does not affect split or ensemble**, which never use backhaul.
- Mean latency can *fall* as jamming rises, because only successful operations are counted.
  Always report it with success rate and usable links. Mean packet error counts usable links only.
- Split latency depends mostly on whether the camera is a scout or a worker. Report them apart.
- **Hardware profiles are much faster than the low-fidelity constants**, so do not compare latency
  between fidelities.
- **Detection range is a feature-level model**, not a trained detector. Clear-weather sensor noise
  at flying height adds almost nothing to the classifier; fog and night do.
- A federated round longer than a step delays the next one (see `end_time_s`). Latency columns for compute, queue and transmit are
  **sums over all operations**, not the critical path.
- No multipath delay, Doppler or explicit packet collisions. Gusts are the same everywhere.
- Strong wind (above about 12 m/s) can push small drones outside the area.
- Navigation spoofing exists as a position/clock offset but no scenario uses it.
- One independent review has been done. It is not proof that no errors remain.
