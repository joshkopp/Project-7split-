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

Wind, jamming power, swarm size and compute class, for all three mechanisms. No result was
flagged nonphysical. Two split-inference trends were flagged "suspicious" and need a proper look:

- Traffic fell from 40 to 80 drones. Likely cause: seeds placing the camera differently.
- Compute latency was zero with the MCU profile. Likely cause: an MCU cannot host any layer
  within the 30 ms budget, so the camera's partner does no work.

Both explanations are unverified.

## What to be careful about in a paper

- **Path-loss exponent (2.7) largely decides connectivity.** At 2.3 the mesh is nearly one hop. Sweep it.
- **Thermal throttling never happens in a 300 s run.** It starts after roughly 150 s of *full* load,
  and this workload is far lighter.
- **Hardware profiles are much faster than the low-fidelity constants**, so do not compare latency
  between fidelities.
- **Detection range is a feature-level model**, not a trained detector. Clear-weather sensor noise
  at flying height adds almost nothing to the classifier; fog and night do.
- Federated rounds can be longer than one step. Latency columns for compute, queue and transmit are
  **sums over all operations**, not the critical path.
- No multipath delay, Doppler or explicit packet collisions. Gusts are the same everywhere.
- Strong wind (above about 12 m/s) can push small drones outside the area.
- Navigation spoofing exists as a position/clock offset but no scenario uses it.
- This round had no independent review. The last review of the low-fidelity model found serious
  errors that all tests had passed.
