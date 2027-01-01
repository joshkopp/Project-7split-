# scenarios

**Done:** `swarm_sim/scenarios.py`, `tests/test_scenarios.py` (fakes for comm/ai/metrics; real-module
determinism test skips while any is missing).

Loop per step: `swarm.step` -> failures -> `network.update(t)` -> `mech.step(t, noise_std)` -> `log.add`.

Assumed values (modelling choices, not measurements):
- jammed_backhaul: 80% extra backhaul loss, 5x latency. Applied by wrapping the network instance's
  `backhaul_send`; mesh links are untouched.
- node_loss: 10-30% of alive drones at step `steps//2`.
- heterogeneous: class mix 0.6/0.3/0.1, compute scale 0.25-2.0.
- adversarial: noise_std 0.3 from one third of the run.

**Open:**
- comm: `backhaul_send` must return a dataclass `TxResult` (the wrapper uses `dataclasses.replace`).
- ai: gateway traffic must go through `network.backhaul_send`, or jammed_backhaul has no effect.
- ai: noise_std 0.3 assumes image values of roughly 0-1.
