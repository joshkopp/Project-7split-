# comm

Done: `swarm_sim/comm.py`, `tests/test_comm.py` (10 pass against the real `jamming.py`).

Behaviour callers rely on:
- Edge loss is the worse of the two directions. Routing weight is latency_s / (1 - loss).
- Edges change only on `update(t)`; drones that die in between are skipped by `path` and `largest_component_fraction`.
- `TxResult.latency_s` is time spent, also on failure (0 if no route): average it over delivered sends only.
- `path` is the planned route (empty if none); `hops` counts links actually crossed.
- Retries count in `bytes_on_air`/`total_bytes`; rx energy is charged on every attempt.
- `backhaul_send` raises ValueError for a non-gateway; a dead gateway returns delivered=False.
- Modelling assumptions: 5 ms per-attempt overhead, 1 Mbit/s backhaul, backhaul tx energy 5x mesh.

Open: the unjammed mesh is not always fully connected (mean largest component over 20 seeds: 0.86 at n=40, 0.92 at n=100 and 200; worst seed 0.55 at n=40).
