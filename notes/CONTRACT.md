# Module contract (all agents build against this)

Python 3.11. Only numpy, scipy, networkx, matplotlib (pytest for tests). `entities.py` is fixed: do not edit it.
All randomness comes from a `np.random.Generator` passed in. No global seeding, no wall-clock values in results.
No targeting, engagement, interception, weapon effects or real drone/C2 interfaces. All data synthetic.

## jamming.py  (agent: jamming)
- `Interferer(pos, power_dbm, center_hz=2.4e9, bandwidth_hz=20e6, mode="barrage", sweep_period_s=10.0)`; mode in off/barrage/spot/sweep. Abstract model only.
  - `.overlap(link_center_hz, link_bw_hz, t) -> float` in [0,1]
  - `.interference_dbm(rx_pos, link_center_hz, link_bw_hz, t) -> float` (-inf when none)
- `link_quality(tx_pos, rx_pos, tx_power_dbm, t=0.0, jammer=None, center_hz=2.4e9, bw_hz=2e6) -> (sinr_db, packet_loss)`; simple log-distance path loss, loss monotone in SINR, in [0,1].
  Calibrate: with no jammer, loss is small (<0.1) well inside a drone's comm range (range limit itself is enforced by comm.py).
- `backhaul_loss(gateway_pos, t=0.0, jammer=None) -> float`: backhaul is jam-resistant but degradable (large processing gain).

## comm.py  (agent: comm)
- `TxResult(delivered: bool, latency_s: float, bytes_on_air: int, energy_j: float, hops: int, path: list[int])`
- `MeshNetwork(swarm, rng, jammer=None)`
  - `.update(t)` rebuilds `.graph` (networkx.Graph, alive drones only). Edge when distance <= min of both comm ranges and loss < 0.9. Edge attrs: distance_m, loss, latency_s, bandwidth_bps.
  - `.largest_component_fraction() -> float` (of alive drones)
  - `.path(src, dst) -> list[int] | None` minimum expected latency
  - `.send(src, dst, nbytes) -> TxResult` multi-hop, up to 3 tries per hop, charges tx/rx energy via Drone.consume
  - `.backhaul_send(gateway_id, nbytes) -> TxResult` gateway only; high latency (~0.6 s + nbytes/rate)
  - `.total_bytes: int`

## ai_distributed.py  (agent: ai, Opus)
- `MECHANISMS = ("federated", "split", "ensemble")`
- `make_mechanism(name, swarm, network, rng) -> Mechanism`
- `Mechanism.step(t: float, noise_std: float = 0.0) -> entities.StepRecord`
  The caller calls `swarm.step` and `network.update(t)` before each `step`. Mechanisms must cope with dead drones and a partitioned graph (success=False).
- Synthetic civilian task: binary "is a lost hiker in this small image patch". numpy CNN, trained quickly (whole test suite stays under ~2 min).
- Ensemble detectors must have correlated errors (shared scene noise), configurable.

## scenarios.py  (agent: scenarios)
- `SCENARIOS`: baseline, jammed_backhaul, node_loss (10-30% fail mid-run), heterogeneous, adversarial (synthetic noise only).
- `run_scenario(name, mechanism, n_drones, seed, steps=60, dt=1.0) -> metrics.MetricsLog`; uses entities.rng_streams. Failures use `swarm.fail`.

## metrics.py  (agent: metrics)
- `MetricsLog(meta: dict)`; `.add(record, swarm, network)` also stores alive fraction and mean energy per class; `.rows: list[dict]`; `.to_csv(path)`; `.summary() -> dict` (NaN-safe means, latency p50/p95, total bytes, mean recovery time); `.plot_dashboard(path)`
- `aggregate(summaries) -> dict` mean and 95% CI over seeds
- `plot_load_vs_size(results: dict[int, dict], path)`  {n_drones: aggregate(...)}
- Use the Agg backend.

## main.py + README  (agent: cli)
- `python -m swarm_sim.main --scenario S --mechanism M --n_drones N --seed K [--steps 60] [--seeds 1] [--out out/]` ('all' allowed for scenario and mechanism). n_drones 40-200.
- README states the non-weaponized scope, the model assumptions and that energy/latency are modelled.

## Working rules
- Edit only your own files (module, its test, `notes/<agent>.md`).
- Keep `notes/<agent>.md` short and current: working on / done / open questions.
- Do not run git commit or push; the lead commits. Be economical with tokens.
