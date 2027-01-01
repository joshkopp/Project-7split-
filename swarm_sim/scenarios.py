"""Scenario definitions and the per-run simulation loop. All conditions are synthetic.

Sibling modules are imported when a run starts, so this module imports on its own.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, replace

import numpy as np

from .entities import Swarm, make_swarm, rng_streams


@dataclass(frozen=True)
class Scenario:
    description: str
    class_mix: tuple[float, float, float] = (0.5, 0.4, 0.1)   # scout, worker, gateway
    compute_scale: tuple[float, float] = (1.0, 1.0)
    backhaul_outage: float = 0.0          # extra chance a delivered backhaul message is lost
    backhaul_latency_factor: float = 1.0
    fail_fraction: tuple[float, float] | None = None   # range, drawn once mid-run
    noise_std: float = 0.0                # synthetic sensor noise
    noise_start: float = 0.0              # fraction of the run at which noise begins
    jammer_dbm: float | None = None       # abstract interferer at the area centre
    jammer_bw_hz: float = 20e6
    jammer_mode: str = "barrage"


SCENARIOS: dict[str, Scenario] = {
    "baseline": Scenario("No disturbances."),
    "jammed_backhaul": Scenario(
        "Gateway backhaul is mostly lost and slow; the swarm relies on the mesh.",
        backhaul_outage=0.8, backhaul_latency_factor=5.0),
    "node_loss": Scenario("10-30% of drones fail mid-run.", fail_fraction=(0.1, 0.3)),
    "heterogeneous": Scenario(
        "More scouts and widely varying compute.",
        class_mix=(0.6, 0.3, 0.1), compute_scale=(0.25, 2.0)),
    "adversarial": Scenario(
        "Synthetic sensor noise from one third of the way through.",
        noise_std=0.3, noise_start=1 / 3),
    "interference": Scenario(
        "Barrage interferer at the area centre, affecting mesh and backhaul.",
        jammer_dbm=35.0),
}


def _degrade_backhaul(network, scenario: Scenario, rng: np.random.Generator) -> None:
    """Wrap this network's backhaul_send. Bytes and energy are still charged by the original."""
    send = network.backhaul_send

    def degraded(gateway_id: int, nbytes: int):
        result = send(gateway_id, nbytes)
        lost = rng.random() < scenario.backhaul_outage
        return replace(result, delivered=result.delivered and not lost,
                       latency_s=result.latency_s * scenario.backhaul_latency_factor)

    network.backhaul_send = degraded


def _fail_some(swarm: Swarm, fraction: tuple[float, float], rng: np.random.Generator) -> None:
    alive = [d.id for d in swarm.alive()]
    n = min(len(alive), round(len(alive) * rng.uniform(*fraction)))
    swarm.fail(int(i) for i in rng.choice(alive, size=n, replace=False))


def run_scenario(name: str, mechanism: str, n_drones: int, seed: int,
                 steps: int = 60, dt: float | None = None, fidelity: str = "low",
                 overrides: dict | None = None):
    """Run one scenario with one mechanism and return its metrics.MetricsLog."""
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; choose from {sorted(SCENARIOS)}")
    scenario = SCENARIOS[name]
    if fidelity == "high":
        from .hifi import HIFI_DT_S, run_hifi
        return run_hifi(name, scenario, mechanism, n_drones, seed, steps, dt or HIFI_DT_S,
                        overrides or {}, _degrade_backhaul, _fail_some)
    if fidelity != "low" or overrides:
        raise ValueError("fidelity must be 'low' or 'high'; overrides need 'high'")
    dt = 1.0 if dt is None else dt
    comm, ai, metrics = (importlib.import_module(f"{__package__}.{m}")
                         for m in ("comm", "ai_distributed", "metrics"))

    rngs = rng_streams(seed)
    swarm = make_swarm(n_drones, rngs["swarm"], class_mix=scenario.class_mix,
                       compute_scale=scenario.compute_scale)
    jammer = None
    if scenario.jammer_dbm is not None:
        from .jamming import Interferer
        jammer = Interferer(pos=np.full(2, swarm.area_m / 2), power_dbm=scenario.jammer_dbm,
                            bandwidth_hz=scenario.jammer_bw_hz, mode=scenario.jammer_mode)
    network = comm.MeshNetwork(swarm, rngs["comm"], jammer=jammer)
    if scenario.backhaul_outage or scenario.backhaul_latency_factor != 1.0:
        _degrade_backhaul(network, scenario, rngs["scenario"])
    network.update(0.0)
    mech = ai.make_mechanism(mechanism, swarm, network, rngs["ai"])
    log = metrics.MetricsLog({"scenario": name, "mechanism": mechanism, "n_drones": n_drones,
                              "seed": seed, "steps": steps, "dt": dt})

    for i in range(steps):
        t = i * dt
        swarm.step(dt)
        if scenario.fail_fraction and i == steps // 2:
            _fail_some(swarm, scenario.fail_fraction, rngs["scenario"])
        network.update(t)
        noise = scenario.noise_std if i >= scenario.noise_start * steps else 0.0
        log.add(mech.step(t, noise_std=noise), swarm, network)
    return log
