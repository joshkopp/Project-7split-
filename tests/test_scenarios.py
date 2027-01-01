import importlib
import sys
import types
from dataclasses import dataclass

import numpy as np
import pytest

from swarm_sim.comm import MeshNetwork
from swarm_sim.entities import make_swarm, rng_streams
from swarm_sim.jamming import Interferer

from swarm_sim.entities import StepRecord
from swarm_sim.scenarios import SCENARIOS, run_scenario


@dataclass
class TxResult:
    delivered: bool
    latency_s: float
    bytes_on_air: int
    energy_j: float
    hops: int
    path: list


class FakeMesh:
    def __init__(self, swarm, rng, jammer=None):
        self.swarm, self.rng, self.total_bytes = swarm, rng, 0

    def update(self, t):
        pass

    def backhaul_send(self, gateway_id, nbytes):
        self.total_bytes += nbytes
        return TxResult(True, 1.0, nbytes, 0.0, 1, [gateway_id])


class FakeMechanism:
    def __init__(self, name, swarm, network, rng):
        self.name, self.swarm, self.network, self.rng = name, swarm, network, rng
        self.noise = []

    def step(self, t, noise_std=0.0):
        self.noise.append(noise_std)
        gate = self.swarm.alive()[0].id
        tx = self.network.backhaul_send(gate, 100)
        return StepRecord(t, self.name, tx.delivered, latency_s=tx.latency_s,
                          accuracy=float(self.rng.random()), participating=len(self.swarm.alive()))


class FakeLog:
    def __init__(self, meta):
        self.meta, self.rows, self.records = meta, [], []

    def add(self, record, swarm, network):
        self.records.append(record)
        self.rows.append({**vars(record), "compute": [d.flops_per_s for d in swarm.drones],
                          "pos": [d.pos.tolist() for d in swarm.drones]})


@pytest.fixture
def fakes(monkeypatch):
    made = []

    def make_mechanism(*args):
        made.append(FakeMechanism(*args))
        return made[-1]

    for name, attrs in (("comm", {"MeshNetwork": FakeMesh}),
                        ("ai_distributed", {"make_mechanism": make_mechanism}),
                        ("metrics", {"MetricsLog": FakeLog})):
        module = types.ModuleType(f"swarm_sim.{name}")
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return made


def run(name, seed=1, **kw):
    return run_scenario(name, "split", 40, seed, steps=30, **kw)


def test_scenario_names():
    assert set(SCENARIOS) == {"baseline", "jammed_backhaul", "node_loss",
                              "heterogeneous", "adversarial", "interference"}


def test_unknown_scenario():
    with pytest.raises(ValueError):
        run_scenario("nope", "split", 40, 0)


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_same_seed_identical(fakes, name):
    a, b = run(name), run(name)
    assert len(a.rows) == 30
    assert repr(a.rows) == repr(b.rows)
    assert repr(a.rows) != repr(run(name, seed=2).rows)


def test_jammed_backhaul_degrades(fakes):
    base, jammed = run("baseline").records, run("jammed_backhaul").records
    assert all(r.success for r in base)
    assert sum(r.success for r in jammed) < 15
    assert all(r.latency_s == 5.0 for r in jammed)


def test_node_loss_mid_run(fakes):
    alive = [r.participating for r in run("node_loss").records]
    assert alive[:15] == [40] * 15
    assert len(set(alive[15:])) == 1
    assert 28 <= alive[15] <= 36


def test_heterogeneous_compute_varies(fakes):
    assert len(set(run("heterogeneous").rows[0]["compute"])) == 40
    assert len(set(run("baseline").rows[0]["compute"])) == 3


def test_adversarial_noise(fakes):
    run("adversarial")
    assert fakes[-1].noise == [0.0] * 10 + [0.3] * 20


@pytest.mark.parametrize("mechanism", ["federated", "split", "ensemble"])
def test_same_seed_identical_real_modules(mechanism):
    for name in ("comm", "ai_distributed", "metrics"):
        pytest.importorskip(f"swarm_sim.{name}")
    a, b = (run_scenario("jammed_backhaul", mechanism, 40, 3, steps=8) for _ in range(2))
    assert len(a.rows) == 8
    assert repr(a.rows) == repr(b.rows)


def test_interference_scenario_degrades_the_real_mesh():
    def run(name):
        return run_scenario(name, "federated", 60, 3, steps=5)

    def lcf(name):
        scenario = SCENARIOS[name]
        swarm = make_swarm(60, rng_streams(3)["swarm"])
        jammer = None
        if scenario.jammer_dbm is not None:
            jammer = Interferer(pos=np.full(2, swarm.area_m / 2), power_dbm=scenario.jammer_dbm,
                                bandwidth_hz=scenario.jammer_bw_hz)
        return MeshNetwork(swarm, np.random.default_rng(0), jammer).graph.number_of_edges()

    assert lcf("interference") < 0.8 * lcf("baseline")
    assert repr(run("interference").rows) != repr(run("baseline").rows)
