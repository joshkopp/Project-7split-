import importlib
import sys
import types

import networkx as nx
import numpy as np
import pytest

from swarm_sim.entities import SPECS, Drone, DroneClass, Swarm, make_swarm

try:
    jamming = importlib.import_module("swarm_sim.jamming")
except ModuleNotFoundError:  # written in parallel; stand in until it exists
    jamming = types.ModuleType("swarm_sim.jamming")
    jamming.link_quality = lambda *a, **k: (30.0, 0.0)
    jamming.backhaul_loss = lambda *a, **k: 0.0
    sys.modules["swarm_sim.jamming"] = jamming

from swarm_sim.comm import BACKHAUL_LATENCY_S, MAX_TRIES, MeshNetwork


@pytest.fixture
def loss(monkeypatch):
    """Fix the link loss, so tests do not depend on the radio model's calibration."""
    value = {"mesh": 0.0, "backhaul": 0.0}
    monkeypatch.setattr(jamming, "link_quality", lambda *a, **k: (0.0, value["mesh"]))
    monkeypatch.setattr(jamming, "backhaul_loss", lambda *a, **k: value["backhaul"])
    return value


def line(n=4, spacing=100.0, cls=DroneClass.WORKER):
    drones = [Drone(i, cls, np.array([i * spacing, 0.0]), np.zeros(2),
                    SPECS[cls].battery_j, SPECS[cls].flops_per_s) for i in range(n)]
    return Swarm(drones, n * spacing)


def net_for(swarm, seed=0):
    return MeshNetwork(swarm, np.random.default_rng(seed))


def test_edges_respect_the_shorter_range(loss):
    swarm = line(2, spacing=150.0)
    assert net_for(swarm).graph.has_edge(0, 1)          # 150 <= worker range 180
    swarm[1].cls = DroneClass.SCOUT                     # scout range 120
    assert not net_for(swarm).graph.has_edge(0, 1)


def test_unusable_links_are_dropped(loss):
    loss["mesh"] = 0.9
    assert net_for(line()).graph.number_of_edges() == 0


def test_multi_hop_send_accounts_bytes_and_energy(loss):
    swarm = line()
    net = net_for(swarm)
    before = sum(d.energy_j for d in swarm.drones)
    r = net.send(0, 3, 1000)
    assert r.delivered and r.path == [0, 1, 2, 3] and r.hops == 3
    assert r.bytes_on_air == net.total_bytes == 3000
    spec = SPECS[DroneClass.WORKER]
    assert r.energy_j == pytest.approx(3000 * (spec.tx_j_per_byte + spec.rx_j_per_byte))
    assert before - sum(d.energy_j for d in swarm.drones) == pytest.approx(r.energy_j)
    assert r.latency_s > 0


def test_retries_are_bounded(loss):
    loss["mesh"] = 0.89
    net = net_for(line(2))
    results = [net.send(0, 1, 10) for _ in range(200)]
    assert all(r.bytes_on_air <= MAX_TRIES * 10 for r in results)
    failed = [r for r in results if not r.delivered]
    assert failed and all(r.bytes_on_air == MAX_TRIES * 10 and r.hops == 0 for r in failed)


def test_same_seed_same_results(loss):
    loss["mesh"] = 0.5
    runs = [[net_for(line(), seed=7).send(0, 3, 100) for _ in range(5)] for _ in range(2)]
    assert runs[0] == runs[1]


def test_route_avoids_lossy_link(loss, monkeypatch):
    # Triangle: the direct link 0-2 is very lossy, the two-hop detour is clean.
    swarm = line(3, spacing=80.0)
    monkeypatch.setattr(jamming, "link_quality",
                        lambda tx, rx, *a, **k: (0.0, 0.85 if abs(tx[0] - rx[0]) > 100 else 0.0))
    assert net_for(swarm).path(0, 2) == [0, 1, 2]


def test_connectivity_under_node_loss(loss):
    swarm = line(5)
    net = net_for(swarm)
    assert net.largest_component_fraction() == 1.0
    swarm.fail([2])                                     # applies even before update()
    assert net.path(0, 4) is None
    assert net.largest_component_fraction() == 0.5
    r = net.send(0, 4, 100)
    assert not r.delivered and r.path == [] and r.bytes_on_air == 0
    net.update(1.0)
    assert 2 not in net.graph and nx.number_connected_components(net.graph) == 2
    swarm.fail([0, 1, 3, 4])
    assert net.largest_component_fraction() == 0.0


def test_random_swarm_under_increasing_node_loss(loss):
    rng = np.random.default_rng(3)
    swarm = make_swarm(100, rng)
    net = MeshNetwork(swarm, rng)
    edges = net.graph.number_of_edges()
    for batch in np.array_split(rng.permutation(100)[:30], 3):
        swarm.fail(batch.tolist())
        net.update(1.0)
        assert set(net.graph) == {d.id for d in swarm.alive()}
        assert net.graph.number_of_edges() <= edges
        edges = net.graph.number_of_edges()
        assert 0.0 < net.largest_component_fraction() <= 1.0


def test_battery_death_stops_the_chain(loss):
    swarm = line(3)
    net = net_for(swarm)
    swarm[1].energy_j = 1e-9
    r = net.send(0, 2, 1000)
    assert not r.delivered and not swarm[1].alive and r.hops == 0
    assert net.path(0, 2) is None


def test_backhaul(loss):
    swarm = line(2, cls=DroneClass.GATEWAY)
    net = net_for(swarm)
    r = net.backhaul_send(0, 1000)
    assert r.delivered and r.latency_s >= BACKHAUL_LATENCY_S and r.energy_j > 0
    assert net.total_bytes == 1000
    loss["backhaul"] = 1.0
    r = net.backhaul_send(0, 1000)
    assert not r.delivered and r.bytes_on_air == MAX_TRIES * 1000
    swarm.fail([0])
    assert not net.backhaul_send(0, 1000).delivered
    with pytest.raises(ValueError):
        net_for(line(1)).backhaul_send(0, 10)


def test_large_messages_are_more_fragile_than_small_ones():
    swarm = make_swarm(40, np.random.default_rng(0))
    net = MeshNetwork(swarm, np.random.default_rng(1))
    a, b = next(iter(net.graph.edges))
    net.graph[a][b]["loss"] = 0.4
    net.path = lambda src, dst: [a, b]
    small = np.mean([net.send(a, b, 80).delivered for _ in range(300)])
    big = np.mean([net.send(a, b, 10_000).delivered for _ in range(300)])
    assert small > 0.85 and big < 0.65
