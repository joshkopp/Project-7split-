import time

import numpy as np
import pytest

from swarm_sim import rf
from swarm_sim.comm import HIFI_MAX_TRIES, HighFidelityMesh, TxResult
from swarm_sim.entities import SPECS, Drone, DroneClass, Swarm, make_swarm
from swarm_sim.jamming import Interferer

QUIET = rf.RadioParams(shadow_los_db=0.0, shadow_nlos_db=0.0)     # no shadowing, for exact checks


class FakeEnv:
    """Flat ground with an optional wall at x = wall_x that blocks every path crossing it."""
    def __init__(self, wall_x=None, rain_mm_h=0.0):
        self.wall_x, self.rain_mm_h = wall_x, rain_mm_h

    def line_of_sight(self, p1, p2):
        if self.wall_x is None:
            return np.ones(len(p1), bool)
        return (p1[:, 0] - self.wall_x) * (p2[:, 0] - self.wall_x) > 0


def place(xs, cls=DroneClass.WORKER, ys=None):
    ys = np.zeros(len(xs)) if ys is None else ys
    return Swarm([Drone(i, cls, np.array([float(x), float(y)]), np.zeros(2), SPECS[cls].battery_j,
                        SPECS[cls].flops_per_s) for i, (x, y) in enumerate(zip(xs, ys))], 1000.0)


def mesh(swarm, seed=0, **kw):
    kw.setdefault("params", QUIET)
    return HighFidelityMesh(swarm, np.random.default_rng(seed), **kw)


def test_public_interface():
    net = mesh(place([0, 100, 200]))
    a, b, edge = next(iter(net.graph.edges(data=True)))
    assert {"distance_m", "loss", "latency_s", "bandwidth_bps"} <= set(edge)
    r = net.send(0, 2, 2000)
    assert isinstance(r, TxResult) and r.delivered and r.path[0] == 0 and r.path[-1] == 2
    assert r.energy_j > 0 and net.total_bytes == r.bytes_on_air >= 2000
    assert r.latency_s > r.airtime_s + r.queue_s and net.step_airtime_s == pytest.approx(r.airtime_s)
    assert net.last_queue_s == r.queue_s
    assert len(net.link_snr_db()) == len(net.per_values()) == net.graph.number_of_edges()
    assert net.largest_component_fraction() == 1.0


def test_snr_matches_a_hand_link_budget():
    net = mesh(place([0, 200]), params=rf.RadioParams(shadow_los_db=0.0, beacon_hz=0.0))
    loss = 20 * np.log10(4 * np.pi * 2.4e9 / rf.C_M_S) + 27 * np.log10(200)
    expected = 20 - 3 - loss - (-174 + 10 * np.log10(2e6) + 7)
    assert net.link_snr_db()[0] == pytest.approx(expected, abs=0.01)


def test_altitude_lengthens_the_path():
    swarm = place([0, 100])
    swarm[1].alt_m = 130.0
    net = mesh(swarm)
    assert net.graph[0][1]["distance_m"] == pytest.approx(np.hypot(100, 100))


def test_default_height_is_above_the_terrain():
    env = FakeEnv()
    env.terrain_height = lambda xy: np.where(xy[:, 0] > 50, 70.0, 0.0)
    swarm = place([0, 100])
    assert mesh(swarm, env=env)._pos[:, 2].tolist() == [30.0, 100.0]
    swarm[1].alt_m = 90.0                                          # absolute, as from a flight model
    assert mesh(swarm, env=env)._pos[:, 2].tolist() == [30.0, 90.0]


def test_loss_grows_with_distance_until_the_link_disappears():
    def loss(d):
        g = mesh(place([0, d])).graph
        return g[0][1]["loss"] if g.has_edge(0, 1) else 1.0
    losses = [loss(d) for d in (50, 300, 380, 440, 2000)]
    assert losses == sorted(losses) and losses[0] < 0.01 and losses[-1] == 1.0


def test_blocked_path_is_worse_than_clear():
    clear = mesh(place([0, 60]), env=FakeEnv())
    wall = mesh(place([0, 60]), env=FakeEnv(wall_x=30.0))
    assert np.all(clear.per_values() == mesh(place([0, 60])).per_values())      # env=None is clear
    assert wall.link_snr_db()[0] < clear.link_snr_db()[0] - 10
    assert not mesh(place([0, 300]), env=FakeEnv(wall_x=30.0)).graph.has_edge(0, 1)


def test_measured_loss_matches_the_edge():
    net = mesh(place([0, 420]))
    p = net.graph[0][1]["loss"]
    assert 0.05 < p < 0.4
    sends = []
    for t in range(1, 1500):
        net.update(float(t))
        sends.append(net.send(0, 1, 1024))
    attempts = sum(r.bytes_on_air for r in sends) / (1024 + QUIET.header_bytes)
    expected = (1 - p ** HIFI_MAX_TRIES) / (1 - p)                 # truncated geometric
    assert attempts / len(sends) == pytest.approx(expected, rel=0.05)


def test_interference_lowers_snr_and_is_not_all_or_nothing():
    def run(power):
        rng = np.random.default_rng(4)
        swarm = make_swarm(60, rng)
        jam = None if power is None else Interferer(np.full(2, swarm.area_m / 2), power)
        return mesh(swarm, jammer=jam).graph.number_of_edges()
    edges = [run(p) for p in (None, 0.0, 10.0, 20.0, 30.0, 40.0, 60.0)]
    assert edges == sorted(edges, reverse=True) and edges[-1] < 0.01 * edges[0]
    assert sum(0 < e < edges[0] for e in edges) >= 3


def test_channel_hopping_rides_out_narrowband_interference():
    def jam(mode):
        return Interferer(np.array([100.0, 50.0]), 30.0, mode=mode)
    fixed = mesh(place([0, 200]), jammer=jam("spot"), params=rf.RadioParams(n_channels=1, shadow_los_db=0.0))
    hopping = mesh(place([0, 200]), jammer=jam("spot"))
    assert not fixed.graph.has_edge(0, 1)
    assert hopping.graph[0][1]["loss"] == pytest.approx(1 / 3, abs=0.02)
    assert not mesh(place([0, 200]), jammer=jam("barrage")).graph.has_edge(0, 1)


def test_hidden_transmitters_interfere():
    # 0 cannot hear 2, but 1 sits between them. 2 and 3 talk during the first step.
    p = rf.RadioParams(shadow_los_db=0.0, beacon_hz=0.0, carrier_sense_dbm=-75.0)
    net = mesh(place([0, 250, 500, 520]), params=p)
    quiet = net.link_snr_db()[0]
    for _ in range(20):
        net.send(2, 3, 5000)
    net.update(1.0)
    assert net.link_snr_db()[0] < quiet - 3
    net.update(2.0)
    assert net.link_snr_db()[0] == pytest.approx(quiet)


def offered_load(n_messages, seed=0):
    """Ten co-located sender/receiver pairs sharing one channel in one step."""
    p = rf.RadioParams(n_channels=1, shadow_los_db=0.0, beacon_hz=0.0)
    swarm = place(np.arange(20) * 2.0)
    net = mesh(swarm, seed=seed, params=p)
    results = [net.send(2 * (k % 10), 2 * (k % 10) + 1, 1024) for k in range(n_messages)]
    return net, results


def test_shared_channel_saturates():
    wait, failed, airtime = [], [], []
    for n in (20, 100, 180, 400):
        net, results = offered_load(n)
        done = [r for r in results if r.delivered]
        wait.append(np.mean([r.queue_s for r in done]))
        failed.append(1 - len(done) / n)
        airtime.append(net.step_airtime_s)
    assert wait[0] < wait[1] < wait[2] and wait[2] > 5 * wait[0]
    assert failed[0] == failed[1] == 0.0 and failed[-1] > 0.4
    assert airtime[-1] <= QUIET.mac_efficiency and airtime[-1] == pytest.approx(QUIET.mac_efficiency, rel=0.02)


def test_queue_wait_follows_md1():
    net, _ = offered_load(100)
    r = net.send(0, 1, 1024)
    air = float(net._airtime(1024, 2e6))
    rho = 90 * air / QUIET.mac_efficiency                          # its own ten packets do not count
    assert r.queue_s == pytest.approx(float(rf.md1_wait(rho / air, air)), rel=1e-6)


def test_distant_groups_reuse_the_channel():
    p = rf.RadioParams(n_channels=1, shadow_los_db=0.0, beacon_hz=0.0)
    net = mesh(place([0, 10, 5000, 5010]), params=p)
    for _ in range(100):
        net.send(0, 1, 1024)
    assert net.send(2, 3, 1024).queue_s == 0.0
    assert net.channel_load()[0] > 0.4 and net.channel_load()[2] < 0.01


def test_step_resets_the_channel():
    net, results = offered_load(400)
    assert not results[-1].delivered
    net.update(1.0)
    assert net.step_airtime_s == 0.0
    assert net.send(0, 1, 1024).delivered
    big = 200_000                                                  # 0.8 s on air, needs a longer step
    assert not mesh(place([0, 10]), params=QUIET, dt_s=0.5).send(0, 1, big).delivered
    assert mesh(place([0, 10]), params=QUIET, dt_s=2.0).send(0, 1, big).delivered


def test_dead_drones_are_skipped():
    net = mesh(place([0, 300, 600]))
    assert net.path(0, 2) == [0, 1, 2]
    net.swarm.fail([1])
    assert net.path(0, 2) is None and not net.send(0, 2, 10).delivered
    net.update(1.0)
    assert set(net.graph) == {0, 2}


def test_battery_death_stops_a_message():
    swarm = place([0, 100])
    swarm[0].energy_j = 1e-6
    net = mesh(swarm)
    assert not net.send(0, 1, 5000).delivered and not swarm[0].alive


def test_backhaul():
    swarm = place([0, 100], DroneClass.GATEWAY)
    net = mesh(swarm)
    r = net.backhaul_send(0, 5000)
    assert r.delivered and r.latency_s > 0.6 and r.bytes_on_air == 5000 and 0 <= r.queue_s < 0.1
    assert sum(net.backhaul_send(0, 50_000).delivered for _ in range(5)) == 2     # 1 Mbit/s is used up
    losses = []
    for d in (10, 100, 300, 1000, 5000):
        net = mesh(swarm, jammer=Interferer(np.array([float(d), 0.0]), 35.0))
        losses.append(net.backhaul_packet_loss(0))
    assert losses == sorted(losses, reverse=True) and losses[0] > 0.99 and losses[-1] < 0.01
    with pytest.raises(ValueError):
        mesh(place([0])).backhaul_send(0, 10)


def run_swarm(seed, n=40, steps=8):
    rng = np.random.default_rng(seed)
    swarm = make_swarm(n, rng)
    net = HighFidelityMesh(swarm, np.random.default_rng(seed + 1), FakeEnv(wall_x=300.0, rain_mm_h=5.0),
                           Interferer(np.zeros(2), 25.0, mode="sweep"))
    out = []
    for t in range(steps):
        swarm.step(1.0)
        net.update(float(t))
        out += [net.send(*map(int, rng.choice(n, 2, replace=False)), 3000) for _ in range(20)]
        out.append((net.link_snr_db().tolist(), net.total_bytes))
    return out


def test_deterministic():
    assert run_swarm(5) == run_swarm(5)
    assert run_swarm(5) != run_swarm(6)


def test_shadowing_is_symmetric_and_correlated_over_distance():
    swarm = make_swarm(60, np.random.default_rng(0))
    net = HighFidelityMesh(swarm, np.random.default_rng(1))
    first = net._shadow.copy()
    assert np.allclose(first, first.T)
    net.update(1.0)
    assert np.allclose(net._shadow, first)                         # nobody moved
    iu = np.triu_indices(60, 1)
    for _ in range(5):
        swarm.step(1.0)                                            # 15 m each
    net.update(2.0)
    r = np.corrcoef(first[iu], net._shadow[iu])[0, 1]
    assert 0.2 < r < 0.65                                          # about exp(-30/30)


def test_runtime_at_200_drones():
    swarm = make_swarm(200, np.random.default_rng(0))
    net = HighFidelityMesh(swarm, np.random.default_rng(1), FakeEnv())
    start = time.process_time()
    for t in range(10):
        swarm.step(1.0)
        net.update(float(t))
        for k in range(30):
            net.send(k, 199 - k, 2000)
    assert time.process_time() - start < 5.0                       # 60 steps in 30 s, several times the norm
