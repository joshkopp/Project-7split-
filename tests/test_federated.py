"""Federated averaging over mesh and backhaul."""
import numpy as np
import pytest

from fake_network import FakeNetwork, line_swarm
from swarm_sim import ai_distributed as ai


def make_fl(classes, range_m=1e9, **kw):
    swarm = line_swarm(classes)
    net = FakeNetwork(swarm, range_m)
    kw = {"test_size": 200, "baseline_epochs": 1, **kw}
    return swarm, net, ai.make_mechanism("federated", swarm, net, np.random.default_rng(0), **kw)


@pytest.fixture
def constant_updates(monkeypatch):
    """Replace local training: each client returns its sample count as every weight."""
    monkeypatch.setattr(ai, "sgd", lambda model, x, *a: model.set_vector(
        np.full_like(model.get_vector(), len(x))))


def expected(mech, clients):
    n = np.array([len(mech.data[c][0]) for c in clients], float)
    return (n * n).sum() / n.sum()


def test_fedavg_weights_by_sample_count():
    out = ai.fedavg([np.array([0.0, 4.0]), np.array([4.0, 0.0])], [1, 3])
    np.testing.assert_allclose(out, [3.0, 1.0])
    with pytest.raises(ValueError):
        ai.fedavg([], [])


def test_client_data_is_non_iid():
    _, _, mech = make_fl(["gateway"] + ["worker"] * 12)
    share = [y.mean() for _, y in mech.data.values()]
    assert np.std(share) > 0.2
    assert len({len(y) for _, y in mech.data.values()}) > 3
    assert 0 not in mech.data       # gateways have no camera


def test_round_equals_weighted_average_of_clients(constant_updates):
    _, _, mech = make_fl(["gateway", "worker", "scout", "worker"])
    rec = mech.step(0.0)
    assert rec.success and rec.participating == 3
    np.testing.assert_allclose(mech.weights, expected(mech, [1, 2, 3]), rtol=1e-5)
    assert rec.latency_s > 0 and rec.energy_j > 0 and rec.bytes == mech.network.total_bytes


def test_only_reachable_clients_contribute(constant_updates):
    swarm, net, mech = make_fl(["gateway", "worker", "worker", "worker"])
    net.blocked = {2}
    swarm.fail([3])
    net.update(0.0)
    energy = swarm[2].energy_j
    rec = mech.step(0.0)
    assert rec.participating == 1 and rec.success
    np.testing.assert_allclose(mech.weights, expected(mech, [1]), rtol=1e-5)
    assert swarm[2].energy_j == energy


def test_zero_participants_leaves_model_unchanged():
    swarm, net, mech = make_fl(["gateway", "worker", "worker"])
    before = mech.weights.copy()
    net.blocked = {0, 1, 2}
    net.update(0.0)
    rec = mech.step(0.0)
    assert not rec.success and rec.participating == 0
    assert np.isnan(rec.latency_s) and np.isfinite(rec.accuracy)
    np.testing.assert_array_equal(mech.weights, before)
    swarm.fail([0, 1, 2])
    net.update(1.0)
    assert not mech.step(1.0).success


def test_partitioned_groups_merge_over_backhaul(constant_updates):
    # Two islands: {0, 1, 2} and {5, 6}; 3 and 4 are dead.
    swarm, net, mech = make_fl(["gateway", "worker", "worker", "worker", "worker", "gateway", "worker"],
                               range_m=110)
    swarm.fail([3, 4])
    net.update(0.0)
    assert net.path(0, 5) is None
    rec = mech.step(0.0)
    assert rec.participating == 3 and net.backhaul_calls == 4      # up and down, both ways
    np.testing.assert_allclose(mech.weights, expected(mech, [1, 2, 6]), rtol=1e-5)
    net.backhaul_ok = False
    rec = mech.step(1.0)
    assert rec.success and rec.participating == 2
    np.testing.assert_allclose(mech.weights, expected(mech, [1, 2]), rtol=1e-5)


def test_worker_takes_over_without_gateways():
    swarm, net, mech = make_fl(["gateway", "worker", "worker", "scout"])
    swarm.fail([0])
    net.update(0.0)
    rec = mech.step(0.0)
    assert rec.success and rec.participating == 3


def test_global_accuracy_improves_and_is_reproducible():
    def run():
        _, _, mech = make_fl(["gateway"] + ["worker"] * 15, test_size=500, baseline_epochs=8)
        return [mech.step(float(t)) for t in range(40)]
    a, b = run(), run()
    assert [r.accuracy for r in a] == [r.accuracy for r in b]
    first, last = a[0].accuracy, np.mean([r.accuracy for r in a[-5:]])
    assert last > 0.75 and last > first + 0.15
    assert a[-1].baseline_accuracy >= last - 0.03


def test_non_iid_data_slows_convergence():
    def early_accuracy(iid, seed):
        swarm = line_swarm(["gateway"] + ["worker"] * 15)
        mech = ai.make_mechanism("federated", swarm, FakeNetwork(swarm), np.random.default_rng(seed),
                                 test_size=500, baseline_epochs=1, iid=iid)
        return np.mean([mech.step(float(t)).accuracy for t in range(20)])

    gap = [early_accuracy(True, s) - early_accuracy(False, s) for s in range(3)]
    assert np.mean(gap) > 0.01


def test_coordinator_stays_and_failover_uses_its_own_copy(constant_updates):
    swarm, net, mech = make_fl(["gateway", "worker", "worker", "gateway", "worker"])
    mech.step(0.0)
    first = mech.coordinator
    mech.step(1.0)
    assert mech.coordinator == first
    other = 3 if first == 0 else 0
    mech.copies[other] = np.full_like(mech.weights, 7.0)
    swarm.fail([first])
    net.update(2.0)
    mech._compute = lambda *a: (False, 0.0)      # nobody trains, so the restored copy stays visible
    mech.step(2.0)
    assert mech.coordinator != first
    expected_copy = mech.copies[mech.coordinator]
    np.testing.assert_array_equal(mech.weights, expected_copy)
