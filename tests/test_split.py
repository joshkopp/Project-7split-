"""Split computing (partitioning, fault tolerance) and ensemble inference."""
import numpy as np
import pytest

from fake_network import FakeNetwork, line_swarm
from swarm_sim import ai_distributed as ai
from swarm_sim.entities import make_swarm, rng_streams


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(0)
    return ai.train(ai.full_cnn(rng), *ai.make_patches(2500, rng), rng, epochs=6)


@pytest.fixture(scope="module")
def detectors():
    rng = np.random.default_rng(1)
    swarm = line_swarm(["worker"])
    return ai.make_mechanism("ensemble", swarm, FakeNetwork(swarm), rng).models


def make_split(model, classes=("worker",) * 5 + ("scout",), **kw):
    swarm = line_swarm(classes)
    net = FakeNetwork(swarm)
    return swarm, net, ai.make_mechanism("split", swarm, net, np.random.default_rng(2), model=model, **kw)


def test_partition_finds_the_cheapest_cut_within_budget():
    flops, sizes = [10, 10, 10], [100, 50, 5]
    link = lambda a, b, nbytes: nbytes * 1.0
    lat, cuts = ai.partition(flops, sizes, [20, 20], [10, 10], link)
    assert cuts == (0, 2, 3) and lat == pytest.approx(3 + 5)
    # A weaker first node forces the earlier, more expensive cut.
    assert ai.partition(flops, sizes, [10, 20], [10, 10], link)[1] == (0, 1, 3)
    assert ai.partition(flops, sizes, [10, 10], [10, 10], link) is None


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(3)
    net = ai.light_cnn(rng)
    net.params = [[p.astype(np.float64) for p in unit] for unit in net.params]
    x, y = ai.make_patches(6, rng)
    x = x.astype(np.float64)

    def loss():
        z = net.forward(x)
        return float(np.mean(np.logaddexp(0, z) - y * z))

    grads = net.gradients(x, y)
    for unit, g_unit in zip(net.params, grads):
        for p, g in zip(unit, g_unit):
            i = np.unravel_index(np.argmax(np.abs(g)), g.shape)
            old, eps = p[i], 1e-6
            p[i] = old + eps
            up = loss()
            p[i] = old - eps
            down = loss()
            p[i] = old
            assert g[i] == pytest.approx((up - down) / (2 * eps), rel=1e-3)


def test_split_forward_equals_whole_forward(model):
    x, _ = ai.make_patches(20, np.random.default_rng(4))
    for cut in range(1, model.n_units):
        np.testing.assert_allclose(model.forward(model.forward(x, 0, cut), cut), model.forward(x), atol=1e-4)


def test_frame_runs_over_a_chain_within_budgets(model):
    swarm, net, mech = make_split(model)
    recs = [mech.step(float(t)) for t in range(5)]
    assert all(r.success and r.participating == len(mech.chain) >= 2 for r in recs)
    for k, node in enumerate(mech.chain):
        work = sum(mech.unit_flops[mech.cuts[k]:mech.cuts[k + 1]])
        assert work <= swarm[node].flops_per_s * mech.budget_s
    acc, base = np.mean([(r.accuracy, r.baseline_accuracy) for r in recs], axis=0)
    assert base > 0.85 and abs(acc - base) < 0.02       # 8-bit links cost little
    assert all(r.latency_s > 0 and r.bytes > 0 and r.energy_j > 0 for r in recs)
    assert all(np.isnan(r.recovery_time_s) for r in recs)
    assert sum(r.bytes for r in recs) == net.total_bytes


@pytest.mark.parametrize("position", [0, -1])
@pytest.mark.parametrize("how", ["dies", "unreachable"])
def test_lost_chain_member_triggers_repartition(model, position, how):
    swarm, net, mech = make_split(model)
    before = mech.step(0.0)
    lost = mech.chain[position]
    if how == "dies":
        swarm.fail([lost])
    else:
        net.blocked.add(lost)
    net.update(1.0)
    rec = mech.step(1.0)
    if how == "unreachable" and position == 0:      # the scene's camera is cut off
        assert not rec.success
        return
    assert rec.success and len(mech.chain) >= 2
    assert lost not in mech.chain
    assert mech.detect_timeout_s < rec.recovery_time_s < 5
    assert rec.latency_s > rec.recovery_time_s      # the frame also pays for the rebuild
    assert rec.accuracy > 0.8
    after = mech.step(2.0)
    assert after.success and np.isnan(after.recovery_time_s) and rec.latency_s > after.latency_s


def test_battery_running_out_mid_frame_is_recovered(model):
    swarm, net, mech = make_split(model)
    mech.step(0.0)
    lost = mech.chain[-1]
    swarm[lost].energy_j = 0.5 * mech.boundary_bytes[mech.cuts[-2]] * swarm[lost].spec.rx_j_per_byte
    rec = mech.step(1.0)
    assert not swarm[lost].alive
    assert rec.success and lost not in mech.chain and rec.recovery_time_s > 0


def test_outage_fails_then_counts_towards_recovery(model):
    swarm, net, mech = make_split(model)
    mech.step(0.0)
    net.blocked = set(range(len(swarm)))
    for t in (1.0, 2.0, 3.0):
        net.update(t)
        rec = mech.step(t)
        assert not rec.success and np.isnan(rec.accuracy) and np.isnan(rec.recovery_time_s)
    net.blocked = set()
    net.update(4.0)
    rec = mech.step(4.0)
    assert rec.success and 3.0 < rec.recovery_time_s < 8.0
    swarm.fail(range(len(swarm)))
    net.update(5.0)
    assert not mech.step(5.0).success


def test_fast_drone_still_splits_until_it_is_alone(model):
    swarm, net, mech = make_split(model, ("worker", "worker"))
    swarm[0].flops_per_s *= 3
    assert mech.step(0.0).participating == 2
    swarm.fail([1])
    net.update(1.0)
    rec = mech.step(1.0)
    assert rec.success and mech.chain == [0] and rec.bytes == 0 and rec.recovery_time_s > 0


# ------------------------------------------------------------------ ensemble

def run_ensemble(detectors, rho, steps=60, noise_std=0.0):
    swarm = line_swarm(["worker"] * 5, spacing=2.0)
    mech = ai.make_mechanism("ensemble", swarm, FakeNetwork(swarm), np.random.default_rng(5),
                             models=detectors, noise_correlation=rho)
    recs, corr = [], []
    for t in range(steps):
        recs.append(mech.step(float(t), noise_std))
        corr.append(mech.last_info["error_correlation"])
    return mech, recs, np.nanmean(corr)


def test_ensemble_gain_shrinks_with_error_correlation(detectors):
    gain, corr = {}, {}
    for rho in (0.0, 1.0):
        _, recs, corr[rho] = run_ensemble(detectors, rho)
        assert all(r.success and r.participating == 5 for r in recs)
        gain[rho] = np.mean([r.accuracy - r.baseline_accuracy for r in recs])
    assert gain[0.0] > 0.03
    assert gain[0.0] > gain[1.0] + 0.01
    assert corr[1.0] > corr[0.0] + 0.05


def test_view_noise_has_the_configured_correlation(detectors):
    mech, _, _ = run_ensemble(detectors, 0.4, steps=1)
    noise = mech.views(np.zeros((400, 16, 16, 1)), 2, noise_std=0.2)
    assert np.corrcoef(noise.reshape(2, -1))[0, 1] == pytest.approx(0.4, abs=0.02)
    assert noise.std() == pytest.approx(np.hypot(mech.view_noise_std, 0.2), rel=0.02)


def test_noise_lowers_accuracy_and_missing_quorum_fails(detectors):
    acc = [np.mean([r.accuracy for r in run_ensemble(detectors, 0.5, noise_std=s)[1]]) for s in (0.0, 0.5)]
    assert acc[1] < acc[0] - 0.05
    mech, _, _ = run_ensemble(detectors, 0.5, steps=1)
    mech.swarm.fail(range(4))
    mech.network.update(1.0)
    assert not mech.step(1.0).success
    mech.swarm.fail([4])
    assert not mech.step(2.0).success


# ------------------------------------------------------- real network, end to end

@pytest.mark.parametrize("name", ai.MECHANISMS)
def test_runs_on_the_real_mesh_with_node_loss(name):
    comm = pytest.importorskip("swarm_sim.comm")
    rngs = rng_streams(7)
    swarm = make_swarm(40, rngs["swarm"])
    net = comm.MeshNetwork(swarm, rngs["comm"])
    mech = ai.make_mechanism(name, swarm, net, rngs["ai"])
    recs = []
    for t in range(10):
        if t == 5:
            swarm.fail(mech.chain if name == "split" else range(8))
        swarm.step(1.0)
        net.update(float(t))
        recs.append(mech.step(float(t), 0.05))
    assert sum(r.success for r in recs) >= 7
    assert sum(r.bytes for r in recs) == net.total_bytes
    if name == "split":
        assert recs[5].recovery_time_s > 0


def test_split_latency_matches_hand_calculation(model):
    swarm, net, mech = make_split(model)
    mech.step(0.0)
    rec = mech.step(1.0)          # chain already built: pure inference
    chain, cuts = mech.chain, mech.cuts
    compute = sum(sum(mech.unit_flops[cuts[k]:cuts[k + 1]]) / swarm[n].flops_per_s
                  for k, n in enumerate(chain))
    transfer = sum(net.send(chain[k - 1], chain[k], mech.boundary_bytes[cuts[k]]).latency_s
                   for k in range(1, len(chain)))
    transfer += net.send(chain[-1], chain[0], mech.frame_patches + ai.HEADER_BYTES).latency_s
    assert rec.latency_s == pytest.approx(compute + transfer, rel=1e-6)
