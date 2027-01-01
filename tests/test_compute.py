import numpy as np
import pytest

from swarm_sim.compute import ComputeModel, load_profile

NAMES = ["mcu", "embedded_soc", "edge_gpu"]


def test_profiles_load_and_order():
    p = [load_profile(n) for n in NAMES]
    assert p[0].peak_tops < p[1].peak_tops < p[2].peak_tops
    assert all(q.idle_w < q.active_w and q.resume_c < q.throttle_c for q in p)
    with pytest.raises(ValueError):
        load_profile("quantum")


def test_latency_scales_with_flops_when_compute_bound():
    m = ComputeModel(NAMES, 25.0)
    for i in range(3):
        t1, e1 = m.run(i, 1e8, 0)
        t2, e2 = m.run(i, 3e8, 0)
        assert t2 == pytest.approx(3 * t1) and e2 == pytest.approx(3 * e1)


def test_memory_bound():
    m = ComputeModel(["edge_gpu"], 25.0)
    t, _ = m.run(0, 1e6, 2.56e9)
    assert t == pytest.approx(0.1)
    assert m.run(0, 2e6, 2.56e9)[0] == pytest.approx(t)


def test_dvfs_slower_but_less_energy():
    m = ComputeModel(["embedded_soc"], 25.0)
    t_fast, e_fast = m.run(0, 1e9, 0)
    m.set_dvfs(0, 0.4)
    t_slow, e_slow = m.run(0, 1e9, 0)
    assert t_slow == pytest.approx(t_fast / 0.4)
    assert e_slow < e_fast


def test_idle_never_throttles():
    m = ComputeModel(NAMES, 35.0)
    for _ in range(2000):
        m.step(1.0)
    assert not m.throttled.any() and (m.temperature_c > 35).all()


@pytest.mark.parametrize("name", ["embedded_soc", "edge_gpu"])
def test_sustained_load_throttles_and_recovers(name):
    m = ComputeModel([name], 25.0)
    flops_1s = m.profiles[0].peak_tops * 1e12 * m.profiles[0].efficiency_frac
    cold = m.run(0, flops_1s, 0)[0]
    m.step(1.0)
    for _ in range(600):
        m.run(0, flops_1s, 0)
        m.step(1.0)
        if m.throttled[0]:
            break
    assert m.throttled[0]
    hot = m.run(0, flops_1s, 0)[0]
    assert hot == pytest.approx(2 * cold)
    for _ in range(600):
        m.step(1.0)
    assert not m.throttled[0]
    assert m.run(0, flops_1s, 0)[0] == pytest.approx(cold)


def test_long_job_heats_over_several_steps():
    a, b = ComputeModel(["edge_gpu"], 25.0), ComputeModel(["edge_gpu"], 25.0)
    flops_1s = 0.472e12 * 0.35
    a.run(0, 20 * flops_1s, 0)
    for _ in range(20):
        a.step(1.0)
        b.run(0, flops_1s, 0)
        b.step(1.0)
    assert a.temperature_c[0] == pytest.approx(b.temperature_c[0])
    assert np.isfinite(a.temperature_c).all()
