import numpy as np
import pytest

from swarm_sim.entities import SPECS
from swarm_sim.jamming import Interferer, backhaul_loss, link_quality

A = np.array([0.0, 0.0])


def at(d):
    return np.array([float(d), 0.0])


def jam(**kw):
    kw.setdefault("power_dbm", 20.0)
    return Interferer(pos=at(150), **kw)


@pytest.mark.parametrize("spec", SPECS.values())
def test_clean_loss_small_in_range(spec):
    assert link_quality(A, at(0.8 * spec.comm_range_m), spec.tx_power_dbm)[1] < 0.1


def test_loss_monotone_and_bounded():
    res = [link_quality(A, at(d), 20.0) for d in (0, 10, 100, 300, 1000, 1e5)]
    sinr, loss = zip(*res)
    assert list(sinr) == sorted(sinr, reverse=True)
    assert list(loss) == sorted(loss)
    assert all(0.0 <= p <= 1.0 for p in loss)


@pytest.mark.parametrize("mode", ["barrage", "spot"])
def test_jammer_degrades_link(mode):
    clean = link_quality(A, at(100), 20.0)
    hit = link_quality(A, at(100), 20.0, jammer=jam(mode=mode))
    assert hit[0] < clean[0] and hit[1] > clean[1] + 0.5


def test_effect_grows_with_power_and_proximity():
    loss = [link_quality(A, at(100), 20.0, jammer=jam(power_dbm=p))[1] for p in (-20, 0, 10, 30)]
    assert loss == sorted(loss)
    near = link_quality(A, at(100), 20.0, jammer=jam(power_dbm=0.0))[1]
    far = link_quality(A, at(-100), 20.0, jammer=jam(power_dbm=0.0))[1]
    assert near > far


def test_spot_concentrates_power():
    rx = at(100)
    spot = jam(mode="spot").interference_dbm(rx, 2.4e9, 2e6, 0.0)
    barrage = jam().interference_dbm(rx, 2.4e9, 2e6, 0.0)
    assert spot == pytest.approx(barrage + 10.0)


@pytest.mark.parametrize("j", [jam(mode="off"), jam(center_hz=5.8e9)])
def test_no_effect_when_off_or_out_of_band(j):
    assert j.overlap(2.4e9, 2e6, 0.0) == 0.0
    assert j.interference_dbm(at(100), 2.4e9, 2e6, 0.0) == float("-inf")
    assert link_quality(A, at(100), 20.0, jammer=j) == link_quality(A, at(100), 20.0)


def test_sweep_varies_and_repeats():
    j = jam(mode="sweep")
    ov = [j.overlap(2.4e9, 2e6, t) for t in np.arange(0.0, 10.0, 0.5)]
    assert min(ov) == 0.0 and max(ov) == pytest.approx(1.0)
    assert j.overlap(2.4e9, 2e6, 13.0) == pytest.approx(j.overlap(2.4e9, 2e6, 3.0))


def test_backhaul_resistant_but_degradable():
    assert backhaul_loss(A) < 0.01
    moderate = Interferer(pos=at(100), power_dbm=30.0)
    assert link_quality(at(-100), A, 23.0, jammer=moderate)[1] > 0.8
    assert backhaul_loss(A, jammer=moderate) < 0.1
    assert backhaul_loss(A, jammer=Interferer(pos=at(5), power_dbm=30.0)) > 0.9


def test_bad_mode():
    with pytest.raises(ValueError):
        jam(mode="nope")
