"""Battery model: curve shape, discharge, temperature, cutoff, energy balance."""
import numpy as np
import pytest

from swarm_sim.battery import BatteryPack, ocv_v

CLASSES = ["scout", "worker", "gateway"]
CRUISE_W = np.array([65.0, 160.0, 400.0])


def endurance_s(temperature_c, power_w=CRUISE_W, params=None):
    pack = BatteryPack(CLASSES, temperature_c, params)
    end = np.full(3, np.nan)
    for t in range(1, 20000):
        pack.draw(power_w, 1.0, temperature_c)
        end[np.isnan(end) & pack.depleted] = t
        if pack.depleted.all():
            return end, pack
    raise AssertionError("pack never ran out")


def test_ocv_is_monotone_and_has_a_knee():
    soc = np.linspace(0, 1, 200)
    v = ocv_v(soc)
    assert (np.diff(v) > 0).all()
    assert v[0] > 3.0 and v[-1] == pytest.approx(4.2)
    slope = np.gradient(v, soc)
    assert slope[soc < 0.05].mean() > 5 * slope[(soc > 0.3) & (soc < 0.6)].mean()


def test_discharge_is_monotone():
    pack = BatteryPack(CLASSES, 25.0)
    soc, volts = [pack.soc.copy()], []
    for _ in range(600):
        pack.draw(CRUISE_W, 1.0, 25.0)
        soc.append(pack.soc.copy())
        volts.append(pack.voltage_v.copy())
    assert (np.diff(soc, axis=0) < 0).all()
    assert volts[-1].max() < 26 and (volts[-1] < volts[60]).all()


def test_load_causes_sag_and_rest_recovers():
    pack = BatteryPack(CLASSES, 25.0)
    rest = pack.voltage_v.copy()
    pack.draw(2 * CRUISE_W, 1.0, 25.0)
    loaded = pack.voltage_v.copy()
    pack.draw(0.0, 1.0, 25.0)
    assert (loaded < rest - 0.1).all()
    assert (pack.voltage_v > loaded + 0.1).all()
    assert (pack.voltage_v < rest).all()


def test_energy_balance():
    """Chemical energy used (integral of OCV dQ) equals delivered energy plus heat."""
    pack = BatteryPack(["worker"], 25.0, {"capacity_loss_per_c": 0.0})
    pack.draw(160.0, 900.0, 25.0)
    soc = np.linspace(pack.soc[0], 1.0, 2000)
    chemical = np.trapezoid(4 * ocv_v(soc), soc) * 5.2 * 3600
    assert pack.delivered_j[0] == pytest.approx(160.0 * 900)
    assert pack.delivered_j[0] + pack.heat_j[0] == pytest.approx(chemical, rel=2e-3)


def test_cold_shortens_endurance():
    warm, _ = endurance_s(25.0)
    cold, _ = endurance_s(-10.0)
    assert (cold < 0.9 * warm).all() and (cold > 0.4 * warm).all()


def test_cutoff_latches_and_stops_supply():
    _, pack = endurance_s(25.0)
    assert (pack.soc < 0.1).all()
    soc, delivered = pack.soc.copy(), pack.delivered_j.copy()
    pack.draw(CRUISE_W, 10.0, 25.0)
    assert pack.depleted.all()
    np.testing.assert_array_equal(pack.soc, soc)
    np.testing.assert_array_equal(pack.delivered_j, delivered)


def test_overload_depletes_instead_of_giving_nan():
    pack = BatteryPack(CLASSES, 25.0)
    pack.draw(1e5, 1.0, 25.0)
    assert pack.depleted.all() and np.isfinite(pack.voltage_v).all() and (pack.soc >= 0).all()


def test_endurance_hardly_depends_on_time_step():
    results = []
    for dt in (0.5, 5.0):
        pack, t = BatteryPack(["worker"], 20.0), 0.0
        while not pack.depleted[0]:
            pack.draw(160.0, dt, 20.0)
            t += dt
        results.append(t)
    assert results[0] == pytest.approx(results[1], rel=0.01)


def test_pack_specific_energy_is_realistic():
    pack = BatteryPack(CLASSES, 25.0)
    wh_per_kg = pack.nominal_energy_wh / pack._p["mass_kg"]
    assert (wh_per_kg > 100).all() and (wh_per_kg < 200).all()


def test_bad_input_is_rejected():
    pack = BatteryPack(CLASSES, 25.0)
    for bad in (np.nan, -1.0):
        with pytest.raises(ValueError):
            pack.draw(bad, 1.0, 25.0)
    with pytest.raises(ValueError):
        BatteryPack(CLASSES, 25.0, {"capasity_mah": 1.0})
