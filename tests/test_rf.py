import numpy as np
import pytest
from scipy.stats import norm

from swarm_sim import rf
from swarm_sim.jamming import (Interferer, NavigationOffset, hit_profile, jam_to_signal_db,
                               spectral_overlap)

F = 2.4e9


# ---------------------------------------------------------------- propagation

def test_free_space_matches_friis():
    # Link-budget form with km and MHz: 32.45 + 20log10(d_km) + 20log10(f_MHz)
    d = np.array([10.0, 100.0, 1000.0, 5000.0])
    expected = 32.45 + 20 * np.log10(d / 1000) + 20 * np.log10(F / 1e6)
    assert rf.free_space_loss_db(d, F) == pytest.approx(expected, abs=0.02)


def test_two_ray_limits():
    # Far beyond the crossover 4 pi ht hr / lambda the loss is d^4 / (ht hr)^2.
    ht = hr = 2.0
    d = np.array([2e3, 5e3, 1e4])
    assert rf.two_ray_loss_db(d, ht, hr, F) == pytest.approx(
        40 * np.log10(d) - 20 * np.log10(ht * hr), abs=0.1)
    # Without a reflection it is free space.
    assert rf.two_ray_loss_db(d, ht, hr, F, reflection=0.0) == pytest.approx(rf.free_space_loss_db(d, F))
    # Close in it oscillates around free space, at most 6 dB better.
    near = np.linspace(20, 300, 2000)
    gain = rf.free_space_loss_db(np.hypot(near, 0), F) - rf.two_ray_loss_db(near, 30.0, 30.0, F)
    assert gain.max() < 6.1 and gain.min() < -10


def test_log_distance_slope_and_blocked_path():
    assert rf.log_distance_loss_db(100.0, 2.0, F) == pytest.approx(rf.free_space_loss_db(100.0, F))
    assert rf.log_distance_loss_db(1000.0, 3.0) - rf.log_distance_loss_db(100.0, 3.0) == pytest.approx(30.0)
    a, b = np.array([0.0, 0, 30]), np.array([200.0, 0, 30])
    for model in ("log_distance", "free_space", "two_ray", "low_altitude"):
        p = rf.RadioParams(path_loss_model=model)
        assert rf.path_loss_db(a, b, False, p) > rf.path_loss_db(a, b, True, p) + 10


def test_rain_matters_only_at_high_frequency():
    assert rf.rain_loss_db(1000.0, 50.0, 2.4e9) < 0.02
    assert rf.rain_loss_db(1000.0, 50.0, 20e9) == pytest.approx(0.07504 * 50 ** 1.0995)
    assert rf.rain_loss_db(1000.0, 0.0) == 0.0


def test_shadowing_and_fading_statistics():
    rng = np.random.default_rng(0)
    s = rf.shadowing_db(rng, 6.0, 100_000)
    assert abs(s.mean()) < 0.1 and s.std() == pytest.approx(6.0, rel=0.02)
    rayleigh = rf.fading_power(rng, None, 200_000)
    rician = rf.fading_power(rng, 9.0, 200_000)
    assert rayleigh.mean() == pytest.approx(1.0, rel=0.02) and rician.mean() == pytest.approx(1.0, rel=0.02)
    assert np.mean(rayleigh < 0.1) == pytest.approx(1 - np.exp(-0.1), rel=0.05)
    k = 10 ** 0.9
    assert rician.var() == pytest.approx((1 + 2 * k) / (1 + k) ** 2, rel=0.03)


def test_directional_antenna():
    g = rf.antenna_gain_dbi(np.array([0.0, 30.0, 180.0]), "directional", 12.0, 60.0, 25.0)
    assert g == pytest.approx([12.0, 9.0, -13.0])            # -3 dB at half the beamwidth
    assert np.all(rf.antenna_gain_dbi([0.0, 90.0]) == 0.0)


def test_noise_floor():
    assert rf.noise_dbm(1e6, 0.0) == pytest.approx(-114.0)
    assert rf.sinr_db(-90.0, -100.0) == pytest.approx(10.0)
    assert rf.sinr_db(-90.0, -100.0, rf.db_to_mw(-100.0)) == pytest.approx(10 - 3.01, abs=0.01)


# ---------------------------------------------------------------- error rates

def test_ber_matches_theory():
    snr = np.arange(-5.0, 15.0)
    g = 10 ** (snr / 10)
    assert rf.ber(snr, "bpsk") == pytest.approx(norm.sf(np.sqrt(2 * g)))
    assert rf.ber(snr, "qpsk") == pytest.approx(norm.sf(np.sqrt(g)))
    assert rf.ber(snr, "dbpsk") == pytest.approx(0.5 * np.exp(-g))
    # Textbook operating point: BPSK needs Eb/N0 of about 9.6 dB for 1e-5.
    assert rf.ber(9.59, "bpsk") == pytest.approx(1e-5, rel=0.05)
    # QPSK equals BPSK at the same energy per bit, 3 dB more per symbol.
    assert rf.ber(snr + 10 * np.log10(2), "qpsk") == pytest.approx(rf.ber(snr, "bpsk"))


def test_qam16_against_symbol_decisions():
    """Nearest-neighbour formula against Gray-coded 4-level decisions in Gaussian noise."""
    rng = np.random.default_rng(1)
    gray = np.array([0b00, 0b01, 0b11, 0b10])
    for snr in (10.0, 14.0):
        level = rng.integers(0, 4, 400_000)
        x = (2 * level - 3) / np.sqrt(10)                     # one rail of a unit-energy constellation
        y = x + rng.normal(0, np.sqrt(0.5 / 10 ** (snr / 10)), level.size)
        seen = np.clip(np.round((y * np.sqrt(10) + 3) / 2), 0, 3).astype(int)
        wrong = gray[level] ^ gray[seen]
        measured = np.mean((wrong & 1) + (wrong >> 1)) / 2
        assert rf.ber(snr, "qam16") == pytest.approx(measured, rel=0.08)


def test_per():
    assert rf.per(1e-5, 1000) == pytest.approx(1 - (1 - 1e-5) ** 8000)
    assert rf.per(0.0, 1000) == 0.0 and rf.per(0.5, 1000) == pytest.approx(1.0)
    # The coding gain is an SNR shift.
    assert rf.per(rf.ber(7.0, "qpsk"), 500, 3.0) == pytest.approx(rf.per(rf.ber(10.0, "qpsk"), 500))
    assert rf.per(1e-4, 1000) > rf.per(1e-4, 100)


@pytest.mark.parametrize("modulation", list(rf.BITS_PER_SYMBOL))
@pytest.mark.parametrize("k_db", [None, 9.0])
def test_per_falls_monotonically_with_snr(modulation, k_db):
    snr = np.linspace(-10, 45, 300)
    flat = rf.per(rf.ber(snr, modulation), 1024)
    assert np.all(np.diff(flat) <= 1e-12) and flat[0] > 0.99 and flat[-1] < 1e-6
    faded = rf.faded_per(snr, 1024, k_db, modulation)
    assert np.all(np.diff(faded) <= 1e-12) and faded[0] > 0.99


def test_fading_average_matches_rayleigh_closed_form():
    for snr in (5.0, 10.0, 20.0):
        g = 10 ** (snr / 10)
        q = 10 * np.log10(rf._fading_quantiles(None))
        average = rf.ber(snr + q, "bpsk").mean()
        assert average == pytest.approx(0.5 * (1 - np.sqrt(g / (1 + g))), rel=0.06)


def test_fading_average_matches_sampling():
    rng = np.random.default_rng(2)
    for k_db in (None, 9.0):
        snr = 15.0 + 10 * np.log10(rf.fading_power(rng, k_db, 200_000))
        sampled = rf.per(rf.ber(snr, "qpsk"), 1024).mean()
        assert rf.faded_per(15.0, 1024, k_db) == pytest.approx(sampled, abs=0.01)


def test_link_range_is_where_the_budget_closes():
    p = rf.RadioParams()
    d = rf.link_range_m(20.0, 2e6, margin_db=10.0)
    at = np.array([d, 0.0, 30.0])
    snr = (20.0 - p.misc_loss_db - 10.0 - rf.path_loss_db(np.array([0.0, 0, 30]), at)
           - rf.noise_dbm(p.channel_bw_hz, p.noise_figure_db))
    loss = rf.faded_per(snr + rf.despread_gain_db(2e6), 1024, p.rician_k_los_db, "qpsk", p.coding_gain_db)
    assert loss == pytest.approx(0.1, abs=0.02)
    assert d < rf.link_range_m(23.0, 2e6, margin_db=10.0)          # more power
    assert d < rf.link_range_m(20.0, 250e3, margin_db=10.0)        # more energy per bit
    assert d > rf.link_range_m(20.0, 2e6, margin_db=10.0, los=False)


# ---------------------------------------------------------------- jamming

def test_jam_to_signal_formula():
    # 35 dBm source and 20 dBm sender at equal distance, a tenth of the source power in band.
    assert jam_to_signal_db(35, 20, 90, 90, share=0.1) == pytest.approx(5.0)
    # Doubling the source distance at exponent 2 costs 6 dB; antenna discrimination adds on top.
    far = rf.free_space_loss_db(200.0)
    near = rf.free_space_loss_db(100.0)
    assert jam_to_signal_db(20, 20, far, near) == pytest.approx(-6.02, abs=0.01)
    assert jam_to_signal_db(20, 20, far, near, rx_gain_to_jam_db=-13, rx_gain_to_signal_db=12) \
        == pytest.approx(-31.02, abs=0.01)
    assert jam_to_signal_db(35, 20, 90, 90, share=0.0) == -np.inf


def test_processing_gain():
    assert rf.processing_gain_db(80e6, 2e6) == pytest.approx(16.02, abs=0.01)
    # Spread over the whole hop set, a barrage source delivers 1/gain of its power per channel.
    barrage = Interferer(np.zeros(2), 30.0, F, 80e6, "barrage")
    assert -10 * np.log10(spectral_overlap(barrage, F, 2e6, 0.0)) == pytest.approx(16.02, abs=0.01)


def test_spectral_overlap():
    def jam(mode, **k):
        return Interferer(np.zeros(2), 30.0, F, 20e6, mode, **k)
    assert spectral_overlap(jam("barrage"), F, 2e6, 0.0) == pytest.approx(0.1)
    assert spectral_overlap(jam("spot"), F, 2e6, 0.0) == pytest.approx(1.0)
    assert spectral_overlap(jam("spot"), F + 1e6, 2e6, 0.0) == pytest.approx(0.5)
    assert spectral_overlap(jam("spot"), F + 5e6, 2e6, 0.0) == 0.0
    assert spectral_overlap(jam("off"), F, 2e6, 0.0) == 0.0
    # A real filter leaks a little of the adjacent channel, and a sharp one tends to the ideal.
    leak = [spectral_overlap(jam("spot"), F + 3e6, 2e6, 0.0, n) for n in (2, 4, 8)]
    assert leak[0] > leak[1] > leak[2] > 0.0
    assert spectral_overlap(jam("barrage"), F, 2e6, 0.0, 40) == pytest.approx(0.1, rel=0.01)


def test_hit_profile():
    channels = F + np.array([-5e6, 0.0, 5e6])
    spot = Interferer(np.zeros(2), 30.0, F, 20e6, "spot")
    assert hit_profile(spot, channels, 2e6, 0.0) == pytest.approx((1 / 3, 1.0))
    barrage = Interferer(np.zeros(2), 30.0, F, 20e6, "barrage")
    assert hit_profile(barrage, channels, 2e6, 0.0) == pytest.approx((1.0, 0.1))
    # Over whole sweeps a 2 MHz channel is touched while the centre moves 4 MHz of its 18 MHz travel.
    sweep = Interferer(np.zeros(2), 30.0, F, 20e6, "sweep", sweep_period_s=1.0)
    hit, share = hit_profile(sweep, [F], 2e6, 0.0, 1.0, samples=900)
    assert hit == pytest.approx(4 / 18, abs=0.01) and share == pytest.approx(0.5, abs=0.02)
    assert hit_profile(None, channels, 2e6, 0.0) == (0.0, 0.0)


def test_navigation_offset_is_local_and_bounded():
    nav = NavigationOffset(np.zeros(2), radius_m=100.0, start_s=10.0, drift_mps=2.0, max_offset_m=30.0)
    pos = np.array([[0.0, 0.0], [500.0, 0.0]])
    assert np.all(nav.offset(pos, 5.0)[0] == 0.0)
    shift, clock = nav.offset(pos, 15.0)
    assert shift == pytest.approx(np.array([[10.0, 0.0], [0.0, 0.0]])) and clock[0] > clock[1] == 0.0
    assert nav.offset(pos, 1000.0)[0][0, 0] == pytest.approx(30.0)


# ---------------------------------------------------------------- queues

def simulate_wait(arrival_hz, service, n, rng):
    """Single-server first-come-first-served queue, event by event."""
    clock = free = total = 0.0
    gaps = rng.exponential(1 / arrival_hz, n)
    for gap, s in zip(gaps, service):
        clock += gap
        start = max(clock, free)
        total += start - clock
        free = start + s
    return total / n


@pytest.mark.parametrize("rho", [0.3, 0.6, 0.8])
def test_queue_wait_matches_event_simulation(rho):
    rng, n, s = np.random.default_rng(3), 300_000, 0.01
    assert rf.mm1_wait(rho / s, s) == pytest.approx(rho * s / (1 - rho))
    assert simulate_wait(rho / s, rng.exponential(s, n), n, rng) == pytest.approx(
        rf.mm1_wait(rho / s, s), rel=0.08)
    assert simulate_wait(rho / s, np.full(n, s), n, rng) == pytest.approx(
        rf.md1_wait(rho / s, s), rel=0.08)
    assert rf.md1_wait(rho / s, s) == pytest.approx(rf.mm1_wait(rho / s, s) / 2)


def test_queue_is_unstable_at_full_load():
    assert rf.mm1_wait(100.0, 0.01) == np.inf and rf.mm1_wait(0.0, 0.01) == 0.0


def test_tdma_queue():
    q = rf.TdmaQueue(1e6, slot_s=0.01, slots_per_frame=10, dt_s=1.0)
    phases = np.random.default_rng(0).random(2000)
    waits = []
    for phase in phases:
        q.begin_step(1.0)
        waits.append(q.submit(0, 1000, phase)[0])
    assert np.mean(waits) == pytest.approx(0.05, rel=0.03)        # half a frame when idle
    q.begin_step(1.0)
    got = [q.submit(k, 12_500, 0.0) for k in range(12)]            # 0.1 s each
    assert all(g[1] == pytest.approx(0.1) for g in got[:10]) and got[10] is got[11] is None
    waits = [g[0] for g in got[:10]]
    assert waits[0] == 0.0 and np.all(np.diff(waits) > 0)
