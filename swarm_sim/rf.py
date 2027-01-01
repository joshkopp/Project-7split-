"""Textbook radio-link formulas for the high-fidelity network (link-level only, no waveforms).

Distances in metres, frequencies in Hz, gains and losses in dB, powers in dBm. All functions accept arrays.
Formulas, sources and limits: notes/hifi_rf.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import erfc, erfcinv
from scipy.stats import ncx2

C_M_S = 299_792_458.0
THERMAL_NOISE_DBM_HZ = -174.0     # kT at about 290 K


@dataclass(frozen=True)
class RadioParams:
    """Radio assumptions shared by all drones. Ranges in comments are plausible, not measured."""
    center_hz: float = 2.4e9              # 2.4-2.48 GHz ISM band
    channel_bw_hz: float = 2e6            # 1-20 MHz; 2 MHz as in the low-fidelity model
    n_channels: int = 3                   # orthogonal channels a packet hops over, 1-16
    channel_spacing_hz: float = 5e6       # >= channel_bw_hz
    modulation: str = "qpsk"
    coding_gain_db: float = 3.0           # 0-6 dB
    noise_figure_db: float = 7.0          # 5-10 dB
    antenna_gain_dbi: float = 0.0         # -3..3 dBi, small omni on an airframe
    misc_loss_db: float = 3.0             # polarisation, airframe and implementation, 2-6 dB
    path_loss_model: str = "log_distance"  # log_distance, free_space, two_ray, low_altitude
    exponent_los: float = 2.7             # 2.0-2.8; same value as the low-fidelity model
    exponent_nlos: float = 3.5            # 3-5
    shadow_los_db: float = 3.0            # 2-5 dB
    shadow_nlos_db: float = 7.0           # 6-10 dB
    shadow_corr_m: float = 30.0           # decorrelation distance, 10-100 m
    rician_k_los_db: float = 9.0          # 5-15 dB air to air; NLoS links are Rayleigh
    carrier_sense_dbm: float = -85.0      # -95..-75 dBm
    mac_efficiency: float = 0.85          # usable share of airtime (gaps, backoff), 0.5-0.9
    header_bytes: int = 24                # 15-40 per packet
    ack_bytes: int = 12                   # 5-20
    beacon_bytes: int = 48                # periodic neighbour/state broadcast, 20-200
    beacon_hz: float = 1.0                # 0.2-10 Hz


# ------------------------------------------------------------------ propagation

def free_space_loss_db(d_m, f_hz: float = 2.4e9):
    return 20.0 * np.log10(4.0 * np.pi * np.maximum(d_m, 1.0) * f_hz / C_M_S)


def two_ray_loss_db(ground_d_m, h_tx_m, h_rx_m, f_hz: float = 2.4e9, reflection: float = -1.0):
    """Direct plus ground-reflected ray over flat ground. Tends to 40log10(d) - 20log10(ht hr)."""
    d = np.asarray(ground_d_m, float)
    lam = C_M_S / f_hz
    direct = np.maximum(np.hypot(d, np.subtract(h_tx_m, h_rx_m)), 1.0)
    bounced = np.maximum(np.hypot(d, np.add(h_tx_m, h_rx_m)), 1.0)
    phase = 2.0 * np.pi * (bounced - direct) / lam
    field = np.abs(1.0 / direct + reflection * np.exp(-1j * phase) / bounced)
    return -20.0 * np.log10(np.maximum(lam / (4.0 * np.pi) * field, 1e-15))


def log_distance_loss_db(d_m, exponent=2.7, f_hz: float = 2.4e9, ref_m: float = 1.0):
    d = np.maximum(d_m, ref_m)
    return free_space_loss_db(ref_m, f_hz) + 10.0 * np.asarray(exponent) * np.log10(d / ref_m)


def low_altitude_loss_db(d_m, los=True, f_hz: float = 2.4e9):
    """Median of the ITU-R P.1411-9 below-rooftop site-general model (LoS / urban high-rise NLoS)."""
    d, f_ghz = np.log10(np.maximum(d_m, 1.0)), np.log10(f_hz / 1e9)
    clear = 21.2 * d + 29.2 + 21.1 * f_ghz
    blocked = 40.0 * d + 10.2 + 23.6 * f_ghz
    return np.where(los, clear, np.maximum(clear, blocked))


def path_loss_db(pos_a, pos_b, los=True, params: RadioParams = RadioParams()):
    """Median path loss between 3D points (..., 3); z is height above ground."""
    a, b = np.asarray(pos_a, float), np.asarray(pos_b, float)
    d = np.linalg.norm(a - b, axis=-1)
    f, model = params.center_hz, params.path_loss_model
    if model == "log_distance":
        return log_distance_loss_db(d, np.where(los, params.exponent_los, params.exponent_nlos), f)
    if model == "low_altitude":
        return low_altitude_loss_db(d, los, f)
    if model == "free_space":
        clear = free_space_loss_db(d, f)
    elif model == "two_ray":
        clear = two_ray_loss_db(np.linalg.norm(a[..., :2] - b[..., :2], axis=-1), a[..., 2], b[..., 2], f)
    else:
        raise ValueError(f"unknown path loss model {model!r}")
    # Neither formula covers blocked paths, so borrow the log-distance excess.
    excess = 10.0 * (params.exponent_nlos - params.exponent_los) * np.log10(np.maximum(d, 1.0))
    return clear + np.where(los, 0.0, excess)


def rain_loss_db(d_m, rain_mm_h: float, f_hz: float = 2.4e9):
    """k R^alpha per km, horizontal polarisation, coefficients of ITU-R P.838-2 for 2-30 GHz."""
    if rain_mm_h <= 0:
        return np.zeros_like(np.asarray(d_m, float))
    ghz = np.array([2, 2.5, 4, 10, 12, 20, 30])
    k = np.array([1.543e-4, 2.416e-4, 6.479e-4, 1.006e-2, 1.882e-2, 7.504e-2, 0.1864])
    alpha = np.array([0.9629, 0.9873, 1.1212, 1.2747, 1.2168, 1.0995, 1.0202])
    x = np.log(f_hz / 1e9)
    k_f = np.exp(np.interp(x, np.log(ghz), np.log(k)))
    return k_f * rain_mm_h ** np.interp(x, np.log(ghz), alpha) * np.asarray(d_m, float) / 1000.0


def shadowing_db(rng: np.random.Generator, sigma_db, size=None):
    """Log-normal shadowing: zero-mean Gaussian in dB."""
    return rng.normal(0.0, 1.0, size) * sigma_db


def fading_power(rng: np.random.Generator, k_db: float | None, size=None):
    """Small-scale fading power gain with unit mean. k_db=None is Rayleigh, otherwise Rician."""
    k = 0.0 if k_db is None else 10 ** (k_db / 10)
    s = np.sqrt(1.0 / (2.0 * (k + 1.0)))
    i = rng.normal(np.sqrt(k / (k + 1.0)), s, size)
    q = rng.normal(0.0, s, size)
    return i * i + q * q


@lru_cache(maxsize=32)
def _fading_quantiles(k_db: float | None, n: int = 256) -> np.ndarray:
    p = (np.arange(n) + 0.5) / n
    if k_db is None:
        return -np.log1p(-p)
    k = 10 ** (k_db / 10)
    return ncx2.ppf(p, 2, 2 * k) / (2 * (k + 1))


# ------------------------------------------------------------------ antennas and noise

def antenna_gain_dbi(angle_deg=0.0, pattern: str = "isotropic", peak_dbi: float = 0.0,
                     beamwidth_deg: float = 60.0, sidelobe_db: float = 25.0):
    """Gain at an angle off boresight. directional: parabolic main lobe with a sidelobe floor."""
    angle = np.abs(np.asarray(angle_deg, float))
    if pattern == "isotropic":
        return np.zeros_like(angle) + peak_dbi
    if pattern == "directional":
        return peak_dbi - np.minimum(12.0 * (angle / beamwidth_deg) ** 2, sidelobe_db)
    raise ValueError(f"unknown antenna pattern {pattern!r}")


def noise_dbm(bw_hz, noise_figure_db: float = 7.0):
    return THERMAL_NOISE_DBM_HZ + 10.0 * np.log10(bw_hz) + noise_figure_db


def db_to_mw(dbm):
    return 10.0 ** (np.asarray(dbm, float) / 10.0)


def sinr_db(signal_dbm, noise_floor_dbm, interference_mw=0.0):
    return np.asarray(signal_dbm, float) - 10.0 * np.log10(db_to_mw(noise_floor_dbm) + interference_mw)


def processing_gain_db(spread_bw_hz, info_bw_hz):
    """Spreading gain (direct sequence or averaged over a full hop set) against wideband interference."""
    return 10.0 * np.log10(np.asarray(spread_bw_hz, float) / info_bw_hz)


# ------------------------------------------------------------------ error rates

BITS_PER_SYMBOL = {"bpsk": 1, "qpsk": 2, "qam16": 4, "qam64": 6, "dbpsk": 1}


def _q(x):
    return 0.5 * erfc(np.asarray(x, float) / np.sqrt(2.0))


def ber(snr_db, modulation: str = "qpsk"):
    """Bit error rate in white noise. snr_db is Es/N0, per symbol. QAM: Gray, nearest neighbours."""
    g = 10.0 ** (np.asarray(snr_db, float) / 10.0)
    if modulation == "bpsk":
        return _q(np.sqrt(2.0 * g))
    if modulation == "qpsk":
        return _q(np.sqrt(g))
    if modulation == "dbpsk":
        return 0.5 * np.exp(-g)
    if modulation in ("qam16", "qam64"):
        m = 2 ** BITS_PER_SYMBOL[modulation]
        return 4.0 / np.log2(m) * (1.0 - 1.0 / np.sqrt(m)) * _q(np.sqrt(3.0 * g / (m - 1.0)))
    raise ValueError(f"unknown modulation {modulation!r}")


def per(ber, nbytes: int, coding_gain_db: float = 0.0):
    """Packet error rate with independent bit errors.

    The coding gain shifts the equivalent Gaussian SNR: Q(x) becomes Q(x * 10^(G/20)).
    """
    p = np.clip(np.asarray(ber, float), 0.0, 0.5)
    if coding_gain_db:
        p = 0.5 * erfc(erfcinv(2.0 * p) * 10.0 ** (coding_gain_db / 20.0))
    return -np.expm1(8.0 * nbytes * np.log1p(-p))


_SNR_GRID_DB = np.arange(-30.0, 70.01, 0.25)


@lru_cache(maxsize=4096)
def _faded_per_table(k_db, nbytes: int, modulation: str, coding_gain_db: float) -> np.ndarray:
    snr = _SNR_GRID_DB[:, None] + 10.0 * np.log10(_fading_quantiles(k_db))
    return per(ber(snr, modulation), nbytes, coding_gain_db).mean(axis=1)


def faded_per(mean_snr_db, nbytes: int, k_db: float | None, modulation: str = "qpsk",
              coding_gain_db: float = 0.0):
    """PER averaged over block fading (constant within a packet, independent between packets)."""
    table = _faded_per_table(k_db, int(nbytes), modulation, coding_gain_db)
    return np.interp(mean_snr_db, _SNR_GRID_DB, table)


def despread_gain_db(rate_bps, params: RadioParams = RadioParams()):
    """From SNR in the channel bandwidth to Es/N0: channel_bw / symbol rate."""
    return processing_gain_db(params.channel_bw_hz, np.asarray(rate_bps) / BITS_PER_SYMBOL[params.modulation])


def link_range_m(tx_dbm: float, rate_bps: float, nbytes: int = 1024, target_per: float = 0.1,
                 margin_db: float = 0.0, los: bool = True, params: RadioParams = RadioParams()) -> float:
    """Distance at which the fading-averaged PER reaches target_per, clear channel and median shadowing."""
    k_db = params.rician_k_los_db if los else None
    table = _faded_per_table(k_db, nbytes, params.modulation, params.coding_gain_db)
    need = np.interp(-target_per, -table, _SNR_GRID_DB) - despread_gain_db(rate_bps, params)
    budget = (tx_dbm + 2 * params.antenna_gain_dbi - params.misc_loss_db - margin_db
              - noise_dbm(params.channel_bw_hz, params.noise_figure_db) - need)
    d = np.geomspace(1.0, 1e5, 20001)
    at = np.column_stack([d, np.zeros_like(d), np.full_like(d, 30.0)])
    ok = path_loss_db(np.array([0.0, 0.0, 30.0]), at, los, params) <= budget
    return float(d[ok][-1]) if ok.any() else 0.0


# ------------------------------------------------------------------ queues

def mg1_wait(arrival_hz, mean_service_s, mean_sq_service_s2):
    """Pollaczek-Khinchine mean wait before service. Infinite at or above full load."""
    rho = np.asarray(arrival_hz, float) * mean_service_s
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(rho < 1.0, arrival_hz * mean_sq_service_s2 / (2.0 * (1.0 - rho)), np.inf)


def mm1_wait(arrival_hz, service_s):
    return mg1_wait(arrival_hz, service_s, 2.0 * np.square(service_s))


def md1_wait(arrival_hz, service_s):
    return mg1_wait(arrival_hz, service_s, np.square(service_s))


class TdmaQueue:
    """Demand-assigned TDMA uplink shared by all stations.

    A message waits for its station's request slot (uniform within a frame), then behind the other
    stations' traffic (M/G/1 at this step's load). It occupies whole slots. Full steps refuse messages.
    """

    def __init__(self, rate_bps: float, slot_s: float = 0.01, slots_per_frame: int = 10, dt_s: float = 1.0):
        self.rate_bps, self.slot_s, self.frame_s = rate_bps, slot_s, slot_s * slots_per_frame
        self.begin_step(dt_s)

    def begin_step(self, dt_s: float) -> None:
        self.dt_s = dt_s
        self._air: dict[int, list[float]] = {}   # station -> [sum of airtime, sum of squares]

    @property
    def airtime_s(self) -> float:
        return sum(a for a, _ in self._air.values())

    def submit(self, station: int, nbytes: int, phase: float) -> tuple[float, float] | None:
        """(wait_s, airtime_s), or None if the step has no room. phase in [0, 1) is the arrival in the frame."""
        air = float(np.ceil(8 * nbytes / (self.rate_bps * self.slot_s) - 1e-9)) * self.slot_s
        if self.airtime_s + air > self.dt_s + 1e-12:
            return None
        rho = sum(a for s, (a, _) in self._air.items() if s != station) / self.dt_s
        square = sum(q for s, (_, q) in self._air.items() if s != station) / self.dt_s
        wait = phase * self.frame_s + square / (2.0 * max(1.0 - rho, 0.02))
        entry = self._air.setdefault(station, [0.0, 0.0])
        entry[0] += air
        entry[1] += air * air
        return wait, air
