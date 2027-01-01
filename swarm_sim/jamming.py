"""Textbook interference abstraction: log-distance path loss, SINR, logistic packet loss.

Models no waveform, protocol or real equipment. All constants are modelling assumptions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

PATH_LOSS_REF_DB = 40.0       # loss at 1 m
PATH_LOSS_EXPONENT = 2.7
NOISE_DENSITY_DBM_HZ = -174.0
NOISE_FIGURE_DB = 10.0
SINR_MID_DB = 6.0             # SINR giving 50% packet loss
SINR_SLOPE_DB = 2.0
NARROW_FRACTION = 0.1         # spot/sweep width as a fraction of bandwidth_hz
BACKHAUL_SNR_DB = 20.0        # unjammed backhaul margin
BACKHAUL_GAIN_DB = 30.0       # processing gain against interference
MODES = ("off", "barrage", "spot", "sweep")


def _path_loss_db(a, b) -> float:
    d = max(float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float))), 1.0)
    return PATH_LOSS_REF_DB + 10.0 * PATH_LOSS_EXPONENT * float(np.log10(d))


def _noise_dbm(bw_hz: float) -> float:
    return NOISE_DENSITY_DBM_HZ + 10.0 * float(np.log10(bw_hz)) + NOISE_FIGURE_DB


def _sinr_db(signal_dbm: float, noise_dbm: float, interference_dbm: float) -> float:
    total_mw = 10 ** (noise_dbm / 10) + 10 ** (interference_dbm / 10)  # -inf dBm -> 0 mW
    return signal_dbm - 10.0 * float(np.log10(total_mw))


def _loss(sinr_db: float) -> float:
    return float(expit((SINR_MID_DB - sinr_db) / SINR_SLOPE_DB))


@dataclass
class Interferer:
    """Abstract interference source.

    barrage: flat over bandwidth_hz. spot: same power in a narrow band at center_hz.
    sweep: that narrow band moving low to high across bandwidth_hz every sweep_period_s.
    """
    pos: np.ndarray
    power_dbm: float
    center_hz: float = 2.4e9
    bandwidth_hz: float = 20e6
    mode: str = "barrage"
    sweep_period_s: float = 10.0

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.bandwidth_hz <= 0 or self.sweep_period_s <= 0:
            raise ValueError("bandwidth_hz and sweep_period_s must be positive")

    def _band(self, t: float) -> tuple[float, float]:
        """(center, width) occupied at time t."""
        if self.mode == "barrage":
            return self.center_hz, self.bandwidth_hz
        width = self.bandwidth_hz * NARROW_FRACTION
        if self.mode == "spot":
            return self.center_hz, width
        phase = (t / self.sweep_period_s) % 1.0
        return self.center_hz + (phase - 0.5) * (self.bandwidth_hz - width), width

    def overlap(self, link_center_hz: float, link_bw_hz: float, t: float) -> float:
        """Fraction of the link band that is covered."""
        if self.mode == "off":
            return 0.0
        center, width = self._band(t)
        common = (min(center + width / 2, link_center_hz + link_bw_hz / 2)
                  - max(center - width / 2, link_center_hz - link_bw_hz / 2))
        return float(np.clip(common / link_bw_hz, 0.0, 1.0))

    def interference_dbm(self, rx_pos, link_center_hz: float, link_bw_hz: float, t: float) -> float:
        frac = self.overlap(link_center_hz, link_bw_hz, t)
        if frac <= 0.0:
            return float("-inf")
        # share of the emitted power that falls inside the link band
        share = frac * link_bw_hz / self._band(t)[1]
        return self.power_dbm + 10.0 * float(np.log10(share)) - _path_loss_db(self.pos, rx_pos)


def link_quality(tx_pos, rx_pos, tx_power_dbm: float, t: float = 0.0, jammer: Interferer | None = None,
                 center_hz: float = 2.4e9, bw_hz: float = 2e6) -> tuple[float, float]:
    """Return (sinr_db, packet_loss) at the receiver."""
    interference = (float("-inf") if jammer is None
                    else jammer.interference_dbm(rx_pos, center_hz, bw_hz, t))
    sinr = _sinr_db(tx_power_dbm - _path_loss_db(tx_pos, rx_pos), _noise_dbm(bw_hz), interference)
    return sinr, _loss(sinr)


def backhaul_loss(gateway_pos, t: float = 0.0, jammer: Interferer | None = None) -> float:
    """Packet loss of the gateway backhaul: fixed signal margin, interference cut by processing gain."""
    center_hz, bw_hz = 2.4e9, 2e6
    noise = _noise_dbm(bw_hz)
    interference = float("-inf")
    if jammer is not None:
        interference = jammer.interference_dbm(gateway_pos, center_hz, bw_hz, t) - BACKHAUL_GAIN_DB
    return _loss(_sinr_db(noise + BACKHAUL_SNR_DB, noise, interference))


# ------------------------------------------------------------------ high fidelity
# Used only by comm.HighFidelityMesh. Everything above is the low-fidelity model and is unchanged.

def spectral_overlap(jammer: Interferer, link_center_hz: float, link_bw_hz: float, t: float,
                     filter_order: int | None = None) -> float:
    """Share of the emitted power that passes the receiver filter: integral of S_j(f)|H(f)|^2 df.

    The source spectrum is flat over its current band. filter_order=None is an ideal filter,
    otherwise a Butterworth response of that order, which lets adjacent-channel power through.
    """
    if jammer.mode == "off":
        return 0.0
    center, width = jammer._band(t)
    if filter_order is None:
        return jammer.overlap(link_center_hz, link_bw_hz, t) * link_bw_hz / width
    f = np.linspace(center - width / 2, center + width / 2, 2001)
    response = 1.0 / (1.0 + (2.0 * (f - link_center_hz) / link_bw_hz) ** (2 * filter_order))
    return float(np.mean((response[1:] + response[:-1]) / 2))


def hit_profile(jammer: Interferer | None, centers_hz, link_bw_hz: float, t: float,
                window_s: float = 0.0, samples: int = 32) -> tuple[float, float]:
    """(fraction of channel-time hit, mean power share while hit) for packets hopping over centers_hz.

    Partial-band and swept interference hit some packets hard and miss the rest, so averaging
    the power over all packets would be wrong. The window is sampled at its sub-interval midpoints.
    """
    if jammer is None or jammer.mode == "off":
        return 0.0, 0.0
    times = [t]
    if jammer.mode == "sweep" and window_s > 0:
        times = t + (np.arange(samples) + 0.5) / samples * window_s
    shares = np.array([spectral_overlap(jammer, c, link_bw_hz, s) for s in times for c in centers_hz])
    hit = shares > 0
    return (float(hit.mean()), float(shares[hit].mean())) if hit.any() else (0.0, 0.0)


def jam_to_signal_db(jam_dbm, signal_dbm, jam_path_db, signal_path_db, share=1.0,
                     rx_gain_to_jam_db=0.0, rx_gain_to_signal_db=0.0):
    """J/S at the receiver input from both link budgets. Powers are EIRP; share is the spectral overlap."""
    with np.errstate(divide="ignore"):
        in_band = 10.0 * np.log10(share)
    return ((np.asarray(jam_dbm, float) - jam_path_db + rx_gain_to_jam_db + in_band)
            - (np.asarray(signal_dbm, float) - signal_path_db + rx_gain_to_signal_db))


@dataclass
class NavigationOffset:
    """Abstract navigation error: a drifting position and clock offset inside a radius.

    Only the resulting error is modelled. Nothing about how such an error is caused is represented.
    """
    center: np.ndarray               # (2,) m
    radius_m: float = 300.0          # assumption, 50-1000 m
    start_s: float = 0.0
    drift_mps: float = 1.0           # assumption, 0.1-5 m/s
    max_offset_m: float = 50.0       # assumption, 5-200 m
    heading_rad: float = 0.0
    clock_drift_s_per_s: float = 1e-8

    def offset(self, pos, t: float) -> tuple[np.ndarray, np.ndarray]:
        """(position offset (M, 2) in m, clock offset (M,) in s) for positions (M, 2)."""
        pos = np.atleast_2d(np.asarray(pos, float))[:, :2]
        inside = np.linalg.norm(pos - np.asarray(self.center, float), axis=1) <= self.radius_m
        elapsed = max(0.0, t - self.start_s)
        size = min(self.drift_mps * elapsed, self.max_offset_m)
        heading = np.array([np.cos(self.heading_rad), np.sin(self.heading_rad)])
        return inside[:, None] * size * heading, inside * self.clock_drift_s_per_s * elapsed
