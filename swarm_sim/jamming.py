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
