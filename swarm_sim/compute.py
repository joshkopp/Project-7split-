"""Onboard compute: roofline latency, DVFS, first-order thermal throttling.

Deterministic (no random draws). Parameters live in config/hardware.json.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

CONFIG = Path(__file__).resolve().parent.parent / "config" / "hardware.json"
DEFAULT_BYTES_PER_FLOP = 0.5   # memory traffic if the caller gives none, 0.05-4


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    clock_mhz: float
    peak_tops: float            # 1e12 FLOP/s at full clock
    efficiency_frac: float      # achievable fraction of peak
    mem_bandwidth_gb_s: float
    idle_w: float
    active_w: float             # board power, core fully busy at full clock
    dram_pj_per_byte: float
    dvfs_levels_frac: tuple
    v_min_frac: float           # voltage at zero clock, relative to full
    r_th_c_per_w: float
    c_th_j_per_c: float
    throttle_c: float
    resume_c: float
    throttle_clock_frac: float


def load_profile(name: str) -> HardwareProfile:
    data = json.loads(CONFIG.read_text())
    if name.startswith("_") or name not in data:
        known = [k for k in data if not k.startswith("_")]
        raise ValueError(f"unknown hardware profile {name!r}, expected one of {known}")
    values = {f.name: data[name][f.name] for f in fields(HardwareProfile) if f.name != "name"}
    values["dvfs_levels_frac"] = tuple(values["dvfs_levels_frac"])
    return HardwareProfile(name=name, **values)


class ComputeModel:
    def __init__(self, profile_names: list[str], ambient_c: float):
        self.profiles = [load_profile(n) for n in profile_names]
        self.speed_frac = np.ones(len(profile_names))
        n = len(self.profiles)
        self.ambient_c = float(ambient_c)
        self.temperature_c = np.full(n, self.ambient_c)
        self.throttled = np.zeros(n, bool)
        self.dvfs_frac = np.ones(n)
        get = lambda a: np.array([getattr(p, a) for p in self.profiles], float)
        self.idle_power_w = get("idle_w")
        self._r, self._c = get("r_th_c_per_w"), get("c_th_j_per_c")
        self._hot, self._cool = get("throttle_c"), get("resume_c")
        self._busy_s = np.zeros(n)     # queued work not yet turned into heat
        self._heat_j = np.zeros(n)

    def set_speed(self, frac) -> None:
        """Per-drone speed multiplier (unit-to-unit compute spread)."""
        self.speed_frac = np.asarray(frac, float)

    def set_dvfs(self, drone_id: int, level_frac: float) -> None:
        """Request a clock level; snapped to the nearest one the profile offers."""
        levels = self.profiles[drone_id].dvfs_levels_frac
        self.dvfs_frac[drone_id] = min(levels, key=lambda v: abs(v - level_frac))

    def clock_frac(self, drone_id: int) -> float:
        f = float(self.dvfs_frac[drone_id])
        if self.throttled[drone_id]:
            f = min(f, self.profiles[drone_id].throttle_clock_frac)
        return f

    def seconds(self, drone_id: int, flops: float) -> float:
        """Time a job would take now, without running or billing it."""
        p = self.profiles[drone_id]
        speed = self.speed_frac[drone_id]
        core_s = flops / (p.peak_tops * 1e12 * p.efficiency_frac * self.clock_frac(drone_id) * speed)
        return float(max(core_s, DEFAULT_BYTES_PER_FLOP * flops / (p.mem_bandwidth_gb_s * 1e9 * speed)))

    def run(self, drone_id: int, flops: float, bytes_accessed: float | None = None
            ) -> tuple[float, float]:
        """(seconds, joules above idle). Idle power is billed separately."""
        p = self.profiles[drone_id]
        if bytes_accessed is None:
            bytes_accessed = DEFAULT_BYTES_PER_FLOP * flops
        f = self.clock_frac(drone_id)
        core_s = flops / (p.peak_tops * 1e12 * p.efficiency_frac * f * self.speed_frac[drone_id])
        mem_s = bytes_accessed / (p.mem_bandwidth_gb_s * 1e9 * self.speed_frac[drone_id])
        seconds = max(core_s, mem_s)
        volt = p.v_min_frac + (1 - p.v_min_frac) * f
        dynamic_w = (p.active_w - p.idle_w) * f * volt ** 2   # P ~ f V^2
        joules = dynamic_w * core_s + p.dram_pj_per_byte * 1e-12 * bytes_accessed
        self._busy_s[drone_id] += seconds
        self._heat_j[drone_id] += joules
        return float(seconds), float(joules)

    def step(self, dt_s: float) -> None:
        """Advance temperatures. Work longer than dt_s heats over later steps."""
        if dt_s <= 0:
            return
        share = np.minimum(1.0, dt_s / np.maximum(self._busy_s, 1e-12))
        heat = self._heat_j * share
        self._heat_j -= heat
        self._busy_s = np.maximum(self._busy_s - dt_s, 0.0)
        target = self.ambient_c + (self.idle_power_w + heat / dt_s) * self._r
        self.temperature_c = target + (self.temperature_c - target) * np.exp(-dt_s / (self._r * self._c))
        self.throttled = np.where(self.throttled, self.temperature_c > self._cool,
                                  self.temperature_c >= self._hot)
