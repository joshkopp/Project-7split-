"""LiPo pack model: open-circuit voltage curve, internal resistance, temperature, cutoff.

Generic hobby-class packs, not a specific product. See notes/hifi_flight.md.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

# Per class. mass_kg is part of the airframe mass in physics.py, not extra.
CLASS_DEFAULTS: dict[str, dict[str, float]] = {
    # cells in series; capacity; resistance per cell at 25 C (includes wiring); pack mass
    "scout": {"cells": 3, "capacity_mah": 2200.0, "r_cell_mohm": 9.0, "mass_kg": 0.16},
    "worker": {"cells": 4, "capacity_mah": 5200.0, "r_cell_mohm": 4.0, "mass_kg": 0.45},
    "gateway": {"cells": 6, "capacity_mah": 6000.0, "r_cell_mohm": 3.5, "mass_kg": 0.75},
}
COMMON_DEFAULTS: dict[str, float] = {
    "cutoff_v_per_cell": 3.3,          # loaded voltage that ends the flight; 3.0..3.5
    "r_temp_coeff_k": 2500.0,          # Arrhenius constant: resistance about doubles at 0 C; 1500..4000
    "r_low_soc_gain": 1.0,             # extra resistance factor at empty; 0.5..3
    "r_low_soc_scale": 0.06,           # SoC scale over which that rise fades; 0.03..0.15
    "capacity_loss_per_c": 0.006,      # usable capacity lost per degree below 25 C; 0.003..0.01
    "specific_heat_j_kg_k": 1000.0,    # 800..1200
    "cooling_w_k": 0.5,                # pack surface to air; 0.1..2
}
# Resting voltage of one cell against state of charge. Steep below 10% (the end-of-life knee).
_SOC = np.array([0, .05, .10, .15, .20, .30, .40, .50, .60, .70, .80, .90, 1.0])
_OCV = np.array([3.27, 3.61, 3.69, 3.71, 3.73, 3.77, 3.80, 3.84, 3.87, 3.95, 4.02, 4.11, 4.20])
_FINE_SOC = np.linspace(0, 1, 501)
_FINE_OCV = PchipInterpolator(_SOC, _OCV)(_FINE_SOC)    # smooth and monotone
_MAX_SUBSTEP_S = 2.0


def ocv_v(soc: np.ndarray) -> np.ndarray:
    """Resting voltage of one cell."""
    return np.interp(soc, _FINE_SOC, _FINE_OCV)


def class_values(classes: list[str], table: dict, params: dict | None) -> dict[str, np.ndarray]:
    """Per-drone parameter arrays. `params` holds {name: value} and/or {class: {name: value}}."""
    params = dict(params or {})
    names = set(next(iter(table.values())))
    per_class = {c: params.pop(c) for c in list(params) if c in table}
    unknown = (set(params) | {k for d in per_class.values() for k in d}) - names
    if unknown:
        raise ValueError(f"unknown parameters: {sorted(unknown)}; known: {sorted(names)}")
    merged = {c: {**table[c], **params, **per_class.get(c, {})} for c in table}
    return {k: np.array([merged[getattr(c, "value", c)][k] for c in classes], dtype=float) for k in names}


class BatteryPack:
    """Array state for n packs, full at the start and at ambient temperature."""

    def __init__(self, classes: list[str], temperature_c: float, params: dict | None = None):
        table = {c: {**COMMON_DEFAULTS, **v} for c, v in CLASS_DEFAULTS.items()}
        self._p = class_values(classes, table, params)
        n = len(classes)
        self.soc = np.ones(n)
        self.temperature_c = np.full(n, float(temperature_c))     # pack temperature
        self.depleted = np.zeros(n, dtype=bool)                   # latched
        self.current_a = np.zeros(n)
        self.delivered_j = np.zeros(n)                            # electrical energy supplied
        self.heat_j = np.zeros(n)                                 # lost in internal resistance
        self.voltage_v = self._p["cells"] * ocv_v(self.soc)       # at the terminals, under the last load

    @property
    def nominal_energy_wh(self) -> np.ndarray:
        return self._p["cells"] * 3.7 * self._p["capacity_mah"] / 1000.0

    def resistance_ohm(self) -> np.ndarray:
        """Pack resistance: rises in the cold and near empty."""
        p = self._p
        cold = np.exp(p["r_temp_coeff_k"] * (1 / (self.temperature_c + 273.15) - 1 / 298.15))
        low = 1 + p["r_low_soc_gain"] * np.exp(-self.soc / p["r_low_soc_scale"])
        return p["cells"] * p["r_cell_mohm"] * 1e-3 * cold * low

    def draw(self, power_w: np.ndarray, dt_s: float, temperature_c: float) -> None:
        """Supply `power_w` at the terminals for `dt_s`. Depleted packs supply nothing."""
        power = np.broadcast_to(np.asarray(power_w, dtype=float), self.soc.shape)
        if not np.isfinite(power).all() or (power < 0).any():
            raise ValueError("power_w must be finite and non-negative")
        if dt_s <= 0:
            return
        steps = int(np.ceil(dt_s / _MAX_SUBSTEP_S))
        for _ in range(steps):
            self._substep(np.where(self.depleted, 0.0, power), dt_s / steps, temperature_c)

    def _substep(self, power: np.ndarray, h: float, ambient_c: float) -> None:
        p = self._p
        emf = p["cells"] * ocv_v(self.soc)
        r = self.resistance_ohm()
        # Solve P = (emf - I r) I. Beyond the maximum-power point the pack cannot supply the load.
        disc = emf**2 - 4 * r * power
        current = (emf - np.sqrt(np.maximum(disc, 0.0))) / (2 * r)
        usable_mah = p["capacity_mah"] * np.clip(
            1 - p["capacity_loss_per_c"] * (25.0 - self.temperature_c), 0.5, 1.0)
        full_charge_c = usable_mah * 3.6
        current = np.minimum(current, self.soc * full_charge_c / h)     # cannot drain below empty
        volts = emf - current * r
        self.soc = np.clip(self.soc - current * h / full_charge_c, 0.0, 1.0)
        self.current_a, self.voltage_v = current, volts
        heat_w = current**2 * r
        self.delivered_j += volts * current * h
        self.heat_j += heat_w * h
        # Exact step of C dT/dt = heat - G (T - ambient)
        target = ambient_c + heat_w / p["cooling_w_k"]
        decay = np.exp(-h * p["cooling_w_k"] / (p["mass_kg"] * p["specific_heat_j_kg_k"]))
        self.temperature_c = target + (self.temperature_c - target) * decay
        under_load = power > 0
        self.depleted |= (self.soc <= 1e-9) | (disc < 0) | (
            under_load & (volts <= p["cutoff_v_per_cell"] * p["cells"]))
