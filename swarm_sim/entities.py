"""Shared data types: drones, swarm, per-step record, seeded random streams.

All physical constants are modelling assumptions, not measurements.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

import numpy as np


class DroneClass(str, Enum):
    SCOUT = "scout"      # camera + low-power radio + tiny MCU
    WORKER = "worker"    # camera + mesh radio + modest SoC
    GATEWAY = "gateway"  # mesh radio + high-latency backhaul terminal


@dataclass(frozen=True)
class DroneSpec:
    flops_per_s: float
    battery_j: float
    comm_range_m: float
    sensor_range_m: float
    j_per_flop: float
    tx_j_per_byte: float
    rx_j_per_byte: float
    tx_power_dbm: float
    bandwidth_bps: float
    has_camera: bool
    has_backhaul: bool


SPECS = {
    DroneClass.SCOUT: DroneSpec(5e7, 2e4, 120.0, 80.0, 2e-9, 2e-6, 1e-6, 10.0, 250e3, True, False),
    DroneClass.WORKER: DroneSpec(1e9, 8e4, 180.0, 100.0, 5e-10, 1e-6, 5e-7, 20.0, 2e6, True, False),
    DroneClass.GATEWAY: DroneSpec(5e8, 1.2e5, 200.0, 0.0, 8e-10, 1e-6, 5e-7, 23.0, 2e6, False, True),
}


@dataclass
class Drone:
    id: int
    cls: DroneClass
    pos: np.ndarray          # shape (2,), metres
    vel: np.ndarray          # shape (2,), m/s
    energy_j: float
    flops_per_s: float
    alive: bool = True

    @property
    def spec(self) -> DroneSpec:
        return SPECS[self.cls]

    def consume(self, joules: float) -> bool:
        """Draw energy. Disables the drone and returns False if the battery runs out."""
        if not self.alive:
            return False
        if joules >= self.energy_j:
            self.energy_j = 0.0
            self.alive = False
            return False
        self.energy_j -= joules
        return True


class Swarm:
    def __init__(self, drones: list[Drone], area_m: float):
        self.drones = drones          # drones[i].id == i
        self.area_m = area_m

    def __len__(self) -> int:
        return len(self.drones)

    def __getitem__(self, i: int) -> Drone:
        return self.drones[i]

    def alive(self, cls: DroneClass | None = None) -> list[Drone]:
        return [d for d in self.drones if d.alive and (cls is None or d.cls == cls)]

    def alive_fraction(self) -> float:
        return len(self.alive()) / len(self.drones)

    def fail(self, ids: Iterable[int]) -> None:
        for i in ids:
            self.drones[i].alive = False

    def step(self, dt: float) -> None:
        """Move alive drones, bouncing off the area boundary."""
        for d in self.alive():
            d.pos = d.pos + d.vel * dt
            for k in range(2):
                if d.pos[k] < 0 or d.pos[k] > self.area_m:
                    d.vel[k] = -d.vel[k]
                    d.pos[k] = float(np.clip(d.pos[k], 0, self.area_m))


def make_swarm(n: int, rng: np.random.Generator, class_mix=(0.5, 0.4, 0.1),
               compute_scale: tuple[float, float] = (1.0, 1.0), speed_mps: float = 3.0) -> Swarm:
    """class_mix is (scout, worker, gateway). Area grows with n to keep density constant."""
    area = 100.0 * float(np.sqrt(n))
    n_gate = max(1, round(n * class_mix[2]))
    n_work = max(1, round(n * class_mix[1]))
    classes = [DroneClass.GATEWAY] * n_gate + [DroneClass.WORKER] * n_work
    classes += [DroneClass.SCOUT] * (n - len(classes))
    rng.shuffle(classes)
    drones = []
    for i, c in enumerate(classes):
        c = DroneClass(c)
        angle = rng.uniform(0, 2 * np.pi)
        drones.append(Drone(
            id=i, cls=c, pos=rng.uniform(0, area, 2),
            vel=speed_mps * np.array([np.cos(angle), np.sin(angle)]),
            energy_j=SPECS[c].battery_j,
            flops_per_s=SPECS[c].flops_per_s * rng.uniform(*compute_scale),
        ))
    return Swarm(drones, area)


@dataclass
class StepRecord:
    """What one mechanism reports for one time step. NaN means 'not available'."""
    t: float
    mechanism: str
    success: bool
    latency_s: float = float("nan")
    energy_j: float = 0.0
    bytes: int = 0
    accuracy: float = float("nan")
    false_positive_rate: float = float("nan")
    participating: int = 0
    baseline_accuracy: float = float("nan")   # centralized / single-model reference
    recovery_time_s: float = float("nan")     # set only on the step a chain is rebuilt


def rng_streams(seed: int) -> dict[str, np.random.Generator]:
    """Independent generators, so changing one subsystem's draws does not shift the others."""
    names = ("swarm", "comm", "ai", "scenario")
    children = np.random.SeedSequence(seed).spawn(len(names))
    return {n: np.random.default_rng(s) for n, s in zip(names, children)}
