"""High-fidelity run loop: flight, battery, radio, sensing and compute around the same AI layer.

Each step: weather -> flight -> link rebuild -> sensing noise -> AI step -> heat and battery.
Synthetic data only; no weapons, targeting or real drone interfaces.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .entities import DroneClass, Swarm, make_swarm, rng_streams

HIFI_DT_S = 5.0                 # 1 s is too short for the AI traffic on a shared channel
DEFAULT_PRESET = "clear"
PROFILE_BY_CLASS = {"scout": "mcu", "worker": "embedded_soc", "gateway": "embedded_soc"}
AVIONICS_W = {"scout": 2.0, "worker": 5.0, "gateway": 8.0}     # modelling assumption, 1-15 W
NOMINAL_CONTRAST = 0.5
SPLIT_WORK_CAP = 0.7     # each drone may hold at most this share of a frame (modelling assumption)
_CONFIG = Path(__file__).resolve().parents[1] / "config" / "environment.json"


def load_preset(name: str) -> dict:
    presets = json.loads(_CONFIG.read_text())["presets"]
    if name not in presets:
        raise ValueError(f"unknown preset {name!r}; choose from {sorted(presets)}")
    return presets[name]


class HifiWorld:
    """Physical state around one swarm."""

    def __init__(self, swarm: Swarm, seed: int, preset: str, hardware: str | None):
        from .battery import BatteryPack
        from .compute import ComputeModel
        from .environment import Environment
        from .physics import FlightModel
        from .sensing import CameraModel

        env_rng, flight_rng = (np.random.default_rng(s)
                               for s in np.random.SeedSequence([seed, 7]).spawn(2))
        self.swarm = swarm
        self.classes = [d.cls.value for d in swarm.drones]
        self.env = Environment(swarm.area_m, env_rng, load_preset(preset))
        self.flight = FlightModel(self.classes, np.array([d.pos for d in swarm.drones]), self.env, flight_rng)
        self.battery = BatteryPack(self.classes, self.env.temperature_c)
        self.compute = ComputeModel([hardware or PROFILE_BY_CLASS[c] for c in self.classes],
                                    self.env.temperature_c)
        self.camera = CameraModel()
        self.avionics_w = np.array([AVIONICS_W[c] for c in self.classes])
        self._energy_seen = np.array([d.energy_j for d in swarm.drones])
        self._sync_drones()

    def _sync_drones(self) -> None:
        for d in self.swarm.drones:
            p = self.flight.pos[d.id]
            d.pos, d.alt_m = p[:2].copy(), float(p[2])
            d.vel = self.flight.vel[d.id, :2].copy()
            d.flops_per_s = self._flops_per_s(d.id)

    def _flops_per_s(self, i: int) -> float:
        p = self.compute.profiles[i]
        return (p.peak_tops * 1e12 * p.efficiency_frac * self.compute.clock_frac(i)
                * self.compute.speed_frac[i])

    def alive_mask(self) -> np.ndarray:
        return np.array([d.alive for d in self.swarm.drones])

    def advance(self, dt_s: float) -> None:
        self.env.step(dt_s)
        self.flight.step(dt_s, self.alive_mask())
        self._sync_drones()

    def visible(self, camera_ids: list[int], spot_xy: np.ndarray) -> np.ndarray:
        """Which cameras have terrain line of sight to a ground spot."""
        spot = np.repeat(spot_xy[None], len(camera_ids), axis=0)
        ground = np.c_[spot, self.env.terrain_height(spot) + 1.0]
        return np.asarray(self.env.line_of_sight(self.flight.pos[camera_ids], ground), bool)

    def sensing(self) -> dict:
        """Camera conditions at the swarm's typical slant range."""
        cams = [d for d in self.swarm.alive() if d.spec.has_camera]
        if not cams:
            return {"noise_std_used": np.nan, "detect_range_m": np.nan, "range_m": np.nan}
        ids = [d.id for d in cams]
        agl = self.flight.pos[ids, 2] - self.env.terrain_height(self.flight.pos[ids, :2])
        ground = np.array([d.spec.sensor_range_m / 2 for d in cams])
        range_m = float(np.mean(np.hypot(np.maximum(agl, 1.0), ground)))
        conditions = dict(contrast=NOMINAL_CONTRAST, illuminance_lux=self.env.illuminance_lux(),
                          visibility_m=self.env.visibility_m, rain_mm_h=self.env.rain_mm_h,
                          omega_rad_s=float(np.mean(np.linalg.norm(self.flight.omega[ids], axis=1))))
        curve = self.camera.detection_curve(np.linspace(5, 500, 100), **conditions)
        return {"noise_std_used": float(self.camera.noise_std(range_m, **conditions)),
                "detect_range_m": float(curve["detect_range_m"]), "range_m": range_m,
                "detect_p_at_range": float(self.camera.detection_probability(range_m, **conditions))}

    def settle(self, dt_s: float) -> None:
        """Bill heat and battery for the step just run; disable drones with flat batteries."""
        energy = np.array([d.energy_j for d in self.swarm.drones])
        work_j = np.maximum(self._energy_seen - energy, 0.0)      # compute + radio this step
        self._energy_seen = energy
        alive = self.alive_mask()
        power = (np.where(alive, self.flight.propulsion_power_w + self.avionics_w
                          + self.compute.idle_power_w, 0.0) + work_j / dt_s)
        self.battery.draw(power, dt_s, self.env.temperature_c)
        self.compute.step(dt_s)
        self.swarm.fail(int(i) for i in np.nonzero(self.battery.depleted & alive)[0])

    def row(self, network, mech, sense: dict) -> dict:
        alive = self.alive_mask()
        snr, per = network.link_snr_db(), network.per_values()
        soc = self.battery.soc[alive]
        power = self.flight.power_breakdown()
        parts = mech.breakdown

        def stat(a, f):
            a = np.asarray(a, float)
            a = a[np.isfinite(a)]
            return float(f(a)) if a.size else float("nan")

        return {
            "snr_db_mean": stat(snr, np.mean), "snr_db_p10": stat(snr, lambda a: np.percentile(a, 10)),
            "per_mean": stat(per, np.mean),
            "soc_mean": stat(soc, np.mean), "soc_min": stat(soc, np.min),
            "throttle_fraction": float(self.compute.throttled[alive].mean()) if alive.any() else np.nan,
            "hover_w": power["hover_w"], "transit_w": power["transit_w"],
            "latency_compute_s": parts["compute"], "latency_queue_s": parts["queue"],
            "latency_transmit_s": parts["transmit"],
            "detect_range_m": sense["detect_range_m"], "noise_std_used": sense["noise_std_used"],
        }


def run_hifi(name: str, scenario, mechanism: str, n_drones: int, seed: int, steps: int,
             dt_s: float, overrides: dict, degrade_backhaul, fail_some):
    from . import rf
    from .ai_distributed import SENSOR_NOISE, make_mechanism
    from .comm import HighFidelityMesh
    from .jamming import Interferer
    from .metrics import MetricsLog

    unknown = set(overrides) - {"preset", "jammer_dbm", "hardware", "path_loss_exp"}
    if unknown:
        raise ValueError(f"unknown overrides {sorted(unknown)}")
    rngs = rng_streams(seed)
    swarm = make_swarm(n_drones, rngs["swarm"], class_mix=scenario.class_mix,
                       compute_scale=scenario.compute_scale)
    preset = overrides.get("preset", DEFAULT_PRESET)
    world = HifiWorld(swarm, seed, preset, overrides.get("hardware"))
    if scenario.compute_scale != (1.0, 1.0):    # compute spread on top of the hardware profiles
        world.compute.set_speed(np.random.default_rng([seed, 11]).uniform(*scenario.compute_scale, n_drones))
        world._sync_drones()
    power_dbm = overrides.get("jammer_dbm", scenario.jammer_dbm)
    jammer = None
    if power_dbm is not None:
        jammer = Interferer(pos=np.full(2, swarm.area_m / 2), power_dbm=power_dbm,
                            bandwidth_hz=scenario.jammer_bw_hz, mode=scenario.jammer_mode)
    params = None
    if "path_loss_exp" in overrides:
        params = replace(rf.RadioParams(), exponent_los=overrides["path_loss_exp"])
    network = HighFidelityMesh(swarm, rngs["comm"], env=world.env, jammer=jammer, dt_s=dt_s, params=params)
    if scenario.backhaul_outage or scenario.backhaul_latency_factor != 1.0:
        degrade_backhaul(network, scenario, rngs["scenario"])
    network.update(0.0, dt_s)
    mech = make_mechanism(mechanism, swarm, network, rngs["ai"])
    mech.compute_model = world.compute
    mech.visibility = world.visible
    if mechanism == "split":
        mech.budget_flops = SPLIT_WORK_CAP * sum(mech.unit_flops)
    log = MetricsLog({"scenario": name, "mechanism": mechanism, "n_drones": n_drones, "seed": seed,
                      "steps": steps, "dt": dt_s, "fidelity": "high", "preset": preset})

    t, delivered = 0.0, world.battery.delivered_j.copy()
    for i in range(steps):
        world.advance(dt_s)
        if scenario.fail_fraction and i == steps // 2:
            fail_some(swarm, scenario.fail_fraction, rngs["scenario"])
        network.update(t, dt_s)
        sense = world.sensing()
        # The synthetic patches already contain SENSOR_NOISE; add only what conditions add to it.
        total = sense["noise_std_used"]
        extra = float(np.sqrt(max(total ** 2 - SENSOR_NOISE ** 2, 0.0))) if np.isfinite(total) else 0.0
        if i >= scenario.noise_start * steps:
            extra = float(np.hypot(extra, scenario.noise_std))
        mech.breakdown = {"compute": 0.0, "queue": 0.0, "transmit": 0.0}
        record = mech.step(t, noise_std=extra)
        duration = dt_s
        if np.isfinite(record.latency_s) and record.latency_s > dt_s:
            duration = float(record.latency_s)
            world.advance(duration - dt_s)
        world.settle(duration)
        extra_cols = world.row(network, mech, sense)
        # 4. energy actually taken from the battery packs (includes propulsion)
        used = world.battery.delivered_j - delivered
        for cls in DroneClass:
            mask = np.array([c == cls.value for c in world.classes])
            extra_cols[f"battery_used_{cls.value}_j"] = float(used[mask].mean()) if mask.any() else np.nan
        # 6. connectivity, so latency is never read without it
        extra_cols["usable_links"] = network.graph.number_of_edges()
        extra_cols["largest_component"] = network.largest_component_fraction()
        t += duration
        extra_cols["end_time_s"] = t
        camera = getattr(mech, "_source", -1)
        extra_cols["camera_class"] = world.classes[camera] if camera >= 0 else ""
        extra_cols["solo_latency_s"] = (world.compute.seconds(camera, sum(mech.unit_flops))
                                        if camera >= 0 and mechanism == "split" else np.nan)
        log.add(record, swarm, network, extra=extra_cols)
    return log
