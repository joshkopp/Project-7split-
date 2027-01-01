"""Synthetic environment: terrain, line of sight, wind and weather. See notes/hifi_flight.md.

Nothing here is measured data. Terrain is procedural (or a user-supplied .npy height grid).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

# name: default. Ranges are plausible values, not limits enforced by the code.
DEFAULTS: dict = {
    "wind_mean_mps": 3.0,             # at 10 m above ground; 0..15
    "wind_dir_deg": 30.0,             # direction the air moves TOWARDS, from +x, anticlockwise; 0..360
    "wind_shear_exp": 0.14,           # power-law exponent; 0.10 (water) .. 0.30 (suburb)
    "gust_sigma_mps": 0.8,            # standard deviation of the area-wide gust, horizontal; 0..4
    "gust_vertical_ratio": 0.4,       # vertical / horizontal gust sigma; 0.2..0.6
    "gust_tau_s": 6.0,                # gust correlation time; 2..30
    "turbulence": True,               # add the spatial Dryden turbulence field
    "turbulence_intensity": 0.12,     # turbulence sigma / mean wind; 0.05..0.25
    "turbulence_length_m": 50.0,      # Dryden length scale; 10..500
    "rain_mm_h": 0.0,                 # 0..50
    "visibility_m": 20000.0,          # meteorological visibility; 50 (dense fog) .. 50000
    "temperature_c": 20.0,            # -20..45
    "time_of_day_h": 12.0,            # local solar time; 0..24
    "latitude_deg": 40.0,             # only used for the sun height, at equinox; -65..65
    "cloud_transmission": 1.0,        # fraction of light passing clouds; 0.1 (heavy overcast) .. 1
    "night_ambient_lux": 0.1,         # floor from moon / distant lamps; 0.001..10
    "terrain_relief_m": 25.0,         # highest minus lowest ground point; 0..100
    "terrain_corr_m": 120.0,          # size of hills; 30..500
    "terrain_cell_m": 4.0,            # grid spacing; 1..10
    "building_density_per_km2": 60.0,  # box obstacles; 0..500
    "building_height_m": (8.0, 25.0),  # uniform range
    "building_width_m": (10.0, 30.0),  # uniform range
    "terrain_npy": None,              # path to a square .npy height grid [iy, ix] covering the area
}
_IGNORED_KEYS = {"name", "description"}
_TURBULENCE_MODES = 64                # random Fourier modes; 32..256
_MIN_EDDY_M = 2.0                     # eddies smaller than about one airframe are left out
_MAX_GRID = 1025                      # nodes per side, bounds memory for large areas

# (sun elevation deg, clear-sky horizontal illuminance lux). Rounded textbook-scale values.
_SUN_LUX = np.array([(-90, 1e-3), (-18, 1e-3), (-12, 8e-3), (-6, 3.4), (0, 400), (5, 5e3),
                     (15, 2e4), (30, 5e4), (60, 1e5), (90, 1.2e5)], dtype=float)


class Grid:
    """Square height grid over [0, area]^2 with bilinear lookup. Outside points use the edge value."""

    def __init__(self, z: np.ndarray, area_m: float):
        self.z = np.asarray(z, dtype=float)
        self.n = self.z.shape[0]
        self.cell_m = area_m / (self.n - 1)
        self._flat = self.z.ravel()

    def __call__(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        top = self.n - 1
        gx = np.minimum(np.maximum(x / self.cell_m, 0.0), top)
        gy = np.minimum(np.maximum(y / self.cell_m, 0.0), top)
        ix = np.minimum(gx.astype(np.intp), top - 1)
        iy = np.minimum(gy.astype(np.intp), top - 1)
        fx, fy = gx - ix, gy - iy
        k = iy * self.n + ix
        f = self._flat
        low = f[k] * (1 - fx) + f[k + 1] * fx
        high = f[k + self.n] * (1 - fx) + f[k + self.n + 1] * fx
        return low * (1 - fy) + high * fy

    def nearest(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        top = self.n - 1
        ix = np.clip(np.rint(x / self.cell_m), 0, top).astype(np.intp)
        iy = np.clip(np.rint(y / self.cell_m), 0, top).astype(np.intp)
        return self._flat[iy * self.n + ix]


class Environment:
    """Call `step(dt_s)` once per simulation step, then read wind, terrain and weather."""

    def __init__(self, area_m: float, rng: np.random.Generator, preset: dict | None = None):
        preset = {k: v for k, v in (preset or {}).items()
                  if k not in _IGNORED_KEYS and not k.startswith("_")}
        unknown = set(preset) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown environment keys: {sorted(unknown)}; known: {sorted(DEFAULTS)}")
        self.params = p = {**DEFAULTS, **preset}
        self.area_m = float(area_m)
        self.rain_mm_h = float(p["rain_mm_h"])
        self.visibility_m = float(p["visibility_m"])
        self.temperature_c = float(p["temperature_c"])
        self.time_of_day_h = float(p["time_of_day_h"])
        self.t_s = 0.0
        self._last_dt_s = 0.0

        # One seed per part, so changing e.g. the building density does not change the wind.
        terrain_rng, turb_rng, self._gust_rng = (
            np.random.default_rng(int(s)) for s in rng.integers(2**63, size=3))
        self._terrain = Grid(self._make_terrain(terrain_rng), self.area_m)
        self._terrain_max_m = float(self._terrain.z.max())
        # Coarse pass of the ray cast: highest ground within half a coarse step of each node.
        self._coarse_step_m = 8 * self._terrain.cell_m
        self._terrain_dilated = Grid(maximum_filter(self._terrain.z, size=2 * 6 + 1), self.area_m)

        heading = np.deg2rad(p["wind_dir_deg"])
        self._mean_wind = p["wind_mean_mps"] * np.array([np.cos(heading), np.sin(heading), 0.0])
        self._gust_sigma = p["gust_sigma_mps"] * np.array([1.0, 1.0, p["gust_vertical_ratio"]])
        self._gust = self._gust_sigma * self._gust_rng.standard_normal(3)
        self._gust_prev = self._gust.copy()
        self._init_turbulence(turb_rng)

    # ---------------------------------------------------------------- terrain
    def _make_terrain(self, rng: np.random.Generator) -> np.ndarray:
        p = self.params
        if p["terrain_npy"] is not None:
            z = np.load(p["terrain_npy"], allow_pickle=False).astype(float)
            if z.ndim != 2 or z.shape[0] != z.shape[1] or z.shape[0] < 2 or not np.isfinite(z).all():
                raise ValueError("terrain_npy must be a finite square 2-D array")
            return z
        n = int(np.clip(np.ceil(self.area_m / p["terrain_cell_m"]) + 1, 8, _MAX_GRID))
        cell = self.area_m / (n - 1)
        z = np.zeros((n, n))
        for weight, corr_m in ((1.0, p["terrain_corr_m"]), (0.25, p["terrain_corr_m"] / 3)):
            layer = gaussian_filter(rng.standard_normal((n, n)), corr_m / 2 / cell, mode="reflect")
            z += weight * layer / max(layer.std(), 1e-12)
        z -= z.min()
        z *= p["terrain_relief_m"] / max(z.max(), 1e-12)

        count = rng.poisson(p["building_density_per_km2"] * self.area_m**2 / 1e6)
        axis = np.arange(n) * cell
        ground = z.copy()
        for _ in range(count):
            cx, cy = rng.uniform(0, self.area_m, 2)
            half_x, half_y = rng.uniform(*p["building_width_m"], 2) / 2
            height = rng.uniform(*p["building_height_m"])
            iy = np.flatnonzero(np.abs(axis - cy) <= half_y)
            ix = np.flatnonzero(np.abs(axis - cx) <= half_x)
            if len(ix) and len(iy):
                block = np.ix_(iy, ix)
                z[block] = np.maximum(z[block], ground[block].max() + height)
        return z

    def terrain_height(self, xy: np.ndarray) -> np.ndarray:
        """Ground (or roof) height in metres at each (x, y)."""
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        return self._terrain(xy[:, 0], xy[:, 1])

    def line_of_sight(self, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        """True where the straight segment p1-p2 stays above the terrain. Endpoints may touch it."""
        p1, p2 = np.broadcast_arrays(np.atleast_2d(np.asarray(p1, dtype=float)),
                                     np.atleast_2d(np.asarray(p2, dtype=float)))
        visible = np.ones(len(p1), dtype=bool)
        # Segments wholly above the highest ground need no ray cast.
        todo = np.flatnonzero(np.minimum(p1[:, 2], p2[:, 2]) <= self._terrain_max_m)
        todo = todo[~self._surely_clear(p1[todo], p2[todo])]
        # Samples per ray depend only on that ray's length, so results do not depend on the batch.
        run = np.hypot(*(p2[todo, :2] - p1[todo, :2]).T)
        samples = 2 ** np.ceil(np.log2(np.maximum(run / (0.5 * self._terrain.cell_m), 2))).astype(int)
        for m in np.unique(samples):
            group = todo[samples == m]
            for part in np.array_split(group, len(group) * m // 500_000 + 1):
                visible[part] = self._ray_cast(p1[part], p2[part], int(m))
        return visible

    def _surely_clear(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Conservative coarse test: True only if the segment clears the dilated terrain."""
        if len(a) == 0:
            return np.zeros(0, dtype=bool)
        d = b - a
        run = np.hypot(d[:, 0], d[:, 1])
        m = int(np.ceil(run.max() / self._coarse_step_m)) + 1
        clear = np.ones(len(a), dtype=bool)
        sag = np.abs(d[:, 2]) / (2 * m)     # the segment drops at most this much within half a step
        for f in (np.arange(m) + 0.5) / m:
            top = self._terrain_dilated.nearest(a[:, 0] + f * d[:, 0], a[:, 1] + f * d[:, 1])
            clear &= a[:, 2] + f * d[:, 2] - sag > top
        return clear

    def _ray_cast(self, a: np.ndarray, b: np.ndarray, m: int) -> np.ndarray:
        """Compare the segment with the terrain at m interior points, at most half a cell apart."""
        d = b - a
        f = (np.arange(m) + 0.5) / m        # strictly inside, so an endpoint on the ground is fine
        x, y, z = (a[:, k, None] + f * d[:, k, None] for k in range(3))
        return (z > self._terrain(x, y) - 1e-6).all(axis=1)

    # ------------------------------------------------------------------- wind
    def _init_turbulence(self, rng: np.random.Generator) -> None:
        """Random Fourier modes of an isotropic, divergence-free field with the Dryden correlation
        exp(-r/L). Its energy spectrum is E(k) ~ (Lk)^4 / (1 + (Lk)^2)^3."""
        p, n = self.params, _TURBULENCE_MODES
        sigma = p["turbulence_intensity"] * p["wind_mean_mps"] if p["turbulence"] else 0.0
        length = p["turbulence_length_m"]
        u = np.geomspace(1e-2, max(2 * np.pi * length / _MIN_EDDY_M, 1.0), 4000)     # u = L k
        pdf = u**4 / (1 + u**2)**3
        cdf = np.concatenate([[0.0], np.cumsum((pdf[1:] + pdf[:-1]) / 2 * np.diff(u))])
        k = np.interp((np.arange(n) + rng.uniform(size=n)) / n * cdf[-1], cdf, u) / length
        direction = rng.standard_normal((n, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        self._turb_k = k[:, None] * direction
        scale = sigma * np.sqrt(1.5 / n)
        self._turb_cos = scale * np.cross(rng.standard_normal((n, 3)), direction)
        self._turb_sin = scale * np.cross(rng.standard_normal((n, 3)), direction)
        self._turb_on = sigma > 0

    def step(self, dt_s: float) -> None:
        """Advance gusts (exact Ornstein-Uhlenbeck update), the turbulence field and the clock."""
        decay = np.exp(-dt_s / self.params["gust_tau_s"])
        self._gust_prev = self._gust
        self._gust = (decay * self._gust + self._gust_sigma * np.sqrt(1 - decay**2)
                      * self._gust_rng.standard_normal(3))
        self.t_s += dt_s
        self._last_dt_s = dt_s
        self.time_of_day_h = (self.time_of_day_h + dt_s / 3600.0) % 24.0

    def wind(self, pos: np.ndarray) -> np.ndarray:
        """Wind velocity (M, 3) in m/s at the current time."""
        return self.wind_at(pos, self._last_dt_s)

    def wind_at(self, pos: np.ndarray, offset_s: float) -> np.ndarray:
        """Wind `offset_s` after the start of the latest step, so flight substeps see smooth gusts."""
        pos = np.atleast_2d(np.asarray(pos, dtype=float))
        back = self._last_dt_s - min(max(offset_s, 0.0), self._last_dt_s)
        frac = 1.0 - back / self._last_dt_s if self._last_dt_s > 0 else 1.0
        agl = np.clip(pos[:, 2] - self._terrain(pos[:, 0], pos[:, 1]), 0.5, 300.0)
        shear = (agl / 10.0) ** self.params["wind_shear_exp"]
        out = self._mean_wind * shear[:, None] + self._gust_prev + frac * (self._gust - self._gust_prev)
        if self._turb_on:
            # Frozen field carried along by the mean wind (Taylor's hypothesis).
            phase = (pos - self._mean_wind * (self.t_s - back)) @ self._turb_k.T
            out += np.cos(phase) @ self._turb_cos + np.sin(phase) @ self._turb_sin
        return out

    # ---------------------------------------------------------------- weather
    @property
    def air_density_kg_m3(self) -> float:
        """Ideal gas at sea-level pressure."""
        return 101325.0 / (287.05 * (self.temperature_c + 273.15))

    def illuminance_lux(self) -> float:
        """Horizontal illuminance from the sun's height at equinox, with cloud loss and a night floor."""
        hour_angle = np.deg2rad(15.0 * (self.time_of_day_h - 12.0))
        elevation = np.rad2deg(np.arcsin(np.cos(np.deg2rad(self.params["latitude_deg"]))
                                         * np.cos(hour_angle)))
        sun = 10 ** np.interp(elevation, _SUN_LUX[:, 0], np.log10(_SUN_LUX[:, 1]))
        return float(sun * self.params["cloud_transmission"] + self.params["night_ambient_lux"])
