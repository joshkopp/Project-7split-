"""Environment and flight model: physical envelopes, stability, occlusion, determinism."""
import json
from pathlib import Path

import numpy as np
import pytest

import swarm_sim.physics as physics
from swarm_sim.battery import BatteryPack
from swarm_sim.environment import Environment
from swarm_sim.physics import FlightModel, G, induced_velocity

CLASSES = ["scout", "worker", "gateway"]
FLAT = {"terrain_relief_m": 0.0, "building_density_per_km2": 0.0}
CALM = {**FLAT, "wind_mean_mps": 0.0, "gust_sigma_mps": 0.0}


def make(preset=None, classes=CLASSES, area=400.0, seed=0, params=None, pos=None):
    rng = np.random.default_rng(seed)
    env = Environment(area, rng, preset)
    if pos is None:
        pos = rng.uniform(0.1 * area, 0.9 * area, (len(classes), 2))
    return env, FlightModel(classes, pos, env, rng, params)


def hold(flight):
    flight.auto_waypoints = False
    flight.waypoint_xy = flight.pos[:, :2].copy()


def tilt_deg(flight):
    q = flight.quat
    return np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1]**2 + q[:, 2]**2), -1, 1)))


def agl(env, flight):
    return flight.pos[:, 2] - env.terrain_height(flight.pos[:, :2])


# ------------------------------------------------------------------ power
def test_hover_power_matches_momentum_theory_and_is_plausible():
    env, flight = make(CALM)
    hold(flight)
    for _ in range(10):
        env.step(1.0)
        flight.step(1.0)
    mass = flight._p["mass_kg"]
    area = np.pi * flight._p["rotor_radius_m"]**2
    ideal = mass * G * np.sqrt(mass * G / 4 / (2 * env.air_density_kg_m3 * area))
    np.testing.assert_allclose(flight.propulsion_power_w, flight.hover_power_w, rtol=1e-3)
    overall = ideal / flight.propulsion_power_w       # figure of merit times drive efficiency
    assert (overall > 0.40).all() and (overall < 0.60).all()
    grams_per_watt = 1000 * mass / flight.propulsion_power_w
    assert (grams_per_watt > 5).all() and (grams_per_watt < 12).all()


def test_hover_endurance_is_plausible():
    _, flight = make(CALM)
    pack = BatteryPack(CLASSES, 20.0)
    end = np.zeros(3)
    for t in range(1, 7200):
        pack.draw(flight.hover_power_w, 1.0, 20.0)
        end[(end == 0) & pack.depleted] = t / 60
    assert (end > 12).all() and (end < 40).all()


def test_power_falls_then_rises_with_speed():
    """Translational lift first, then drag: the usual U-shaped curve."""
    env, flight = make(CALM)
    w, p = flight._weight, flight._p
    watts = []
    for v in (0.0, 7.0, 16.0):
        drag = 0.5 * env.air_density_kg_m3 * p["drag_area_m2"] * v**2 + p["drag_linear_kg_s"] * v
        thrust = np.hypot(w, drag)
        sin = drag / thrust
        rotors = np.repeat(thrust[:, None] / 4, 4, axis=1)
        watts.append(flight.rotor_power_w(rotors, v * sin, v * np.sqrt(1 - sin**2)))
    assert (watts[1] < watts[0]).all() and (watts[2] > watts[0]).all()


def test_induced_velocity_solves_momentum_equation():
    t, climb, edge = (a.ravel() for a in np.meshgrid([0.5, 3.0, 9.0], [-2.0, 0.0, 4.0], [0.0, 3.0, 15.0]))
    v = induced_velocity(t, 0.045, 1.2, climb, edge)
    np.testing.assert_allclose(v * np.hypot(edge, climb + v), t / (2 * 1.2 * 0.045), rtol=1e-6)


def test_ground_effect_lowers_hover_power():
    high = {"altitude_spread_m": 0.0}
    _, far = make(CALM, params=high)
    env, near = make(CALM, params={**high, "altitude_agl_m": 0.15, "obstacle_clearance_m": 0.15})
    for f in (far, near):
        hold(f)
        for _ in range(10):
            f.step(1.0)
    assert near.ground_contacts == 0
    assert (near.propulsion_power_w < 0.97 * far.propulsion_power_w)[2]     # largest rotor
    assert (near.propulsion_power_w < far.propulsion_power_w).all()


# ---------------------------------------------------------- flight dynamics
def test_position_hold_in_still_air_settles():
    _, flight = make(CALM)
    hold(flight)
    flight.waypoint_xy += 5.0
    for _ in range(25):
        flight.step(1.0)
    assert np.abs(flight.pos[:, :2] - flight.waypoint_xy).max() < 0.05
    assert np.abs(flight.vel).max() < 0.02 and np.abs(flight.omega).max() < 0.02


def test_attitude_is_stable_in_strong_wind():
    env, flight = make({**FLAT, "wind_mean_mps": 9.0, "gust_sigma_mps": 2.0}, CLASSES * 4)
    hold(flight)
    start = flight.pos.copy()
    rates = []
    for _ in range(90):
        env.step(1.0)
        flight.step(1.0)
        rates.append(np.abs(flight.omega).max())
    assert np.isfinite(flight.pos).all()
    np.testing.assert_allclose(np.linalg.norm(flight.quat, axis=1), 1.0, atol=1e-12)
    assert tilt_deg(flight).max() < 40 and tilt_deg(flight).mean() > 3       # leans into the wind
    assert max(rates[10:]) < 3.0
    assert np.linalg.norm((flight.pos - start)[:, :2], axis=1).max() < 10.0


def test_recovers_from_large_attitude_upset():
    _, flight = make(CALM)
    hold(flight)
    a = np.radians(120) / 2
    flight.quat = np.tile([np.cos(a), np.sin(a), 0.0, 0.0], (3, 1))
    flight.omega[:] = (3.0, -2.0, 1.0)
    for _ in range(25):
        flight.step(1.0)
    assert flight.ground_contacts == 0
    assert tilt_deg(flight).max() < 1.0


def test_rotor_thrust_stays_within_limits():
    env, flight = make({**FLAT, "wind_mean_mps": 12.0, "gust_sigma_mps": 4.0}, CLASSES * 4)
    for _ in range(300):
        env.step(0.1)
        flight.step(0.1)
        assert (flight._rotor_n >= 0).all()
        assert (flight._rotor_n <= flight.rotor_max_n[:, None] + 1e-9).all()
        assert (flight._rotor_n.sum(axis=1)
                <= flight._p["thrust_to_weight"] * flight._weight * (1 + 1e-9)).all()


def test_free_fall_matches_drag_terminal_velocity():
    env, flight = make(CALM)
    flight.pos[:, 2] = 2000.0
    flight.step(1.0, np.zeros(3, bool))
    assert (flight.vel[:, 2] < -7).all() and (flight.vel[:, 2] > -G).all()   # thrust decays first
    for _ in range(40):
        flight.step(1.0, np.zeros(3, bool))
    terminal = np.sqrt(2 * flight._weight / (env.air_density_kg_m3 * flight._p["drag_area_m2"]))
    np.testing.assert_allclose(-flight.vel[:, 2], terminal, rtol=0.01)
    assert (flight.propulsion_power_w == 0).all()


def test_integrator_converges_with_step_size(monkeypatch):
    def fly(h):
        monkeypatch.setattr(physics, "INNER_DT_S", h)
        env, flight = make({**FLAT, "wind_mean_mps": 8.0, "gust_sigma_mps": 2.0})
        flight.auto_waypoints = False
        for _ in range(10):
            env.step(1.0)
            flight.step(1.0)
        return flight.pos
    reference = fly(0.00125)
    coarse, used = np.abs(fly(0.02) - reference).max(), np.abs(fly(0.005) - reference).max()
    assert used < 0.1 and used < coarse


def test_dead_drones_fall_and_stay():
    env, flight = make(None, CLASSES * 2)
    alive = np.array([True, False] * 3)
    for _ in range(20):
        env.step(1.0)
        flight.step(1.0, alive)
    down = flight.pos[~alive].copy()
    np.testing.assert_allclose(agl(env, flight)[~alive], 0.0, atol=1e-9)
    assert (agl(env, flight)[alive] > 5).all()
    env.step(1.0)
    flight.step(1.0, alive)
    np.testing.assert_array_equal(flight.pos[~alive], down)


def test_survey_flight_clears_terrain_and_stays_in_area():
    rng = np.random.default_rng(5)
    env, flight = make({"wind_mean_mps": 5.0, "building_density_per_km2": 150.0},
                       list(rng.choice(CLASSES, 40)), area=630.0, seed=5)
    travelled = np.zeros(40)
    for _ in range(120):
        before = flight.pos.copy()
        env.step(1.0)
        flight.step(1.0)
        travelled += np.linalg.norm(flight.pos - before, axis=1)
        assert agl(env, flight).min() > 2.0
        assert (flight.pos[:, :2] > 0).all() and (flight.pos[:, :2] < 630.0).all()
    assert travelled.min() > 100.0
    assert flight.ground_contacts == 0


def test_head_on_drones_keep_their_exclusion_distance():
    env, flight = make(CALM, ["worker", "worker"], params={"altitude_spread_m": 0.0},
                       pos=np.array([[100.0, 200.0], [180.0, 200.0]]))
    flight.auto_waypoints = False
    flight.waypoint_xy = flight.pos[::-1, :2].copy()
    closest = np.inf
    for _ in range(60):
        flight.step(1.0)
        closest = min(closest, flight.min_separation_m)
    assert 2.0 < closest < 12.0 and flight.exclusion_violations == 0
    assert np.abs(flight.pos[:, :2] - flight.waypoint_xy).max() < 1.0        # and both arrive


def test_exclusion_violation_is_counted():
    _, flight = make(CALM, ["worker", "worker"], params={"altitude_spread_m": 0.0},
                     pos=np.array([[100.0, 200.0], [100.5, 200.0]]))
    flight.step(0.1)
    assert flight.exclusion_violations == 1


def test_power_breakdown():
    env, flight = make()
    env.step(1.0)
    flight.step(1.0)
    parts = flight.power_breakdown()
    assert parts["transit_w"] == pytest.approx(flight.propulsion_power_w.mean())
    assert parts["hover_w"] == pytest.approx(flight.hover_power_w.mean())
    flight.step(1.0, np.zeros(3, bool))
    assert np.isnan(flight.power_breakdown()["transit_w"])


# -------------------------------------------------------------- environment
def test_terrain_occlusion_by_a_wall(tmp_path):
    z = np.zeros((101, 101))
    z[:, 49:52] = 20.0                                   # wall at x = 98..102 in a 200 m area
    np.save(tmp_path / "wall.npy", z)
    env = Environment(200.0, np.random.default_rng(0), {"terrain_npy": str(tmp_path / "wall.npy")})
    assert env.terrain_height(np.array([[100.0, 60.0], [20.0, 60.0]])) == pytest.approx([20.0, 0.0])
    a = np.array([[20, 60, 5], [20, 60, 30], [20, 60, 5], [20, 60, 15], [20, 60, 0]], float)
    b = np.array([[180, 60, 5], [180, 60, 30], [80, 60, 5], [180, 60, 30], [80, 60, 0]], float)
    expected = [False, True, True, True, True]           # fourth ray passes the wall at 22 m
    assert env.line_of_sight(a, b).tolist() == expected
    assert env.line_of_sight(b, a).tolist() == expected


def test_line_of_sight_fast_path_agrees_with_full_ray_cast():
    env, _ = make({"building_density_per_km2": 200.0}, area=800.0)
    rng = np.random.default_rng(2)
    a, b = (np.column_stack([rng.uniform(0, 800, (2000, 2)), rng.uniform(5, 50, 2000)]) for _ in "ab")
    full = env._ray_cast(a, b, 1024)
    got = env.line_of_sight(a, b)
    assert 0.1 < got.mean() < 0.9
    assert (got != full).mean() < 0.005                  # only grazing rays may differ
    np.testing.assert_array_equal(got[:50], env.line_of_sight(a[:50], b[:50]))


def test_gust_statistics():
    env = Environment(200.0, np.random.default_rng(1), {
        **FLAT, "wind_mean_mps": 4.0, "gust_sigma_mps": 1.5, "gust_tau_s": 5.0,
        "turbulence": False, "wind_shear_exp": 0.0})
    w = []
    for _ in range(20000):
        env.step(1.0)
        w.append(env.wind(np.array([[50.0, 50.0, 30.0]]))[0])
    w = np.array(w)
    u = w[:, 0] - w[:, 0].mean()
    assert np.hypot(*w[:, :2].mean(axis=0)) == pytest.approx(4.0, abs=0.25)
    assert u.std() == pytest.approx(1.5, rel=0.1)
    assert (u[1:] * u[:-1]).mean() / u.var() == pytest.approx(np.exp(-1 / 5), abs=0.03)


def test_dryden_field_has_the_right_strength_and_correlation():
    length, pairs = 50.0, []
    points = np.array([[50, 50, 50], [100, 50, 50], [50, 100, 50.0]])
    for seed in range(1500):
        env = Environment(200.0, np.random.default_rng(seed), {
            **FLAT, "terrain_cell_m": 30.0, "wind_mean_mps": 10.0, "gust_sigma_mps": 0.0,
            "wind_shear_exp": 0.0, "turbulence_intensity": 0.1, "turbulence_length_m": length})
        pairs.append(env.wind(points)[:, 0] - env._mean_wind[0])
    u = np.array(pairs)
    assert u[:, 0].std() == pytest.approx(1.0, rel=0.08)
    assert (u[:, 0] * u[:, 1]).mean() == pytest.approx(np.exp(-1), abs=0.08)       # along x
    assert (u[:, 0] * u[:, 2]).mean() == pytest.approx(0.5 * np.exp(-1), abs=0.08)  # across


def test_wind_is_continuous_across_steps():
    env = Environment(200.0, np.random.default_rng(1), {"wind_mean_mps": 8.0, "gust_sigma_mps": 3.0})
    here = np.array([[50.0, 50.0, 60.0]])
    for _ in range(5):
        env.step(1.0)
        end = env.wind(here)
        env.step(1.0)
        np.testing.assert_allclose(env.wind_at(here, 0.0), end, atol=1e-9)


def test_illuminance_over_the_day():
    def lux(hour, **kw):
        return Environment(100.0, np.random.default_rng(0), {"time_of_day_h": hour, **kw}).illuminance_lux()
    assert 3e4 < lux(12) < 1.3e5
    assert lux(12) > lux(8) > lux(6) > lux(5) > lux(0) > 0
    assert lux(0) < 1.0
    assert lux(12, cloud_transmission=0.2) < 0.25 * lux(12)


def test_unknown_preset_key_is_rejected():
    with pytest.raises(ValueError):
        Environment(100.0, np.random.default_rng(0), {"wind_speed": 3.0})


def test_same_seed_same_result_and_new_seed_differs():
    def run(seed):
        env, flight = make(None, CLASSES * 3, seed=seed)
        for _ in range(15):
            env.step(1.0)
            flight.step(1.0)
        return np.concatenate([flight.pos.ravel(), flight.quat.ravel(), flight.propulsion_power_w])
    np.testing.assert_array_equal(run(4), run(4))
    assert not np.array_equal(run(4), run(5))


def test_every_shipped_preset_loads_and_flies():
    path = Path(__file__).resolve().parents[1] / "config" / "environment.json"
    if not path.exists():
        pytest.skip("no preset file")
    for name, preset in json.loads(path.read_text())["presets"].items():
        env, flight = make(preset)
        for _ in range(5):
            env.step(1.0)
            flight.step(1.0)
        assert np.isfinite(flight.pos).all() and tilt_deg(flight).max() < 50, name
