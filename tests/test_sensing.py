import numpy as np
import pytest

from swarm_sim.sensing import CameraModel

cam = CameraModel()


def test_nominal_noise_matches_current_sensor_noise():
    assert cam.noise_std(30.0) == pytest.approx(0.08, abs=0.003)


@pytest.mark.parametrize("name,values", [
    ("range_m", [10, 30, 80, 150, 300, 600]),
    ("visibility_m", [20000, 2000, 500, 200, 80]),
    ("illuminance_lux", [1e5, 1e3, 50, 5, 0.5, 0.01]),
    ("omega_rad_s", [0, 0.2, 1, 3, 10]),
    ("rain_mm_h", [0, 2, 10, 50]),
    ("contrast", [0.8, 0.5, 0.3, 0.1]),
])
def test_monotone_in_worsening_conditions(name, values):
    base = {"range_m": 100.0, "illuminance_lux": 50.0 if name == "omega_rad_s" else 1e4}
    rows = [{**base, name: v} for v in values]
    noise = np.array([cam.noise_std(**r) for r in rows])
    prob = np.array([cam.detection_probability(**r) for r in rows])
    snr = np.array([cam.snr_db(**r) for r in rows])
    assert (np.diff(noise) >= -1e-12).all() and noise[-1] > noise[0]
    assert (np.diff(prob) <= 1e-12).all()
    assert (np.diff(snr) <= 1e-9).all()


@pytest.mark.parametrize("bad", [
    {"range_m": 400.0}, {"visibility_m": 60.0}, {"illuminance_lux": 0.05},
    {"omega_rad_s": 5.0, "illuminance_lux": 50.0},
])
def test_detection_falls(bad):
    good = cam.detection_probability(80.0)
    assert good > 0.8
    assert cam.detection_probability(**{"range_m": 80.0, **bad}) < good - 0.3


def test_occlusion_and_vectorization():
    p = cam.detection_probability(np.full(3, 50.0), visible=np.array([True, False, True]))
    assert p[1] == 0 and p[0] > 0.5 and p[2] == p[0]


def test_curve_reach_shrinks_in_fog():
    r = np.linspace(5, 600, 120)
    clear, fog = cam.detection_curve(r), cam.detection_curve(r, visibility_m=150.0)
    assert 50 < fog["detect_range_m"] < clear["detect_range_m"] < 400
    assert np.isnan(cam.detection_curve(r, illuminance_lux=0.001)["detect_range_m"])


def test_unknown_parameter_rejected():
    with pytest.raises(ValueError):
        CameraModel({"focal": 3})
