"""Feature-level camera model for the synthetic lost-hiker search.

All values are modelling assumptions, not measurements. See notes/hifi_sense.md.
Every condition argument broadcasts like a NumPy array; scalars give floats.
"""
from __future__ import annotations

import numpy as np

# name_unit: value   # plausible range
DEFAULTS = {
    "width_px": 1280,                # 320-4000
    "height_px": 720,                # 240-3000
    "pixel_pitch_um": 3.0,           # 1.4-6
    "focal_length_mm": 4.0,          # 2-16
    "f_number": 2.4,                 # 1.4-4
    "lens_transmission_frac": 0.9,   # 0.7-0.95
    "quantum_eff_frac": 0.5,         # 0.3-0.8
    "scene_reflectance_frac": 0.2,   # 0.05-0.5
    "target_signal_e": 3000.0,       # auto-exposure set point, 1000-10000 electrons
    "exposure_min_s": 1e-4,          # 2e-5 - 1e-3
    "exposure_max_s": 1e-2,          # 4e-3 - 3.3e-2
    "read_noise_e": 3.0,             # 1-10 electrons rms
    "prnu_frac": 0.01,               # 0.005-0.02 fixed-pattern gain noise
    "target_height_m": 1.7,          # 1.0-1.9 (standing person)
    "target_width_m": 0.5,           # 0.3-0.7
    "target_fill_frac": 0.6,         # 0.4-0.8 of bounding box
    "snr50": 5.0,                    # 2-8, target SNR halving usable resolution
    "contrast_threshold_frac": 0.05, # 0.02-0.1
    "n50_px": 6.0,                   # 2-12 pixels on sqrt(area) for P=0.5
    "nominal_noise_unit": 0.08,      # classifier input noise in good conditions, 0.05-0.1
    "nominal_contrast_frac": 0.5,    # 0.2-0.8
    "patch_signal_unit": 0.4,        # hiker blob amplitude in make_patches, 0.25-0.6
    "patch_target_px": 40.0,         # target area inside the 16x16 patch, 20-60
    "patch_dim_px": 12.0,            # sqrt(area) px below which detail is lost, 8-16
    "detail_noise_unit": 0.08,       # 0.03-0.2, equivalent noise per unit detail deficit
    "rain_noise_unit": 0.004,        # per (mm/h)^0.67, 0.001-0.01
    "noise_max_unit": 1.0,           # 0.5-2
}

KOSCHMIEDER = 3.912                  # -ln(0.02), visibility definition
PHOTONS_PER_LUX_S_UM2 = 4090.0       # photons/(lux s um^2) at 555 nm


def _out(x):
    return float(x) if np.ndim(x) == 0 else x


class CameraModel:
    def __init__(self, params: dict | None = None):
        unknown = set(params or {}) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown camera parameters: {sorted(unknown)}")
        self.params = {**DEFAULTS, **(params or {})}
        p = self.params
        self.focal_px = p["focal_length_mm"] * 1000.0 / p["pixel_pitch_um"]
        self.hfov_deg = float(np.degrees(2 * np.arctan(p["width_px"] / 2 / self.focal_px)))
        self.vfov_deg = float(np.degrees(2 * np.arctan(p["height_px"] / 2 / self.focal_px)))

    # ---------------------------------------------------------------- physics
    def _electron_rate(self, illuminance_lux):
        p = self.params
        sensor_lux = (np.maximum(illuminance_lux, 0.0) * p["scene_reflectance_frac"]
                      * p["lens_transmission_frac"] / (4 * p["f_number"] ** 2))
        return sensor_lux * PHOTONS_PER_LUX_S_UM2 * p["pixel_pitch_um"] ** 2 * p["quantum_eff_frac"]

    def exposure_s(self, illuminance_lux):
        p = self.params
        rate = np.maximum(self._electron_rate(illuminance_lux), 1e-12)
        return _out(np.clip(p["target_signal_e"] / rate, p["exposure_min_s"], p["exposure_max_s"]))

    def transmission(self, range_m, visibility_m, rain_mm_h):
        """Fraction of intrinsic contrast surviving fog (Koschmieder) and rain."""
        haze = KOSCHMIEDER / np.maximum(visibility_m, 1.0)                   # 1/m
        rain = 1.076 * np.maximum(rain_mm_h, 0.0) ** 0.67 / 4343.0           # 1/m
        return _out(np.exp(-(haze + rain) * np.maximum(range_m, 0.0)))

    def _features(self, range_m, contrast, illuminance_lux, visibility_m, rain_mm_h, omega_rad_s):
        p = self.params
        r = np.maximum(np.asarray(range_m, float), 1.0)
        t_exp = self.exposure_s(illuminance_lux)
        electrons = np.minimum(self._electron_rate(illuminance_lux) * t_exp, p["target_signal_e"])
        noise_e = np.sqrt(electrons + p["read_noise_e"] ** 2 + (p["prnu_frac"] * electrons) ** 2)
        w = self.focal_px * p["target_width_m"] / r
        h = self.focal_px * p["target_height_m"] / r
        blur_px = self.focal_px * np.abs(omega_rad_s) * t_exp
        # Smear along the narrow axis (worst case).
        keep = w / (w + blur_px)
        trans = self.transmission(r, visibility_m, rain_mm_h)
        apparent = np.clip(contrast, 0.0, 1.0) * trans * keep
        area_px = w * h * p["target_fill_frac"]
        snr = apparent * electrons / noise_e * np.sqrt(area_px)
        dim_px = np.sqrt(w * h * keep)
        return snr, apparent, dim_px, trans * keep

    # ------------------------------------------------------------- public API
    def snr_db(self, range_m, contrast=0.5, illuminance_lux=1e4, visibility_m=1e4,
               rain_mm_h=0.0, omega_rad_s=0.0):
        snr = self._features(range_m, contrast, illuminance_lux, visibility_m,
                             rain_mm_h, omega_rad_s)[0]
        return _out(20 * np.log10(np.maximum(snr, 1e-3)))

    def noise_std(self, range_m, contrast=0.5, illuminance_lux=1e4, visibility_m=1e4,
                  rain_mm_h=0.0, omega_rad_s=0.0):
        """Equivalent additive noise on a 0..1 classifier patch."""
        p = self.params
        snr, _, dim_px, gain = self._features(range_m, contrast, illuminance_lux, visibility_m,
                                              rain_mm_h, omega_rad_s)
        gain = gain * np.clip(contrast, 0.0, 1.0) / p["nominal_contrast_frac"]
        optics = p["nominal_noise_unit"] / np.maximum(gain, 1e-6)
        sensor = p["patch_signal_unit"] * np.sqrt(p["patch_target_px"]) / np.maximum(snr, 1e-6)
        detail = p["detail_noise_unit"] * np.maximum(p["patch_dim_px"] / dim_px - 1, 0.0)
        rain = p["rain_noise_unit"] * np.maximum(rain_mm_h, 0.0) ** 0.67
        total = np.sqrt(optics ** 2 + sensor ** 2 + detail ** 2 + rain ** 2)
        return _out(np.minimum(total, p["noise_max_unit"]))

    def detection_probability(self, range_m, contrast=0.5, illuminance_lux=1e4, visibility_m=1e4,
                              rain_mm_h=0.0, omega_rad_s=0.0, visible=True):
        """Per-look probability; `visible` is the caller's line-of-sight result."""
        p = self.params
        snr, apparent, dim_px, _ = self._features(range_m, contrast, illuminance_lux,
                                                  visibility_m, rain_mm_h, omega_rad_s)
        q_snr = snr ** 2 / (snr ** 2 + p["snr50"] ** 2)
        q_con = apparent ** 2 / (apparent ** 2 + p["contrast_threshold_frac"] ** 2)
        ratio = dim_px * q_snr * q_con / p["n50_px"]
        exp = 2.7 + 0.7 * ratio
        # Logistic form of ratio^E / (1 + ratio^E), safe for large ratios.
        prob = 1 / (1 + np.exp(np.clip(-exp * np.log(np.maximum(ratio, 1e-12)), -700, 700)))
        return _out(prob * np.asarray(visible, float))

    def detection_curve(self, ranges_m, **conditions) -> dict:
        """Curves over `ranges_m` (ascending). detect_range_m is where P falls below
        0.5: NaN if never reached 0.5, the last range if never fell below it."""
        r = np.atleast_1d(np.asarray(ranges_m, float))
        visible = conditions.pop("visible", True)
        prob = np.atleast_1d(self.detection_probability(r, visible=visible, **conditions))
        ok = prob >= 0.5
        if not ok[0]:
            reach = float("nan")
        elif ok.all():
            reach = float(r[-1])
        else:
            k = int(np.argmin(ok))
            reach = float(np.interp(0.5, prob[[k, k - 1]], r[[k, k - 1]]))
        return {"range_m": r, "p_detect": prob,
                "snr_db": np.atleast_1d(self.snr_db(r, **conditions)),
                "noise_std": np.atleast_1d(self.noise_std(r, **conditions)),
                "detect_range_m": reach}
