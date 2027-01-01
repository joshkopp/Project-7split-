# High-fidelity contract

Rules: numpy/scipy/networkx/matplotlib only; configs are JSON. All randomness from a passed Generator.
No targeting, engagement, interception, weapons, real drone/C2 interfaces or real signature generation.
`--fidelity low` must stay byte-identical to today: never change low-fidelity behaviour or RNG draw order.
Vectorize over drones: 200 drones x 60 s must finish in under about a minute on ONE CPU core.
Every parameter: name with unit suffix, a comment with plausible range, and a source/formula in your notes file.
Edit only your files. Do not commit. Keep `notes/hifi_<agent>.md` short (models, formulas, sources, limits).
Never invent a citation: name a source only if you are sure of it, else say "modelling assumption".
Arrays are indexed by drone id (0..n-1). Class names are "scout", "worker", "gateway".

## environment.py  (agent: flight, Opus)
`Environment(area_m, rng, preset: dict | None = None)`
- `.terrain_height(xy (M,2)) -> (M,)` m; procedural heightmap (or loaded .npy)
- `.line_of_sight(p1 (M,3), p2 (M,3)) -> (M,) bool`
- `.step(dt_s)`; `.wind(pos (M,3)) -> (M,3)` m/s (mean + OU gusts, optional Dryden turbulence)
- attributes `rain_mm_h, visibility_m, temperature_c, time_of_day_h`; `.illuminance_lux() -> float`
## physics.py  (flight)
`FlightModel(classes: list[str], pos_xy (n,2), env, rng, params: dict | None = None)`
- state arrays `pos (n,3), vel (n,3), quat (n,4 wxyz), omega (n,3)`; 6-DOF quadrotor, per-rotor thrust limits, drag, geometric/PD attitude + position control, waypoints inside area, ground effect, exclusion-radius collision separation
- `.step(dt_s, alive (n,) bool)` does its own substeps (does NOT call env.step)
- `.propulsion_power_w (n,)` mean over last step; `.power_breakdown() -> {"hover_w": float, "transit_w": float}` means
## battery.py  (flight)
`BatteryPack(classes: list[str], temperature_c: float, params=None)`
- `.draw(power_w (n,), dt_s, temperature_c)`; `.soc (n,)` 0..1; `.voltage_v (n,)`; `.depleted (n,) bool`
- LiPo OCV curve with end-of-life knee, internal resistance and sag, temperature dependence, cutoff

## rf.py  (agent: rf, Opus)
Pure functions: free-space, two-ray, log-distance, optional P.1411-like low altitude; log-normal shadowing; Rician (LoS) / Rayleigh (NLoS) fading;
antenna patterns (isotropic, directional); thermal noise; `ber(snr_db, modulation)`, `per(ber, nbytes, coding_gain_db)`;
frequency-hop processing gain; TDMA backhaul slot queue; `md1/mm1` waiting-time helpers.
## jamming.py  (rf): ADD high-fidelity J/S, spectral-overlap integrals (barrage/spot/sweep), optional navigation-only spoofing (an abstract position/time offset). Keep existing API unchanged.
## comm.py  (rf): ADD `HighFidelityMesh(swarm, rng, env, jammer=None)`, same public API as MeshNetwork
(`update(t), graph` with edge attrs `distance_m, loss, latency_s, bandwidth_bps`; `path, send, backhaul_send, total_bytes, largest_component_fraction`, TxResult).
- drone 3D position = (d.pos[0], d.pos[1], getattr(d, "alt_m", 30.0)); link class params may come from d.spec
- SNR includes interference from other transmitters and jammer; PER per packet; retransmissions
- SHARED CHANNEL: airtime is limited per collision neighbourhood per step; messages queue, and fail if they cannot fit in the step (`begin_step(t, dt_s)` resets, called by update)
- diagnostics: `.link_snr_db() -> np.ndarray`, `.per_values() -> np.ndarray`, `.step_airtime_s -> float`, `.last_queue_s -> float`; each TxResult may carry extra attr `queue_s`

## sensing.py  (agent: sense, Sonnet)
`CameraModel(params=None)`: resolution, focal length, FOV, exposure, motion blur from angular rate, illuminance, fog/rain extinction, shot + read noise.
- `.snr_db(range_m, contrast, illuminance_lux, visibility_m, rain_mm_h, omega_rad_s) -> float/array`
- `.noise_std(...same args) -> float` in classifier input units (0..1 images; current SENSOR_NOISE=0.08 is nominal good conditions), monotone in worsening conditions
- `.detection_probability(range_m, ...) ` and `detection_curve(ranges_m, **conditions) -> dict` using a synthetic rendered patch + small classifier or a documented feature-level model
- occlusion: caller passes `visible: bool` from env.line_of_sight
## compute.py  (sense)
`load_profile(name) -> HardwareProfile` from config/hardware.json (mcu, embedded_soc, edge_gpu): clock, TOPS, memory bandwidth, idle/active power.
`ComputeModel(profile_names: list[str], ambient_c)`:
- `.run(drone_id, flops, bytes_accessed=None) -> (seconds, joules)` with DVFS and current throttle
- `.step(dt_s)` temperature update from energy run since last step (heating + passive cooling)
- `.temperature_c (n,)`, `.throttled (n,) bool`, `.idle_power_w (n,)`

## integration  (lead): scenarios.py, entities.py, ai_distributed.py hooks
`scenarios.run_scenario(..., fidelity="low")`. With "high", each log row adds: `snr_db_mean, snr_db_p10, per_mean, soc_mean, soc_min, throttle_fraction,
hover_w, transit_w, latency_compute_s, latency_queue_s, latency_transmit_s, detect_range_m, noise_std_used` (NaN if unavailable).
## metrics / CLI  (agent: tools, Sonnet)
metrics.py: optional extra columns passed via `add(record, swarm, network, extra: dict | None = None)`; a second "physics" dashboard for them;
convergence rounds for federated (first round reaching 90% of its reference). Low-fidelity CSV columns unchanged.
main.py: `--fidelity {low,high}` (default low), passed to run_scenario only when high. Manifest records it.
config/environment.json: presets clear, windy, rain, fog, night. analysis/sensitivity.py: sweeps wind, jam power, swarm size, compute class via run_scenario(..., fidelity="high", overrides={...}),
flags nonphysical results. overrides keys: preset (str), jammer_dbm, hardware (profile name).
VALIDATION.md is written by the lead from the four notes files plus analytical tests.
