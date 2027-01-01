# Sensing and compute (agent: sense)

All observations are synthetic; nothing here is measured or validated against hardware.

## Camera (`swarm_sim/sensing.py`, parameters and ranges in `DEFAULTS`)
- Signal: sensor lux = E*rho*T/(4N^2); electrons = lux*4090*pitch^2*QE*t (555 nm photons).
  Auto exposure targets `target_signal_e`, clipped to [min, max] exposure.
- Noise (e-): sqrt(S + read^2 + (prnu*S)^2).
- Fog: exp(-3.912 r / V) (Koschmieder). Rain: 1.076 R^0.67 dB/km (Carbonneau's free-space-optics
  fit, used here for visible light as an approximation).
- Blur: f_px*omega*t_exp; factor w/(w+blur) on contrast and resolution.
- SNR = apparent contrast * S / noise * sqrt(target pixels).
- Detection: logistic TTPF form P = x^E/(1+x^E), E = 2.7+0.7x (Johnson/TTPF style), with
  x = sqrt(target area px) * SNR and contrast penalties / n50. This is a feature-level model,
  not a trained classifier; n50, snr50 and contrast threshold are modelling assumptions.
- `noise_std`: root-sum-square of contrast-loss, sensor SNR, lost-resolution and rain terms,
  capped at 1. About 0.08 at 30 m, clear, 10 klux, still (modelling assumption).

Detection range (P=0.5), defaults: clear day 202 m, rain 25 mm/h (V=2 km) 194 m,
10 lux 153 m, fog V=150 m 91 m, 100 lux with 2 rad/s 78 m, 0.2 lux 24 m.

Limits: slant range only (no viewing angle, terrain background or pose); no false-alarm model;
no thermal camera, glare or lens drops; P is per look and looks are not correlated in time.
`omega_rad_s` is the line-of-sight angular rate, with no gimbal or stabilisation.

## Compute (`swarm_sim/compute.py`, `config/hardware.json`)
Plausible ranges: clock 100-2000 MHz; peak 0.0003-2 TOPS; efficiency 0.1-0.6; bandwidth 0.1-60 GB/s;
idle 0.05-3 W; active 0.2-15 W; DRAM 20-200 pJ/B; R_th 5-60 C/W; C_th 1-50 J/C;
throttle 70-100 C; throttled clock 0.3-0.7; V_min 0.5-0.8.
- Roofline: t = max(flops/(peak*eff*f), bytes/BW); default bytes = 0.5*flops.
- DVFS: V = v_min+(1-v_min)f; dynamic power = (active-idle)*f*V^2; plus DRAM J/byte.
- Thermal: one RC node, C dT/dt = P - (T-T_amb)/R, exact update, throttle with hysteresis.
- Profiles are nominal, loosely sized on Cortex-M7 MCU, Raspberry-Pi-class SoC and Jetson
  Nano-class GPU (472 GFLOPS, 25.6 GB/s). Thermal constants are assumptions.

Integration notes:
- `run` returns joules **above idle** (so does not double-count `idle_power_w`).
- `step(dt)` must be called every tick; it does not queue latency between `run` calls.
- At 25 C and full load, throttling starts after about 150 s (edge_gpu) / 175 s (embedded_soc);
  mcu never throttles. A 60 s run at light load will report throttle_fraction 0.
- These FLOP/s differ from `entities.SPECS.flops_per_s` (low fidelity); the class-to-profile
  mapping is the lead's choice (entities.py calls the worker a "modest SoC": embedded_soc).
