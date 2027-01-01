# High-fidelity flight, environment and battery

All airframes, packs and terrain are synthetic and generic. Parameter values and plausible ranges are
commented next to each default in the code. Unless a source is named below, a value is a modelling assumption.

Call order per step: `env.step(dt)`, `flight.step(dt, alive)`, then `battery.draw(power + other loads, dt, env.temperature_c)`.
Use the same `dt` for the first two: gusts are interpolated over the latest environment step.

## environment.py
| Part | Model |
|---|---|
| Terrain | Two scales of filtered noise plus Poisson-placed box buildings, or a square `.npy` grid. Bilinear lookup. |
| Line of sight | Ray cast, samples at most half a cell apart. A conservative coarse pass skips clearly open rays. |
| Mean wind | Power law `U(z) = U10 (z/10)^0.14` |
| Gusts | Area-wide Ornstein-Uhlenbeck process, exact update |
| Turbulence | 64 random Fourier modes, divergence-free, correlation `exp(-r/L)`, energy spectrum `E ~ (Lk)^4/(1+(Lk)^2)^3`. This is the Dryden form (MIL-F-8785C). The field is carried by the mean wind (Taylor's hypothesis). |
| Light | Rounded table of illuminance against sun height, at equinox, with cloud loss and a night floor |
| Air density | Ideal gas at sea-level pressure |

## physics.py
- Rigid body: quaternion attitude with exponential-map update, Euler's equations, 5 ms steps. Position control, wind and power run every 20 ms.
- Rotors: thrust between 3% and 100% of a limit set by thrust-to-weight (3.0 / 2.2 / 2.0), first-order lag.
- Drag: `-c1 v_perp - 0.5 rho CdA |v| v` on air-relative velocity, acting 2 cm above the centre of mass, so wind also tilts the drone.
- Control: waypoint -> velocity PI -> desired tilt -> quaternion PD with a small integral trim. Limits: tilt 35 deg, acceleration, jerk, climb and descent.
- Ground effect: Cheeseman-Bennett `T/T0 = 1/(1 - (R/4z)^2)`, `z >= R/2`.
- Power per rotor: `[kappa T v_i + T V_axial + CP0 rho A (Omega R)^3 (1 + 4.65 mu^2)] / 0.80`, with Glauert's momentum equation for `v_i`. No regeneration.
- Separation: avoidance velocity near neighbours. Breaches of the exclusion distance are counted in `exclusion_violations`, never hidden by moving drones apart.
- `power_breakdown()`: `hover_w` is the still-air hover requirement, `transit_w` the actual mean power last step. Compare them; do not add them.

## battery.py
- Constant-power load on `OCV(soc) - I R`. Generic LiPo curve, steep below 10%. Cutoff at 3.3 V per cell under load, latched.
- Resistance: Arrhenius in temperature (about double at 0 C), rising near empty. Usable capacity falls 0.6% per degree below 25 C. The pack heats itself.
- Packs: 3S 2200 mAh, 4S 5200 mAh, 6S 6000 mAh.

## Measured
| | scout | worker | gateway |
|---|---|---|---|
| Mass kg | 0.50 | 1.40 | 3.20 |
| Hover W (20 C, sea level) | 65 | 161 | 405 |
| Hover min at 25 C, full to cutoff | 23.0 | 29.3 | 20.0 |
| Hover min at 0 C | 19.4 | 25.0 | 17.4 |

- 200 drones for 60 s with 1 s steps: 3 to 8 s on one core, across all presets.
- 5 ms steps against 0.625 ms, 20 s in 8 m/s wind: position within 0.11 m, power within 0.05%.
- 30 drone-hours at 3 m/s and 30 at 8 m/s wind: no exclusion violation, closest pair 1.96 m.

## Limits
- Endurance is to the voltage cutoff. Real flights land with 15-20% left, so subtract about that share.
- Strong wind: from about 12 m/s at 10 m height plus gusts, scouts and workers can be blown out of the area. This is the tilt limit, not an instability.
- Battery sag does not reduce thrust unless the caller lowers `thrust_scale`.
- Buildings do not disturb the wind. Gusts are the same everywhere in the area; only turbulence varies in space.
- The Dryden length and strength are constant with height and equal in all directions, unlike the low-altitude specification.
- No vortex ring state, rotor-to-rotor interference, downwash on neighbours, blade flapping or rotor gyroscopic torque. Rotor thrust does not depend on inflow.
- Ground contact is a dead stop. Terrain is a height grid, so a drone that hits a wall is put on the roof; this counts in `ground_contacts` (none seen in tests).
- Battery has no slow voltage recovery, ageing or cell imbalance.
- Rain and fog do not affect flight, only the values passed to sensing and radio.
- No navigation error: controllers see true position and velocity.
