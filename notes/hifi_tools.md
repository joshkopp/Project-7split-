# tools (high fidelity: metrics, CLI, presets, sensitivity)

## Interfaces
- `MetricsLog.add(record, swarm, network, extra=None)`; extra may not reuse a standard column.
  Without extra, CSV, summary and dashboard are as before.
- With extra: summary adds the mean of each numeric extra column (`soc_mean`: final value,
  `soc_min`: run minimum) and, for federated, `convergence_round`. `plot_physics(path)`.
- `convergence_round`: 1-based first step with accuracy >= 0.9 x that step's `baseline_accuracy`
  (the centralized reference); NaN if never. Aggregated `n` = number of seeds that converged.
  It counts steps, including rounds where no client update arrived.
- CLI `--fidelity {low,high}`; high adds `*_physics.png`, and `fidelity` in manifest and summary
  JSON (left out for low so those files do not change; argv is recorded either way).

## config/environment.json (all modelling assumptions)
`{"presets": {name: {...}}}`: calm, clear, windy, storm, rain, fog, night.
| key | meaning | plausible range |
|---|---|---|
| wind_mean_mps | mean wind | 0-15 (small quadrotors) |
| wind_dir_deg | direction the wind comes from, clockwise from north | 0-360 |
| gust_sigma_mps / gust_tau_s | gust std dev / correlation time | 0-5 / 1-30 |
| rain_mm_h | rain rate | 0-50 |
| visibility_m | meteorological visibility (fog < 1000 m) | 50-40000 |
| temperature_c | air temperature | -20 to 45 |
| time_of_day_h | local hour | 0-24 |
| turbulence | Dryden turbulence on/off | bool |

## analysis/sensitivity.py
Sweeps calm->storm wind presets, jammer 0-40 dBm, 40-200 drones, mcu/embedded_soc/edge_gpu.
Needs `run_scenario(..., fidelity="high", overrides={preset, jammer_dbm, hardware})`.
"nonphysical": value out of range or infinite (exit status 1). "suspicious": column never
available, flat or reversed trend (5% tolerance). Trend expectations are heuristics: e.g.
forward flight can use less power than hover, so a wind/soc flag needs reading, not fixing blindly.

## Limits
Range and trend checks do not validate the models. The sweeps are tested only with a fake
run_scenario until the high-fidelity one exists.
