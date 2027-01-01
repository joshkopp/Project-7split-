# metrics
Done: swarm_sim/metrics.py, tests/test_metrics.py (dashboard 2x3, load-vs-size 3 panels).
Notes for scenarios/cli:
- summary() is numeric only. total_bytes/total_energy_j = sum over records; network_total_bytes = network counter at end.
- Energy per class: rows have energy_left_<cls>_j and energy_used_<cls>_j (dead drones included).
- aggregate() -> {key: {mean, ci95, n}}; ci95 is NaN for n < 2.
- plot_load_vs_size takes one mechanism per call.
Open: none.
