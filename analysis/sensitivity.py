"""High-fidelity sensitivity sweeps: wind, jammer power, swarm size, compute class.

Run: python analysis/sensitivity.py [--mechanism split] [--seeds 3] [--sweep wind ...]
Writes sensitivity.csv, sensitivity_<sweep>.png and sensitivity_flags.json.

Flags are sanity checks on a model, not validation: "nonphysical" means a value
outside its possible range, "suspicious" means a trend that needs explaining.
Exit status is 1 if anything is nonphysical.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swarm_sim.metrics import aggregate

# name -> (scenario, [(label, n_drones, overrides), ...]); points are in increasing "x".
SWEEPS = {
    "wind": ("baseline", [(p, 60, {"preset": p}) for p in ("calm", "clear", "windy", "storm")]),
    "jammer_dbm": ("interference", [(str(v), 60, {"preset": "clear", "jammer_dbm": float(v)})
                                    for v in (0, 10, 20, 30, 40)]),
    "swarm_size": ("baseline", [(str(n), n, {"preset": "clear"}) for n in (40, 80, 120, 200)]),
    "compute": ("baseline", [(h, 60, {"preset": "clear", "hardware": h})
                             for h in ("mcu", "embedded_soc", "edge_gpu")]),
}

# Per-row bounds: column -> (low, high).
BOUNDS = {
    "accuracy": (0, 1), "baseline_accuracy": (0, 1), "false_positive_rate": (0, 1),
    "alive_fraction": (0, 1), "per_mean": (0, 1), "soc_mean": (0, 1), "soc_min": (0, 1),
    "throttle_fraction": (0, 1), "latency_s": (0, None), "latency_compute_s": (0, None),
    "latency_queue_s": (0, None), "latency_transmit_s": (0, None), "energy_j": (0, None),
    "bytes": (0, None), "hover_w": (0, None), "transit_w": (0, None),
    "detect_range_m": (0, None), "noise_std_used": (0, None),
    "snr_db_mean": (None, None), "snr_db_p10": (None, None),
}
# Columns the high-fidelity run is contracted to log.
HIGH_COLUMNS = ("snr_db_mean", "snr_db_p10", "per_mean", "soc_mean", "soc_min",
                "throttle_fraction", "hover_w", "transit_w", "latency_compute_s",
                "latency_queue_s", "latency_transmit_s", "detect_range_m", "noise_std_used")
# sweep -> [(summary key, direction as x increases: +1 must not fall, -1 must not rise)]
TRENDS = {
    "wind": [("soc_mean", -1)],
    "jammer_dbm": [("per_mean", 1), ("snr_db_mean", -1), ("success_rate", -1)],
    "swarm_size": [("total_bytes", 1)],
    "compute": [("latency_compute_s", -1)],
}
PLOT_KEYS = ("success_rate", "accuracy", "latency_mean_s", "total_bytes",
             "per_mean", "soc_mean", "latency_compute_s", "detect_range_m")
REL_TOL = 0.05   # trend reversals smaller than this share of the larger value are ignored


def _flag(severity: str, sweep: str, point: str, key: str, message: str) -> dict:
    return {"severity": severity, "sweep": sweep, "point": point, "key": key, "message": message}


def check_rows(rows: list[dict], sweep: str, point: str) -> list[dict]:
    """Range and availability checks on one run's rows. NaN means 'unavailable'."""
    flags = []
    if rows and not any(r.get("success") for r in rows):
        flags.append(_flag("suspicious", sweep, point, "success_rate", "every step failed (infeasible setup?)"))
    for key, (low, high) in BOUNDS.items():
        a = np.array([r.get(key, np.nan) for r in rows], dtype=float)
        if np.isinf(a).any():
            flags.append(_flag("nonphysical", sweep, point, key, "infinite value"))
        a = a[np.isfinite(a)]
        if not a.size:
            if key in HIGH_COLUMNS:
                flags.append(_flag("suspicious", sweep, point, key, "never available"))
            continue
        if low is not None and a.min() < low - 1e-9:
            flags.append(_flag("nonphysical", sweep, point, key, f"{a.min():.4g} is below {low}"))
        if high is not None and a.max() > high + 1e-9:
            flags.append(_flag("nonphysical", sweep, point, key, f"{a.max():.4g} is above {high}"))
    for small, large in (("soc_min", "soc_mean"), ("snr_db_p10", "snr_db_mean")):
        if any(r.get(small, np.nan) > r.get(large, np.nan) + 1e-9 for r in rows):
            flags.append(_flag("nonphysical", sweep, point, small, f"exceeds {large}"))
    return flags


def check_trends(sweep: str, results: list[tuple[str, dict]]) -> list[dict]:
    """results: [(point label, aggregate(...)), ...] in sweep order."""
    flags = []
    for key, direction in TRENDS.get(sweep, []):
        values = [(label, agg[key]["mean"]) for label, agg in results
                  if key in agg and np.isfinite(agg[key]["mean"])]
        if len(values) < 2:
            flags.append(_flag("suspicious", sweep, "all", key, "too few values to check"))
            continue
        for (la, a), (lb, b) in zip(values, values[1:]):
            if direction * (b - a) < -REL_TOL * max(abs(a), abs(b)):
                word = "fell" if direction > 0 else "rose"
                flags.append(_flag("suspicious", sweep, f"{la}->{lb}", key,
                                   f"{word} from {a:.4g} to {b:.4g}"))
        if np.ptp([v for _, v in values]) == 0:
            flags.append(_flag("suspicious", sweep, "all", key, "no effect across the sweep"))
    return flags


def _plot(sweep: str, results: list[tuple[str, dict]], path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    x = np.arange(len(results))
    for ax, key in zip(axes.ravel(), PLOT_KEYS):
        stats = [agg.get(key, {"mean": np.nan, "ci95": np.nan}) for _, agg in results]
        y = np.array([s["mean"] for s in stats], dtype=float)
        if np.isfinite(y).any():
            ax.errorbar(x, y, yerr=np.nan_to_num([s["ci95"] for s in stats]),
                        linewidth=2, marker="o", capsize=4, color="#257de0")
        else:
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center")
        ax.set_title(key)
        ax.set_xlabel(sweep)
        ax.set_xticks(x, [label for label, _ in results])
        ax.grid(alpha=0.25)
    fig.suptitle(f"Sensitivity to {sweep} (modelled; bars are 95% CI over seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_sweeps(run_scenario, sweeps, mechanism: str, seeds, steps: int, out: Path) -> list[dict]:
    """Run the named sweeps, write the outputs and return the flags."""
    out.mkdir(parents=True, exist_ok=True)
    flags, table = [], []
    for sweep in sweeps:
        scenario, points = SWEEPS[sweep]
        results = []
        for label, n, overrides in points:
            summaries = []
            for seed in seeds:
                log = run_scenario(scenario, mechanism, n, seed, steps=steps,
                                   fidelity="high", overrides=dict(overrides))
                flags += check_rows(log.rows, sweep, f"{label} seed={seed}")
                summary = log.summary()
                summaries.append(summary)
                table.append({"sweep": sweep, "point": label, "scenario": scenario,
                              "mechanism": mechanism, "n_drones": n, "seed": seed, **summary})
            results.append((label, aggregate(summaries)))
        flags += check_trends(sweep, results)
        _plot(sweep, results, out / f"sensitivity_{sweep}.png")
    with open(out / "sensitivity.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in table for k in r)))
        writer.writeheader()
        writer.writerows(table)
    (out / "sensitivity_flags.json").write_text(json.dumps(flags, indent=2) + "\n")
    return flags


def main(argv: list[str] | None = None) -> int:
    from swarm_sim.ai_distributed import MECHANISMS
    from swarm_sim.scenarios import run_scenario

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sweep", nargs="+", choices=list(SWEEPS), default=list(SWEEPS))
    p.add_argument("--mechanism", choices=list(MECHANISMS), default="split")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--out", type=Path, default=Path("results/sensitivity"))
    args = p.parse_args(argv)
    if args.seeds < 1 or args.steps < 1 or args.seed < 0:
        p.error("--seeds and --steps must be >= 1, --seed >= 0")
    flags = run_sweeps(run_scenario, args.sweep, args.mechanism,
                       range(args.seed, args.seed + args.seeds), args.steps, args.out)
    for f in flags:
        print(f"[{f['severity']}] {f['sweep']} {f['point']} {f['key']}: {f['message']}")
    bad = sum(f["severity"] == "nonphysical" for f in flags)
    print(f"{bad} nonphysical, {len(flags) - bad} suspicious; outputs in {args.out}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
