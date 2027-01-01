"""High fidelity on 20 seeds (1000-1019). Resumable: finished runs are skipped.

Run: python analysis/results_hifi.py
"""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swarm_sim.ai_distributed import MECHANISMS
from swarm_sim.metrics import aggregate
from swarm_sim.scenarios import SCENARIOS, run_scenario

SEEDS, N, STEPS = range(1000, 1020), 60, 60
OUT = Path("results/hifi")
EXPONENT_CASES = ("baseline", "interference")   # also run with path-loss exponent 2.3
MEAN_KEYS = ("usable_links", "largest_component", "latency_compute_s", "latency_queue_s",
             "latency_transmit_s", "solo_latency_s", "noise_std_used", "detect_range_m")


def mean(values):
    a = np.array([v for v in values if v is not None], float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float("nan")


def one(job):
    scenario, mech, seed, exponent = job
    path = OUT / "runs" / f"{scenario}_{mech}_x{exponent}_{seed}.json"
    if not path.exists():
        over = {} if exponent == 2.7 else {"path_loss_exp": exponent}
        log = run_scenario(scenario, mech, N, seed, steps=STEPS, fidelity="high", overrides=over)
        s = log.summary()
        s["accuracy_last10"] = mean([r["accuracy"] for r in log.rows[-10:]])
        for k in MEAN_KEYS:
            s[k] = mean([r[k] for r in log.rows])
        for cls in ("scout", "worker", "gateway"):
            s[f"battery_used_{cls}_j"] = float(sum(r[f"battery_used_{cls}_j"] for r in log.rows[-1:]))
        s["soc_end"] = log.rows[-1]["soc_mean"]
        s["end_time_s"] = log.rows[-1]["end_time_s"]
        s["camera_class"] = log.rows[-1]["camera_class"]
        path.write_text(json.dumps(s, default=float))
    return scenario, mech, exponent, json.loads(path.read_text())


def write_table(groups):
    rows = []
    for (scenario, mech, exponent), runs in sorted(groups.items()):
        cams = [""] + (["scout", "worker"] if mech == "split" else [])
        for cam in cams:
            sel = [r for r in runs if not cam or r["camera_class"] == cam]
            if not sel:
                continue
            numeric = [{k: v for k, v in r.items() if k != "camera_class"} for r in sel]
            agg = aggregate(numeric)
            row = {"scenario": scenario, "mechanism": mech, "path_loss_exp": exponent,
                   "camera_class": cam or "all", "seeds": len(sel)}
            for k in ("success_rate", "accuracy", "accuracy_last10", "baseline_accuracy",
                      "false_positive_rate", "latency_p50_s", "participating", "soc_end",
                      "end_time_s", *MEAN_KEYS):
                v = agg.get(k, {})
                row[k], row[k + "_ci95"] = v.get("mean"), v.get("ci95")
            rows.append(row)
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    jobs = [(s, m, k, 2.7) for s in SCENARIOS for m in MECHANISMS for k in SEEDS]
    jobs += [(s, m, k, 2.3) for s in EXPONENT_CASES for m in MECHANISMS for k in SEEDS]
    groups = {}
    with ProcessPoolExecutor(2) as pool:
        for i, (scenario, mech, exponent, summary) in enumerate(pool.map(one, jobs), 1):
            groups.setdefault((scenario, mech, exponent), []).append(summary)
            if i % 20 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    write_table(groups)
    (OUT / "run_manifest.json").write_text(json.dumps(
        {"seeds": list(SEEDS), "n_drones": N, "steps": STEPS, "fidelity": "high",
         "command": "python analysis/results_hifi.py"}) + "\n")
    print("done", len(jobs))
