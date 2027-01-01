"""Every scenario x mechanism on 20 fresh seeds (1000-1019, never used for tuning).

Run: python analysis/results.py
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


def one(job):
    scenario, mech, seed = job
    log = run_scenario(scenario, mech, N, seed, steps=STEPS)
    if seed == SEEDS[0] and scenario in ("node_loss", "interference"):
        log.plot_dashboard(f"results/{scenario}_{mech}.png")
    s = log.summary()
    tail = [r["accuracy"] for r in log.rows[-10:] if np.isfinite(r["accuracy"])]
    s["accuracy_last10"] = float(np.mean(tail)) if tail else float("nan")
    return scenario, mech, s


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    jobs = [(s, m, k) for s in SCENARIOS for m in MECHANISMS for k in SEEDS]
    groups = {}
    with ProcessPoolExecutor(2) as pool:
        for scenario, mech, summary in pool.map(one, jobs):
            groups.setdefault((scenario, mech), []).append(summary)
    keys = ("accuracy_last10", "accuracy", "baseline_accuracy", "false_positive_rate",
            "latency_p50_s", "success_rate", "total_bytes",
            "participating", "n_recoveries", "recovery_time_s")
    rows = []
    for (scenario, mech), summaries in groups.items():
        agg = aggregate(summaries)
        row = {"scenario": scenario, "mechanism": mech}
        for k in keys:
            if k in agg:
                row[k], row[k + "_ci95"] = agg[k]["mean"], agg[k]["ci95"]
        rows.append(row)
    with open("results/summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    Path("results/run_manifest.json").write_text(json.dumps(
        {"seeds": list(SEEDS), "n_drones": N, "steps": STEPS, "command": "python analysis/results.py"}) + "\n")
    for r in rows:
        print(r["scenario"], r["mechanism"], " ".join(
            f"{k}={r[k]:.3f}±{r[k + '_ci95']:.3f}" for k in keys if k in r and k != "total_bytes"),
            f"kB={r.get('total_bytes', 0) / 1e3:.0f}")
