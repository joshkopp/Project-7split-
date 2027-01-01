import csv
import math
import warnings

import numpy as np
import pytest

from swarm_sim.entities import StepRecord, make_swarm
from swarm_sim.metrics import MetricsLog, aggregate, plot_load_vs_size


class Net:
    total_bytes = 500


def make_log(n_steps=4):
    swarm = make_swarm(40, np.random.default_rng(0))
    log = MetricsLog({"scenario": "baseline", "seed": 0})
    for i in range(n_steps):
        if i == 2:
            swarm.fail(range(10))
            swarm[20].consume(100.0)
        log.add(StepRecord(t=float(i), mechanism="split", success=i != 2,
                           latency_s=float("nan") if i == 2 else 0.1 * (i + 1),
                           energy_j=2.0, bytes=100, accuracy=0.8,
                           recovery_time_s=1.5 if i == 3 else float("nan")),
                swarm, Net())
    return log, swarm


def test_rows_and_summary():
    log, swarm = make_log()
    assert log.rows[0]["alive_fraction"] == 1.0
    assert log.rows[-1]["alive_fraction"] == 0.75
    cls = swarm[20].cls
    count = sum(d.cls == cls for d in swarm.drones)
    assert log.rows[-1][f"energy_used_{cls.value}_j"] == pytest.approx(100.0 / count)
    s = log.summary()
    assert s["success_rate"] == 0.75
    assert s["latency_p50_s"] == pytest.approx(0.2)
    assert s["total_bytes"] == 400 and s["network_total_bytes"] == 500
    assert s["total_energy_j"] == 8.0
    assert s["recovery_time_s"] == 1.5 and s["n_recoveries"] == 1
    assert math.isnan(s["false_positive_rate"])


def test_empty_and_all_nan_are_silent(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        empty = MetricsLog({})
        assert math.isnan(empty.summary()["accuracy"])
        agg = aggregate([empty.summary(), empty.summary()])
    assert agg["accuracy"]["n"] == 0
    empty.to_csv(tmp_path / "e.csv")
    empty.plot_dashboard(tmp_path / "e.png")


def test_aggregate_ci():
    a = aggregate([{"x": 1.0, "name": "a"}, {"x": 3.0}, {"x": float("nan")}])
    assert a["x"]["mean"] == 2.0 and a["x"]["n"] == 2
    assert a["x"]["ci95"] == pytest.approx(12.706, rel=1e-3)
    assert "name" not in a
    assert math.isnan(aggregate([{"x": 1.0}])["x"]["ci95"])


def test_outputs(tmp_path):
    log, _ = make_log()
    log.to_csv(tmp_path / "sub" / "run.csv")
    with open(tmp_path / "sub" / "run.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and rows[0]["scenario"] == "baseline"
    log.plot_dashboard(tmp_path / "dash.png")
    agg = aggregate([log.summary(), log.summary()])
    plot_load_vs_size({40: agg, 100: agg}, tmp_path / "load.png")
    assert (tmp_path / "dash.png").stat().st_size > 0
    assert (tmp_path / "load.png").stat().st_size > 0
