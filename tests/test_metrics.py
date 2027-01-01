import csv
import importlib.util
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from swarm_sim.entities import StepRecord, make_swarm
from swarm_sim.metrics import MetricsLog, aggregate, convergence_round, plot_load_vs_size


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


def _record(i, mechanism="federated", accuracy=0.5, baseline=1.0):
    return StepRecord(t=float(i), mechanism=mechanism, success=True, latency_s=0.1,
                      accuracy=accuracy, baseline_accuracy=baseline)


def test_extra_columns(tmp_path):
    swarm = make_swarm(40, np.random.default_rng(0))
    log = MetricsLog({"scenario": "baseline"})
    for i, acc in enumerate((0.5, 0.85, 0.9, 0.7)):
        log.add(_record(i, accuracy=acc), swarm, None,
                extra={"per_mean": 0.1 * i, "soc_mean": 1 - 0.1 * i, "soc_min": 0.9 - 0.1 * i,
                       "detect_range_m": float("nan")})
    s = log.summary()
    assert s["per_mean"] == pytest.approx(0.15)
    assert s["soc_mean"] == pytest.approx(0.7) and s["soc_min"] == pytest.approx(0.6)
    assert math.isnan(s["detect_range_m"])
    assert s["convergence_round"] == 3.0
    log.to_csv(tmp_path / "h.csv")
    with open(tmp_path / "h.csv") as f:
        assert float(list(csv.DictReader(f))[1]["per_mean"]) == pytest.approx(0.1)
    log.plot_physics(tmp_path / "phys.png")
    assert (tmp_path / "phys.png").stat().st_size > 0


def test_no_extra_keeps_columns_and_summary():
    log, _ = make_log()
    assert "convergence_round" not in log.summary()
    assert "per_mean" not in log.summary() and "per_mean" not in log.rows[0]


def test_extra_may_not_overwrite():
    swarm = make_swarm(40, np.random.default_rng(0))
    with pytest.raises(ValueError):
        MetricsLog({}).add(_record(0), swarm, None, extra={"accuracy": 1.0})


def test_convergence_never():
    assert math.isnan(convergence_round([{"accuracy": 0.5, "baseline_accuracy": 0.9}]))
    assert math.isnan(convergence_round([{"accuracy": float("nan"), "baseline_accuracy": 0.9}]))


def _sensitivity():
    path = Path(__file__).resolve().parents[1] / "analysis" / "sensitivity.py"
    spec = importlib.util.spec_from_file_location("sensitivity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sensitivity_flags_and_outputs(tmp_path):
    sens = _sensitivity()
    swarm = make_swarm(40, np.random.default_rng(0))

    def fake_run(name, mechanism, n, seed, steps, fidelity, overrides):
        assert fidelity == "high"
        log = MetricsLog({})
        power = overrides["jammer_dbm"]
        for i in range(steps):
            # PER falls as the jammer gets stronger, and reaches an impossible 1.2.
            log.add(_record(i), swarm, None, extra={"per_mean": 1.2 - power / 100,
                                                    "snr_db_mean": -power})
        return log

    flags = sens.run_sweeps(fake_run, ["jammer_dbm"], "split", [0], 2, tmp_path)
    found = {(f["severity"], f["key"]) for f in flags}
    assert ("nonphysical", "per_mean") in found      # out of range
    assert ("suspicious", "per_mean") in found       # wrong trend
    assert ("suspicious", "snr_db_mean") not in found
    assert (tmp_path / "sensitivity.csv").stat().st_size > 0
    assert (tmp_path / "sensitivity_jammer_dbm.png").stat().st_size > 0


def test_environment_presets():
    path = Path(__file__).resolve().parents[1] / "config" / "environment.json"
    presets = json.loads(path.read_text())["presets"]
    assert {"clear", "windy", "rain", "fog", "night"} <= set(presets)
    used = {o["preset"] for _, points in _sensitivity().SWEEPS.values() for _, _, o in points}
    assert used <= set(presets)
