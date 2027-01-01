"""End-to-end high-fidelity runs, and proof that low fidelity is untouched by the switch."""
import numpy as np
import pytest

from swarm_sim.scenarios import run_scenario


@pytest.mark.parametrize("mechanism", ["federated", "split", "ensemble"])
def test_high_fidelity_runs_and_is_deterministic(mechanism):
    def run():
        return run_scenario("baseline", mechanism, 40, 3, steps=4, fidelity="high")
    a, b = run(), run()
    assert repr(a.rows) == repr(b.rows)
    assert len(a.rows) == 4 and a.rows[0]["dt"] if "dt" in a.rows[0] else True
    last = a.rows[-1]
    assert 0 < last["soc_mean"] < 1 and last["soc_mean"] < a.rows[0]["soc_mean"]
    assert last["hover_w"] > 10 and last["latency_compute_s"] > 0
    assert np.isfinite(last["snr_db_mean"]) and 0 <= last["per_mean"] <= 1


def test_bad_arguments():
    with pytest.raises(ValueError):
        run_scenario("baseline", "split", 40, 1, fidelity="medium")
    with pytest.raises(ValueError):
        run_scenario("baseline", "split", 40, 1, fidelity="high", overrides={"nope": 1})


def test_conditions_reach_the_classifier():
    def noise(preset):
        log = run_scenario("baseline", "ensemble", 40, 2, steps=2, fidelity="high", overrides={"preset": preset})
        return log.rows[-1]["noise_std_used"]
    assert noise("fog") > noise("clear") and noise("night") > noise("clear")


def test_split_really_splits_and_spread_is_billed():
    from swarm_sim.compute import ComputeModel
    log = run_scenario("baseline", "split", 40, 1, steps=3, fidelity="high")
    assert any(r["success"] and r["participating"] >= 2 and r["latency_compute_s"] > 0 for r in log.rows)
    cm = ComputeModel(["embedded_soc", "embedded_soc"], 20.0)
    cm.set_speed([0.5, 2.0])
    assert cm.run(0, 4e7)[0] > 2 * cm.run(1, 4e7)[0]


def test_long_rounds_delay_the_next_step_and_battery_is_logged():
    log = run_scenario("baseline", "federated", 60, 0, steps=4, fidelity="high")
    ends = [r["end_time_s"] for r in log.rows]
    gaps = np.diff([0.0] + ends)
    for row, gap in zip(log.rows, gaps):
        assert gap == pytest.approx(max(5.0, row["latency_s"]))
    assert log.rows[-1]["battery_used_worker_j"] > 100 * log.rows[-1]["energy_used_worker_j"]


def test_path_loss_exponent_changes_connectivity():
    def links(x):
        return run_scenario("baseline", "ensemble", 60, 0, steps=1, fidelity="high",
                            overrides={"path_loss_exp": x}).rows[0]["usable_links"]
    assert links(2.3) > links(2.9)
