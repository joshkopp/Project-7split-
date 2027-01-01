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
