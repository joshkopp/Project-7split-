# Who is working on what

| Agent | Model | Files | State |
|---|---|---|---|
| lead | Sonnet | verification, results, commits | done: 72 tests pass, results in RESULTS.md |
| ai | Opus | ai_distributed.py, tests/test_split.py, tests/test_federated.py | done |
| comm | Sonnet | comm.py, tests/test_comm.py | done, 10 tests pass |
| jamming | Sonnet | jamming.py, tests/test_jamming.py | done, 13 tests pass |
| scenarios | Sonnet | scenarios.py, tests/test_scenarios.py | done, tests run on real modules |
| metrics | Sonnet | metrics.py, tests/test_metrics.py | done, 4 tests pass on synthetic records |
| cli | Sonnet | main.py, README.md | done |
| reviewer | Opus | read-only review | done: 8 findings, main 4 fixed, rest documented |

## High-fidelity round

| Agent | Model | Part | State |
|---|---|---|---|
| flight | Opus | environment, physics, battery | done |
| rf | Opus | rf, jamming, hi-fi mesh | done |
| sense | Sonnet | sensing, compute | done |
| tools | Sonnet | metrics, CLI, presets, sweeps | done |
| lead | Sonnet | integration, VALIDATION.md | done |

- Lead: 20-seed high-fidelity results (RESULTS_HIFI.md) and sensitivity sweeps rerun on the fixed model.
