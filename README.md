# Project-7split-

An academic simulation of how a civilian drone swarm (framed as search for a lost
hiker) keeps running distributed AI when links degrade or drones fail. It compares
three mechanisms: federated learning, split inference and ensemble detection.

## Scope limits

- Non-weaponized and civilian only. No targeting, engagement, interception or
  weapon effects.
- No interfaces to real drones, radios or command-and-control systems.
- All data is synthetic. The detection task is a binary "is a lost hiker in this
  small image patch" problem.
- Interference is an abstract model for resilience study, not a description of any
  real device or technique. The adversarial scenario uses synthetic noise only.
- Results describe this model. They are not evidence about real hardware, radio
  environments or search performance.

## Energy and latency are modelled, not measured

Every energy, latency, loss and byte figure is computed from the assumptions below.
All physical constants are chosen modelling assumptions. Nothing was measured or
calibrated against hardware.

## Model assumptions

Drone classes (`swarm_sim/entities.py`, `SPECS`):

| Property | Scout | Worker | Gateway |
|---|---|---|---|
| Compute (FLOP/s) | 5e7 | 1e9 | 5e8 |
| Battery (J) | 20,000 | 80,000 | 120,000 |
| Comm range (m) | 120 | 180 | 200 |
| Sensor range (m) | 80 | 100 | 0 |
| Compute energy (J/FLOP) | 2e-9 | 5e-10 | 8e-10 |
| Transmit energy (J/byte) | 2e-6 | 1e-6 | 1e-6 |
| Receive energy (J/byte) | 1e-6 | 5e-7 | 5e-7 |
| Transmit power (dBm) | 10 | 20 | 23 |
| Bandwidth (bit/s) | 250e3 | 2e6 | 2e6 |
| Camera | yes | yes | no |
| Backhaul terminal | no | no | yes |

Swarm and motion:

- Default class mix is 50% scout, 40% worker, 10% gateway, with at least one
  worker and one gateway.
- Flat 2-D square area of side `100 * sqrt(n)` m, so density stays constant as the
  swarm grows.
- Start positions are uniform random. Each drone flies at a default 3 m/s in a
  random direction and bounces off the boundary.
- A drone whose battery runs out is disabled. Moving a drone draws no energy
  (`Swarm.step`), so battery figures are not flight endurance.

Network (design contract, `notes/CONTRACT.md`):

- Two drones are linked when within both comm ranges and packet loss is below 0.9.
- Path loss is a simple log-distance model.
- Routes minimize expected latency, with up to 3 tries per hop.
- Backhaul is available at gateways only, with latency of about 0.6 s plus
  transfer time. It resists interference but can be degraded.

Reproducibility: randomness comes from separate seeded generators for swarm,
comm, AI and scenario (`entities.rng_streams`).

## High fidelity

```bash
python -m swarm_sim.main --scenario baseline --mechanism split --n_drones 60 --seed 1 --fidelity high
python analysis/sensitivity.py
```

Adds 6-DOF flight, wind, terrain, LiPo batteries, SNR-based links with a shared channel,
camera sensing and thermal compute limits. Steps are 5 s. Environment presets and hardware
profiles are in `config/`. See `VALIDATION.md`. `--fidelity low` (default) is unchanged.

## Scenarios

- `baseline`
- `jammed_backhaul`
- `node_loss`: 10-30% of drones fail mid-run
- `heterogeneous`
- `adversarial`: synthetic noise
- `interference`: a 35 dBm, 20 MHz barrage interferer at the area centre (the
  power is an arbitrary choice; `analysis/validate.py` sweeps it)

## How to run

Python 3.11 or newer (tested on 3.13).

```bash
pip install -r requirements.txt
python -m swarm_sim.main --scenario baseline --mechanism split --n_drones 60 --seed 1
python -m swarm_sim.main --scenario all --mechanism all --n_drones 100 --seed 1 --seeds 5
python -m swarm_sim.main --scenario baseline --mechanism split --sizes 40 80 120 160 200 --seed 1 --seeds 5
pytest
```

| Option | Meaning |
|---|---|
| `--scenario` | one of the scenarios above, or `all` |
| `--mechanism` | `federated`, `split`, `ensemble` or `all` |
| `--n_drones` | 40 to 200 |
| `--sizes` | instead of `--n_drones`: several sizes, plus a load-vs-size plot |
| `--seed` | first random seed (0 or more) |
| `--steps` | steps per run, default 60 |
| `--seeds` | number of consecutive seeds, default 1 |
| `--out` | output directory, default `out/` |

Each run writes a CSV and a dashboard PNG. Each scenario and mechanism pair also
writes a `_summary.json` with the aggregate over seeds (mean and 95% confidence
interval), which is also printed. Unavailable values appear as `null`.

## Simplifications

- Idealized sensing: synthetic 16x16 patches; no camera geometry, occlusion model
  or localization error. Positions are known exactly.
- Radio: log-distance path loss only. No multipath, fading, shadowing, antenna
  patterns or terrain.
- Interference: rectangular spectrum, constant power, logistic loss curve. No
  adaptation by either side.
- **No shared-medium contention.** Transfers never queue behind each other, so
  latency under load is optimistic. Federated learning asks for 2-6 s of airtime
  per 1 s step.
- Failures are instantaneous and permanent. Fault detection takes a fixed 0.5 s,
  which makes up most of the measured recovery time.
- Motion is 2-D constant speed with wall bounces, and costs no energy.

## Checking and results

`python analysis/validate.py` (model checks) and `python analysis/results.py`
(20 seeds per scenario and mechanism). See `RESULTS.md`, and `RESULTS_HIFI.md` for high fidelity.

## Known limitations (read before quoting results)

- A federated round takes several modelled seconds but counts as one 1 s step;
  drones do not move during it.
- In `adversarial`, federated clients train on noisy data and the centralized
  reference does not, so the two are not a like-for-like comparison.
- Summary accuracy for federated learning averages every round, including the
  untrained early ones. Use the per-round CSV for final accuracy.
- `jammed_backhaul` is a random-drop and delay wrapper on the backhaul, not the
  interferer model. Use `interference` for that.
- `jammed_backhaul` does not affect split or ensemble, which never use backhaul.
- Split inference is slower than one worker without a compute cap. It helps only
  because each drone is limited to 30 ms of compute per frame.
- Random node loss rarely hits the 2-3 drone split chain, so recovery time needs
  many seeds.
- The split camera is drawn at random and replaced only if it dies.
- Do not compare accuracy between mechanisms: their input noise differs.
- Ensemble picks the best covered of 8 random spots, so participation is
  optimistic. Its accuracy covers only steps that reached a quorum.
- Test patches are half positives; report the false-positive rate as well.
- Model settings were tuned on seeds 100-103, after a first look at seeds 0-2.
- The mesh is sometimes partitioned even without jamming, especially at 40 drones.
