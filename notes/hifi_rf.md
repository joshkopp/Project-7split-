# rf (high-fidelity radio, jamming, mesh)

Files: `swarm_sim/rf.py`; additions at the end of `jamming.py` and `comm.py` (append-only, low fidelity unchanged).
Link-level only: no waveforms, protocols or real equipment. "Assumption" means a modelling choice, not a measurement.
All radio parameters live in `rf.RadioParams`, each with a plausible range. Pass `params=` to `HighFidelityMesh` to change them.

## Models
| Part | Formula | Source |
|---|---|---|
| Free space | 20log10(4 pi d f / c) | Friis |
| Two-ray | direct + ground ray with reflection -1; tends to 40log10 d - 20log10(ht hr) | textbook |
| Log-distance (default) | free space at 1 m + 10 n log10 d; n = 2.7 clear, 3.5 blocked | textbook form; exponents assumed |
| Low altitude | 10a log10 d + b + 10g log10 f_GHz; clear (2.12, 29.2, 2.11), blocked (4.00, 10.2, 2.36) | ITU-R P.1411-9, eq. 1 and table 4. Fitted for street level up to 660 m, so air-to-air use is an extrapolation |
| Rain | k R^a dB/km, interpolated 2-30 GHz | ITU-R P.838-2 table (superseded by -3). Under 0.02 dB/km at 2.4 GHz |
| Shadowing | Gaussian in dB, 3 dB clear / 7 dB blocked, correlation exp(-moved/30 m) | exponential correlation model (Gudmundson); values assumed |
| Fading | Rician K = 9 dB clear, Rayleigh blocked; constant in a packet, independent between packets | textbook; K assumed |
| Antennas | isotropic, or parabolic lobe min(12(angle/beamwidth)^2, 25 dB) | common sector-antenna approximation |
| Noise | -174 dBm/Hz + 10log10 B + 7 dB | textbook; noise figure assumed |
| BER | BPSK Q(sqrt(2g)), QPSK Q(sqrt g), DBPSK exp(-g)/2, 16/64-QAM nearest neighbour; g = Es/N0 | textbook |
| PER | 1-(1-BER)^(8n); coding gain (3 dB) shifts the SNR | independent bit errors; gain assumed |
| Queues | M/M/1, M/D/1, M/G/1 (Pollaczek-Khinchine) | textbook |
| J/S | both link budgets + 10log10(share of jammer power in the receiver band) | textbook |

Es/N0 = SNIR in the 2 MHz channel + 10log10(channel bandwidth / symbol rate): +12 dB at 250 kbit/s, +3 dB at 2 Mbit/s.

## Mesh
- `loss` on an edge: a 1024-byte packet or its acknowledgement is lost, averaged over fading, worse direction. Edges need loss < 0.5. Up to 4 tries per packet.
- Three channels 5 MHz apart; each packet lands on one at random. Spot and sweep hit only some packets hard, so loss is the mix of hit and clean packets.
- Hidden-node interference: power from drones the sender cannot hear (-85 dBm), weighted by their airtime in the previous step.
- Airtime: a message is booked against everyone its sender or receiver can hear (3 channels x 0.85 x dt) and against both radios (0.85 x dt). It fails if it does not fit, or would take longer than dt. Nothing carries over.
- Wait per packet: M/G/1 mean at the larger of this step's load so far and the previous step's. The sender's own traffic is excluded; relays of the same message still count, which is slightly pessimistic.
- Every drone sends one 48-byte beacon per second. Beacons use airtime but are not in `total_bytes` or the energy.
- Backhaul: 1 Mbit/s TDMA shared by all gateways, 0.1 s frame, 0.6 s delay, 20 dB clear margin. A jammer enters through the sidelobes (-13 dBi) of an upward antenna.

- Heights: `alt_m` is the absolute z. Without it a drone sits 30 m (a jammer 2 m) above the terrain. `env=None` is flat and clear.
- Pairs below the noise even on a clear path skip the terrain check and count as blocked.

## Clear-channel link range (PER 10%, 1024 bytes, m)
| Class | n = 2.7, median | n = 2.7, 10 dB margin | n = 2.3, 10 dB margin | blocked, median | low-fidelity limit |
|---|---|---|---|---|---|
| scout | 421 | 179 | 442 | 70 | 120 |
| worker | 457 | 195 | 487 | 75 | 180 |
| gateway | 590 | 252 | 658 | 91 | 200 |

The clear exponent is the most sensitive assumption. 2.7 matches the low-fidelity model and, with a 10 dB margin, its range limits.
It is at the high end for air-to-air links; free space (2.0) would put nearly every drone in range of every other. Sweep it before drawing conclusions about connectivity.

## Limits
- The two-ray model uses z as height above flat ground, so it does not suit hilly terrain.
- Interference is treated as Gaussian noise. No multipath delay spread, Doppler, capture effect or adaptive rate.
- CSMA is a fixed efficiency plus a mean wait, so there are no random queue tails and no explicit collisions.
- Offered load is known only as calls arrive, so sends early in a step see the previous step's load.
- The jammer path has no shadowing or fading. The backhaul margin is fixed and ignores rain.
- `NavigationOffset` is only an abstract position/clock error inside a radius. Nothing uses it yet.

## Runtime (one core, 200 drones)
`update` takes about 20 ms with `env=None` and 57 ms with the real terrain check, so 60 steps cost 1-4 s.
