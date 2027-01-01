# ai agent: ai_distributed.py

State: done. Tests: tests/test_split.py (split + ensemble + real-mesh check), tests/test_federated.py.
Helper: tests/fake_network.py (lossless, range-limited network).

## Design
- Data: synthetic 16x16 patches, 4 terrains, balanced classes. A real search has far fewer positives, so read the false positive rate too.
- Federated: one round per step. 12 clients sampled from all alive camera drones, client -> nearest gateway -> coordinator gateway (mesh, else backhaul up + down). Sample-weighted average. Nobody contributes: success=False, model unchanged, accuracy of the old model still reported. No gateway: a worker takes over.
- Split: 256-patch frame, 5-unit CNN, each drone gives 30 ms of compute per frame, chain of 2-3, lowest estimated latency. 8-bit activations on links. Recovery = detection timeout 0.5 s + replan 0.05 s + weight transfer + any earlier steps without a chain.
- Ensemble: up to 7 cameras covering one scene, mean of logits, quorum 2. `noise_correlation` (default 0.5) is the shared share of view-noise variance; measured error correlation is in `last_info["error_correlation"]`. Baseline = mean accuracy of the same voters alone.
- Options go through `make_mechanism(name, swarm, network, rng, **options)`.

## Caveats
- Federated rounds take about 6-9 s modelled latency at 60 drones (12.5 s at 200, one seed) but are one step; drones do not move during a round.
- The federated baseline is trained on clean pooled data, while clients train on noisy inputs in `adversarial`. Beating the baseline there is a training-data difference, not a benefit of federation.
- Split is slower than one worker without a compute cap (42 ms). It pays off only because of the per-drone cap.
- Ensemble picks the best covered of 8 random spots, so participation is optimistic versus a random spot.
- Ensemble accuracy is NaN on steps without quorum, so means cover successful steps only.
- Split and ensemble never use backhaul, so `jammed_backhaul` does not affect them unless the mesh is hit.
- Hyperparameters were tuned on seeds 100-103, after a first look at seeds 0-2 showed undertrained models.
