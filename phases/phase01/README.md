[Nvidia6G](../../README.md) / [All phases](../README.md)

# Phase 1 · Single-cell scheduling

The [scheduler](scheduler.py) chooses one user per slot. Its shared policy scores each user from the estimated SINR, recent throughput, last decoding feedback and time since service. The comparison includes round-robin, Max-C/I and proportional fair scheduling.

The [original PPO weights](models/policy.pt) are preserved. The shared simulator now uses the [phase 2 downlink](../phase02/downlink.py). To evaluate the original policy on that link, run this command from the repository root after [installing dependencies](../../README.md#reproduce).

```sh
python -m phases.phase01.scheduler --evaluate phases/phase01/models/policy.pt --results replay.csv
```

[Saved comparison](../phase02/results/results_phase1_on_phase2.csv) · [Next experiment](../phase02/README.md)
