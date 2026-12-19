[Nvidia6G](../README.md) / Experiments

# Experiment map

Each folder records one step in the same simulator. Start with the question you want to investigate. The HTML files in `demo/` are self-contained. For development, keep the full checkout because later experiments import earlier modules.

| Phase | Question | Start here | Evidence |
|:--|:--|:--|:--|
| [01 · Scheduling](phase01/README.md) | Which user should receive the next slot? | [Gymnasium environment and PPO](phase01/scheduler.py) | [Original policy on the NR link](phase02/results/results_phase1_on_phase2.csv) |
| [02 · NR downlink](phase02/README.md) | How does a failed block affect scheduling? | [Link adaptation](phase02/downlink.py) | [Synthetic channels](phase02/results/results_phase2.csv) |
| [03 · Ray tracing](phase03/README.md) | What happens as pedestrians move behind buildings? | [Junction replay](phase03/demo/junction_live.html) | [Street canyon](phase03/results/results_phase3.csv) |
| [04 · Interference](phase04/README.md) | What does frequency reuse cost three cells? | [Shared and isolated bands](phase04/demo/phase4.html) | [Metrics](phase04/results/phase4_metrics.csv) |
| [05 · Power](phase05/README.md) | Can neighbors help by reducing transmit power? | [Cooperative MAPPO](phase05/demo/phase5.html) | [Metrics](phase05/results/phase5_metrics.csv) |
| [06 · Beamforming](phase06/README.md) | Which beams work well together? | [Coordinated 8 × 2 MIMO](phase06/demo/phase6.html) | [Metrics](phase06/results/phase6_metrics.csv) |
| [07 · MU-MIMO](phase07/README.md) | When can two users share a site and slot? | [Six simultaneous streams](phase07/demo/phase7.html) | [Metrics](phase07/results/phase7_metrics.csv) |
| [08 · Massive MIMO](phase08/README.md) | Can 64 antennas separate eight users per site? | [24 simultaneous streams](phase08/demo/phase8.html) | [Metrics](phase08/results/phase8_metrics.csv) |
| [09 · Traffic and QoS](phase09/README.md) | Which packets meet their deadlines under imperfect CSI? | [Adaptive MAPPO](phase09/demo/phase9.html) | [Metrics](phase09/results/phase9_metrics.csv) |

## Inside a phase

| Location | Contents |
|:--|:--|
| `*.py` | Simulation, channel generation, training and video export modules where applicable |
| `models/` | Trained policies used by the experiments |
| `data/` | Exported replay data and channel caches |
| `results/` | Metrics, training histories and per-slot logs |
| `web/` | Browser engine, HTML template and scene assets |
| `demo/` | Standalone replay, video and screenshots |

## Rebuild dependencies

Run commands from the repository root. [paths.py](paths.py) resolves built-in assets relative to the source tree. Explicit command-line paths are relative to your working directory.

- **01–03** share the scheduler and Sionna downlink. Phase 3 supplies the Junction geometry, policy and projection used in the multi-cell experiments.
- **04–05** share the site layout and associations. Phase 5 generates its own training routes and full-tone responses with `python -m phases.phase05.radio`.
- **06–07** share the 8 × 2 channel cache from `python -m phases.phase06.radio` (2.8 GB). Phase 7 reads the coordinated phase 6 power history.
- **08–09** share the 64 × 2 cache from `python -m phases.phase08.radio` (7.4 GB). Run `python -m phases.phase09.radio` before evaluating phase 9 to create the pilot and calibration tables.

These large caches stay local. The bundled replays and Node.js checks use the committed exports. Follow the individual guides before retraining or regenerating results, as those operations can overwrite saved experiments.
