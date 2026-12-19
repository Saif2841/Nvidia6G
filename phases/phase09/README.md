[Nvidia6G](../../README.md) / [All phases](../README.md)

# Phase 9 · AI-Native Network

[Offline simulation](demo/phase9.html) · [20-second video](demo/phase9.mp4) · [Results](results/phase9_metrics.csv) · [Energy sensitivity](results/phase9_energy.csv) · [Trained actor and critic](models/phase9_mappo.pt)

![MAPPO controlling three massive MIMO sites during a traffic peak](demo/phase9.png)

## Explore the replay

Download the HTML and open it in a browser. **Inspect peak** pauses at 7.500 s on a scheduled user close to its deadline. At that instant the MAPPO run has 1,226 packets queued before service. Switch between **MAPPO**, **Fixed 8** and **Ideal CSI** without moving the clock. Click the traffic timeline to jump 500 ms into any interval.

- Select a site to isolate its links. A card shows the current radio profile, active streams, capacity, total transmit power and relative antenna power. Idle sites send no data. Click a user ID to inspect the displayed decision. A red dot marks a failed transport block. A red ring marks an active user at or above 80% of its deadline.
- The user panel shows pre-service queue size and the oldest packet's age, including this slot. SINR shows the expected value followed by the realized value for the latest transmission. Hover for the time since service. The service table counts resolved packets since the start. P95 is the 95th percentile of completed packet delays. Expired packets affect the on-time share and are excluded from delay percentiles.
- The chart shows a two-second history of rolling 100 ms useful rates. The dashboard counts only fully delivered, on-time packets. The network totals, modeled watts and accumulated joules cover all three sites. Real-time playback samples decisions every 250 slots and at handovers. Pause or step for an exact 1 ms decision. CSV slots start at zero.
- Decisions are recorded in Python. The offline JavaScript engine reconstructs all queue counters, delays, P95 and energy from the exported run.

## Paired evaluation

All runs share the same 100 pedestrians, three 64-port sites, 44 handovers, 1.8 MHz band, traffic seed 904, per-user decoding draws (seed 905) and phase 8 ray-traced channels. The two imperfect modes share the same CSI errors. Each policy maintains independent queues and link feedback.

| Policy | Delivered Mbps | On time | Mean delay | P95 | Electrical energy | Mbit/J |
|---|---:|---:|---:|---:|---:|---:|
| [MAPPO](results/phase9_adaptive.csv) | 46.828 | 83.42% | 34.51 ms | 99 ms | 1,461.20 J | 0.641 |
| [Fixed 8](results/phase9_fixed.csv) | 46.788 | 83.36% | 34.49 ms | 99 ms | 1,507.24 J | 0.621 |
| [MAPPO with ideal CSI](results/phase9_ideal.csv) | 57.313 | 98.42% | 8.78 ms | 40 ms | 1,393.77 J | 0.822 |

The adaptive run completed 224,112 of 268,658 packets on time, 158 more than Fixed 8. The 0.06 percentage point difference is small. The ideal run gives the same actor perfect channel information, which also changes its decisions. All measurements describe one walk and one evaluation workload. The phase 8 full-buffer rate is not comparable to deadline-constrained packet goodput.

| Service | Packet | Deadline | Arrivals | Expired with MAPPO | On time | P95 delivered |
|---|---:|---:|---:|---:|---:|---:|
| Gaming | 1,200 bits | 8 ms | 54,736 | 1,219 | 97.77% | 7 ms |
| Video | 6,000 bits | 40 ms | 124,078 | 29,098 | 76.55% | 40 ms |
| Web | 4,000 bits | 100 ms | 89,844 | 14,229 | 84.16% | 100 ms |

### Energy model and sensitivity

The [energy audit](energy.py) verifies every slot against the exported site actions. An active site consumes an assumed 7 W base load, 0.14 W per RF chain, 1.8 W per transmitting stream, 0.65 W per provisioned but unused stream and radiated power divided by 32% amplifier efficiency. An idle site consumes 3 W. Radiated power is included through amplifier input. These are illustrative engineering assumptions. They exclude backhaul, training, cooling, transition costs and device power.

The estimated 3.05% electrical saving depends on the cost of reserving unused processing capacity. Setting that cost to zero with the same decisions gives 1,435.99 J for MAPPO and 1,435.54 J for Fixed 8. The saving disappears. Radiated data energy alone falls from 0.531 J to 0.401 J. A hardware power trace would be needed to claim an electrical saving in deployment.

## Implementation

- [Packet simulation](simulation.py). Users have persistent per-user FIFO queues through handovers. Gaming generates periodic packets with jitter, video produces bursts every 33 ms, and web uses bursts separated by random gaps. Seven load intervals cover light traffic, surges and recovery. Admissions stop early enough for each class's last packet to reach its deadline. An ACK advances up to one packet by the available NR payload. A NACK retains the fragment for a future attempt. At the end of the deadline slot, incomplete packets expire, including previously sent fragments. There is no HARQ combining. Latency covers the simulated downlink queue and transmission only.
- [Radio model](radio.py). Estimated transmitter CSI is the projected complex channel plus circular Gaussian error with target NMSE of −24, −18 or −12 dB depending on the interval. The receiver combiner, association and reference pilots remain ideal. Coordinated regularized zero forcing uses the estimated matrix and an uncertainty penalty. Predicted SINR includes expected residual leakage. The predictor and per-user outer-loop margin select the MCS. The true channel evaluates the selected weights and Sionna transport block error probability. Perfect CSI is a diagnostic reference.
- [Adaptive MAPPO](mappo.py). Each site computes an action every millisecond using active queues, queued bits, worst normalized delay, urgent and video user counts, CSI quality, recent failures and two neighbor load reports. Eco, Balanced and Boost allow up to 2, 5 and 8 streams at 0, 5 and 10 dBm respectively. Only backlogged users are scheduled. Within each site, normalized delay and a gaming bonus take priority, with a small contribution from the frozen PPO rank. Available power is shared equally. Fixed 8 always requests Boost. The learned actor adapts to observations during replay generation with fixed weights.
- **Training.** A shared actor and centralized critic train using the existing clipped MAPPO update and a common reward for completed packets and useful bits with penalties for backlog, age, expiry and modeled power. A fast surrogate uses 33 users per site, randomized traffic and service rates calibrated from 80 Sionna channel snapshots across all three CSI levels and radio profiles. The first 64 snapshot indices supply training rates and the last 16 supply validation rates. Training approximates service with sampled rates and an additional 8% failure draw. Full evaluation uses the packet-level radio model. [Validation log](results/phase9_learning.csv) records model selection every five updates. Update 80 was selected with training seed 901. Calibration and evaluation share the same walk, so these results do not establish generalization to other scenes.
- **Logs.** The three slot CSVs use site profile indices 0, 1 and 2. Backlog counts packets before service. Electrical and RF columns are total instantaneous watts. The replay and tests cover 901,627 transmission attempts.

## Reproduce

Use the [phase 8 environment and cache](../phase08/README.md) with the phase 3 PPO checkpoint. Calibration regenerates the reference NPZ if absent. Training replaces the phase 9 checkpoint and learning log. Evaluation replaces the slot CSVs, metrics and replay data. The saved HTML runs independently.

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
if (!(Test-Path phases/phase08/data/phase8_mimo.npy)) { & $python -m phases.phase08.radio }
& $python -m phases.phase09.radio
# Optional retraining
# & $python -m phases.phase09.mappo
& $python -m phases.phase09.simulation
& $python -m phases.phase09.energy
& $python -m phases.phase09.simulation --bundle
& $python -m unittest -v
node tests/test_phase9_engine.js
& $python -m phases.phase09.video --video
```
