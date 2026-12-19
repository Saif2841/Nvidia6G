[Nvidia6G](../../README.md) / [All phases](../README.md)

# Phase 5 | Cooperative power control

Open [phase5.html](demo/phase5.html) directly in a browser. The self-contained page works offline. [Video](demo/phase5.mp4) and [preview](demo/phase5.png) use the same 20-second walk. All interface text is in English.

Pause at 10.000 seconds, select User 22 and toggle **MAPPO** and **Fixed 10 dBm**. The three transmit powers at that instant are 10, 0 and 5 dBm under MAPPO. The two dashed paths identify interference at the selected receiver. Zero dBm is 1 mW. Each site stays active. The energy readout measures radiated data energy only, relative to three continuous 10 mW transmitters. It excludes circuitry, pilots and signaling.

## Decisions and training

Each 1 ms slot starts with a common full-power reference measurement. The frozen phase 3 PPO scorer selects one user per site, using that measurement and actual service history. The power controllers subsequently make simultaneous decisions. OLLA and the Sionna PDSCH error model use the resulting data SINR. This timing avoids conditioning power decisions on future acknowledgements. Transmission history can change later scheduling decisions even with identical scheduler weights. Handover uses the phase 4 reference association, including all 17 switches.

The three agents share one actor with nine inputs, hidden layers of 48 and 32 units and three categorical actions at 0, 5 and 10 dBm. Each sees its selected user's reference SINR, log smoothed goodput, OLLA margin, and a report per neighbor containing reference SINR and the two directional interference fractions. These reports assume perfect instantaneous exchange. Each fraction is a source's full-power contribution divided by interference plus noise at the receiver. The centralized critic takes all three observations during training. Execution requires only the shared actor and reports.

The cooperative reward is the mean across sites of delivered bits divided by 2,000, plus 0.9 times the log increment in smoothed goodput, minus 1.1 per failed transmission, 0.16 times the fraction of rated radiated power and 0.22 times residual interference relative to full-power interference plus noise. These weights are experiment settings. PPO clips ratios to [0.8, 1.2], with a shared team advantage, GAE lambda 0.8 and discount 0.90. The training seed is 715.

Each training route contains 128 slots. Training and validation use 80 and 16 independent randomized walks in the same geometry, with 12 groups of 10 tones. Checkpoint selection uses validation reward every five updates. The best of 90 updates was update 60. [Training log](results/phase5_learning.csv).

## Paired evaluation

Evaluation uses the held-out phase 4 walk with 120 tones, all 30 users and identical slot/user decoding draws for each policy. The original walk stored only mean powers and effective SINR. Rerunning the ray tracer for the individual tones changed the mean absolute full-power SINR by about 0.00026 dB. All comparisons here use this rerun, including the fixed baseline.

| Controller | Delivered Mbps | Block errors | Network TX mW | Interference dBm | User P05 Mbps | Jain |
|---|---:|---:|---:|---:|---:|---:|
| MAPPO | 7.015 | 11.45% | 11.445 | -69.86 | 0.1197 | 0.795 |
| Fixed 10 dBm per site | 5.512 | 21.82% | 30.000 | -65.27 | 0.0857 | 0.828 |
| Equal energy, fixed 5.815 dBm | 5.506 | 21.73% | 11.445 | -69.46 | 0.0862 | 0.828 |
| Fixed 0 dBm per site | 5.478 | 21.94% | 3.000 | -75.27 | 0.0859 | 0.828 |

Interference is the sum from the two non-serving sites, averaged over all users and slots in watts before conversion to dBm. Lowering every site to 0 dBm gave the least interference and energy. At equal energy, MAPPO reduced mean interference by 0.40 dB and improved goodput by 27.4%. Its weakest-user percentile improved, while Jain fairness declined. Mean SINR across all users fell from 4.71 to 4.44 dB. Mean SINR across scheduled transmissions rose from 3.34 to 5.59 dB. The error rate remains above 10%. This is one training seed and one held-out trajectory in one district. It does not establish generalization or a global optimum.

[Evaluation metrics](results/phase5_metrics.csv) · [MAPPO slots](results/phase5_mappo.csv) · [Fixed slots](results/phase5_fixed.csv) · [Equal-energy slots](results/phase5_matched.csv) · [Low-power slots](results/phase5_low.csv)

The viewer runs PPO and MAPPO in JavaScript. It uses cached physical responses for the two deterministic rollouts and checks the three chosen powers against the corresponding cached action before consuming the data SINR. Changing the model or routes requires rebuilding the exports. All slots are computed, with highlights sampled every 250 slots at real time. Pause or use the slowest speed to inspect every decision. Slot numbers in CSVs start at zero.

## Reproduction

Requires the phase 3 checkpoint and phase 4 cache, data JSON and render, plus the project's RT and video environments, Node.js and Edge. The radio generator skips existing caches. Its full-tone .npy file is about 864 MB.

    .\.venv\Scripts\python -m phases.phase05.radio
    .\.venv\Scripts\python -m phases.phase05.mappo
    .\.venv\Scripts\python -m phases.phase05.simulation
    .\.venv\Scripts\python -m phases.phase05.simulation --bundle
    .\.venv\Scripts\python -m unittest
    node tests/test_phase5_engine.js
    .\.venv\Scripts\python -m phases.phase05.video --video
