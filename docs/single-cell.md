# Single-cell scheduling with Sionna RT, PHY and SYS

[شرح المرحلة الثانية ونتائجها بالعربية](../phases/phase02/PHASE2_AR.md)

[شرح تتبّع الأشعة ونتائج المرحلة الثالثة بالعربية](../phases/phase03/PHASE3_AR.md)

Run all commands from the repository root. Return to the [multi-cell overview](../README.md).

## Phase 2 · Synthetic channel baseline

Run in PowerShell with Python 3.13. Training replaces the saved phase 2 checkpoint and results by default. Use `--save` and `--results` to select new paths.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m unittest -v
.\.venv\Scripts\python -m phases.phase01.scheduler --episodes 128
```

Training writes policy_phase2.pt and results_phase2.csv. It preserves the original policy.pt. The default training run uses 32 episodes. To repeat evaluation without training, give an existing checkpoint and a separate CSV path.

```powershell
.\.venv\Scripts\python -m phases.phase01.scheduler --evaluate phases/phase02/models/policy_phase2.pt --results replay.csv
.\.venv\Scripts\python -m phases.phase01.scheduler --evaluate phases/phase01/models/policy.pt --results phases/phase02/results/results_phase1_on_phase2.csv
```

## Phase 3 · Street canyon

Install the optional tracing dependencies after creating the environment above. Generating channels requires a working Mitsuba backend. Replay can use the base environment and the saved cache. Skip generation if street_rt.npz already exists.

```powershell
.\.venv\Scripts\python -m pip install -r requirements-rt.txt
if (!(Test-Path phases/phase03/data/street_rt.npz)) { .\.venv\Scripts\python -m phases.phase03.rt_channels }
.\.venv\Scripts\python -m phases.phase03.rt_channels --render phases/phase03/demo/street_pair.png
.\.venv\Scripts\python -m phases.phase01.scheduler --cache phases/phase03/data/street_rt.npz --init phases/phase02/models/policy_phase2.pt --episodes 32
.\.venv\Scripts\python -m phases.phase01.scheduler --cache phases/phase03/data/street_rt.npz --evaluate phases/phase02/models/policy_phase2.pt --results phases/phase03/results/results_phase2_on_rt.csv
.\.venv\Scripts\python -m phases.phase01.scheduler --cache phases/phase03/data/street_rt.npz --evaluate phases/phase03/models/policy_phase3.pt --results replay_rt.csv
```

The experiment starts from trained phase 2 weights with a fresh optimizer. For a fresh run without saved weights omit --init. RT caches select policy_phase3.pt and results_phase3.csv by default. Use --save and --results to preserve an existing run. To trace an independent dataset supply a new --cache path to `python -m phases.phase03.rt_channels`. Use --episodes, --tests and --slots to choose sizes. The maximum is 512 slots per route. Set $env:TEST_SIONNA_RT='1' in PowerShell to enable the hardware test before running unittest.

The NPZ stores effective SINR in dB, seed, initial position in metres, constant velocity in metres per second, path count and direct visibility per geometry update for each split. The metadata field contains JSON. Complex tone responses are reduced during generation. See [Sionna Paths](https://nvlabs.github.io/sionna/rt/api/paths.html) for the Doppler and frequency response model.

## Replaying channels

The first synthetic run caches 128 synthetic training and five held-out test trajectories of 512 slots and ten users. The synthetic channel uses temporally correlated Gaussian fading in dB. Supply --cache path.npz for your own train and test arrays shaped [trajectories, slots, users] of effective post-equalization SINR in dB. Split trajectories before exporting. Use the same fixed power and precoder for all methods.

Each method gets the same channel, Gaussian estimation errors and uniform decoding draws indexed by slot and user. The training observations use perfect estimates. Evaluation uses estimation error standard deviations of 0 and 2 dB. Replaying each trajectory resets all scheduling and link feedback state. Only the Sionna curves and fixed transport sizes are shared.

## One downlink slot

1. One user gets 1,440 data resource elements (10 PRBs x 12 subcarriers x 12 data symbols, one layer). RR rotates, MaxCI maximizes estimated SINR and Sionna PFSchedulerSUMIMO uses estimated Shannon rate over smoothed delivered bits per data RE. Each PF decision is checked against the direct formula.
2. PPO observes estimated SINR, log smoothed goodput, most recent feedback (+1 ACK, -1 NACK, 0 unknown) and age. A shared scorer samples in training and selects the largest score at evaluation. The reward is the change in summed log smoothed goodput with 0.001 added before the log. The smoothing factor is 0.95.
3. OuterLoopLinkAdaptation consumes the previous transmission result once. The reported SINR and per-user offset drive MCS selection on PDSCH table 1. The target is 10% transport block failures. A NACK adds 0.45 dB of margin, an ACK subtracts 0.05 dB, bounded at +/-8 dB. No feedback leaves the margin unchanged.
4. MCSDecoderNR and TransportBlockNR determine NR information bits excluding CRC. PHYAbstraction uses true effective SINR and Sionna's supplied BLER curves to estimate transport block error probability. The interpolation grid spans -15 to 35 dB in 0.1 dB steps. The simulator uses its paired uniform draw against this probability instead of the library's random ACK. Failed blocks deliver zero bits.

Cell.step returns an info dictionary with mcs, tb_bits, tbler (probability), ack (0 or 1), delivered_bits and offset_db.

## Reading results

Each CSV row represents one trajectory, noise level and method. The console averages each metric over trajectories. Cell and fifth-percentile user goodput are measured in delivered information bits per data RE. Jain measures equality of user goodput. TBLER counts failed transport blocks divided by attempts. Its observed value can exceed the target when the most robust available MCS cannot meet it or estimates are noisy.

This is a 5G NR link abstraction for scheduler research. The synthetic baseline bypasses ray tracing. These single-cell experiments omit waveform simulation, retransmission combining, dynamic power control and coupled cells. Comparing directly with the old toy link's bps/Hz values would mix different models and units. Use both checkpoints on the same simulator instead.
