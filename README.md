<h1 align="center"><img src="docs/assets/banner.svg" width="100%" alt="Nvidia6G — Multi-cell scheduling and power control with Sionna RT, PHY and SYS"></h1>

<p align="center">
  <a href="#run-the-demo"><b>Run the demo</b></a> &nbsp; · &nbsp;
  <a href="#results"><b>Results</b></a> &nbsp; · &nbsp;
  <a href="#how-it-works"><b>How it works</b></a> &nbsp; · &nbsp;
  <a href="#reproduce"><b>Reproduce</b></a> &nbsp; · &nbsp;
  <a href="phase5.mp4"><b>Full video ↗</b></a>
</p>

**What happens when neighboring base stations turn down their power at the right moment?** In this simulation, three cells share one frequency band as 30 pedestrians move through a city block. Every millisecond, PPO selects a user in each cell and MAPPO coordinates the three transmit powers.

[![Nine-second replay of the Junction simulation. Colored lines show scheduled links and dashed paths show interference at User 22.](docs/assets/junction.gif)](phase5.mp4)

<p align="center"><sub>Junction &nbsp; / &nbsp; 3.5 GHz &nbsp; · &nbsp; 120 shared tones &nbsp; · &nbsp; 17 handovers &nbsp; · &nbsp; 20,000 slots</sub></p>

## Run the demo

Download [phase5.html](phase5.html) using **Download raw file** on GitHub, then open the saved file in a browser. The replay runs offline with the trained policies and channel data embedded. No Python, GPU or server is required.

**Try one decision.** Append `?slot=10000` to the local file URL and press Enter. Select **User 22** and switch between **Fixed 10 dBm** and **MAPPO**. At exactly 10 seconds, station A serves the same user in both runs.

| Power control | A / B / C | User 22 SINR | Delivered to User 22 |
|:---|:---|---:|---:|
| Fixed | 10 / 10 / 10 dBm | −6.19 dB | 0 bits |
| MAPPO | 10 / 0 / 5 dBm | +2.98 dB | **1,064 bits** |

The two neighbors reduce interference while A keeps transmitting at full power. Even at 0 dBm, station B still transmits 1 mW. [Inspect the frame](phase5.png) or compare slot 10000 in the [fixed](phase5_fixed.csv) and [MAPPO](phase5_mappo.csv) logs.

## Results

**At the same total transmit energy, MAPPO delivered 27.4% more data** than a constant-power controller on the held-out walk. The comparison uses identical routes, serving cells and random decoding draws across 60,000 transmissions per controller.

![Network goodput in 250 ms windows over 20 seconds. MAPPO averaged 7.015 Mbps against 5.506 Mbps at equal total transmit energy.](docs/assets/goodput.svg)

| Power per site | Goodput ↑ | Block errors ↓ | RF energy ↓ | User P05 ↑ | Jain fairness ↑ |
|:---|---:|---:|---:|---:|---:|
| **MAPPO** | **7.015 Mbps** | **11.45%** | 0.229 J | **119.7 kbps** | 0.795 |
| Fixed 5.815 dBm¹ | 5.506 Mbps | 21.73% | 0.229 J | 86.2 kbps | 0.828 |
| Fixed 10 dBm | 5.512 Mbps | 21.82% | 0.600 J | 85.7 kbps | 0.828 |
| Fixed 0 dBm | 5.478 Mbps | 21.94% | **0.060 J** | 85.9 kbps | 0.828 |

¹ The constant power matches MAPPO’s average across the walk. RF energy covers data transmissions from all three sites and excludes circuitry, pilots and signaling.

Against the 10 dBm baseline, MAPPO cut radiated energy by **61.9%** and mean interference by **4.58 dB**. The fifth percentile of user goodput (P05) rose, but the distribution became less equal and the block error rate stayed above the 10% target.

> [!NOTE]
> These results cover one training seed and one held-out walk in the same street layout. Stations exchange interference reports without delay. Performance in other cities or with delayed reports remains untested.

[Metrics CSV](phase5_metrics.csv) · [Training log](phase5_learning.csv) · [Evaluation protocol](PHASE5.md#paired-evaluation)

## How it works

| Within each 1 ms slot | What the simulator does |
|:---|:---|
| **1. Measure** | [Sionna RT](phase5_radio.py) supplies cached channels for every site–user pair. Full-power reference signals drive handovers and user selection. |
| **2. Schedule** | Each site runs the same [frozen PPO policy](policy_phase3.pt). It scores users by signal quality, recent goodput, feedback and time since service. |
| **3. Coordinate** | The [MAPPO agents](phase5_mappo.py) exchange signal and interference reports. Each chooses 0, 5 or 10 dBm simultaneously. |
| **4. Deliver** | The [downlink model](downlink.py) uses Sionna NR link curves and adaptive coding to determine which blocks arrive. Each outcome feeds the next scheduling decision. |

During training, a centralized critic sees all three observations. The agents share a reward for successful delivery and fair service, with penalties for errors, interference and power use. During replay, each site uses the shared actor and its neighbors’ reports. The [browser engine](phase5_engine.js) runs the policies against cached radio responses for the two supported modes.

This research simulator uses a **5G NR link abstraction**. It models one downlink layer per site with omnidirectional antennas and full-buffer traffic. It omits waveform simulation and retransmission combining.

## Reproduce

The commands below use PowerShell from the repository root. The [offline demo](#run-the-demo) is independent of this setup.

<details>
<summary><b>Verify the browser decisions with Node.js</b></summary>

```powershell
node test_phase5_engine.js
```

No npm packages are needed. The test checks the selected user, power, modulation and coding scheme, acknowledgement and delivered bits against the Python logs. Expect **60,000 transmissions and zero differences** for each mode.

</details>

<details>
<summary><b>Run the Python tests and replay the single-cell baseline</b></summary>

```powershell
py -3.13 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m unittest -v
& $python scheduler.py --cache street_rt.npz --evaluate policy_phase3.pt --results replay.csv
```

The included street-canyon cache lets you compare round-robin, Max-C/I, proportional fair and PPO without tracing new channels. Hardware and cache-dependent tests skip when their prerequisites are absent. See the [single-cell guide](docs/single-cell.md) for training and custom channel formats.

</details>

<details>
<summary><b>Evaluate or retrain MAPPO with Sionna RT</b></summary>

Use the Python environment above with a working Mitsuba CUDA backend. Allow at least 1 GB for generated channel caches. Run in a clean clone if you want to preserve your own results. Evaluation replaces the CSV and replay data files.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements-rt.txt
& $python phase5_radio.py
# Optional retraining replaces the supplied checkpoint and training log.
# & $python phase5_mappo.py
& $python phase5.py
& $python phase5.py --bundle
node test_phase5_engine.js
```

The default sequence evaluates the [trained checkpoint](phase5_mappo.pt) and rebuilds `phase5.html`. Training uses 80 routes and 16 validation routes. The reported checkpoint came from update 60 of 90. See the [training and video instructions](PHASE5.md) for details.

</details>

## Explore the experiments

| Experiment | Guide | Output |
|:---|:---|:---|
| Synthetic channels and NR link adaptation | [Single-cell guide](docs/single-cell.md) · [العربية](PHASE2_AR.md) | [Baseline results](results_phase2.csv) |
| Ray-traced street canyon and Junction | [العربية · Street canyon](PHASE3_AR.md) · [العربية · Junction](JUNCTION_AR.md) | [Single-cell video](junction_live.mp4) |
| Three cells with shared or isolated spectrum | [Phase 4](PHASE4.md) | [Interference replay](phase4.html) |
| Cooperative transmit power control | [Phase 5](PHASE5.md) | [MAPPO replay](phase5.html) |
