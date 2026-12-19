<h1 align="center"><img src="docs/assets/banner.svg" width="100%" alt="Nvidia6G — Multi-cell scheduling, massive MIMO and adaptive power control"></h1>

<p align="center">
  <a href="https://github.com/Saif2841/Nvidia6G/raw/refs/heads/main/phases/phase09/demo/phase9.html"><b>Download the replay</b></a> &nbsp; · &nbsp;
  <a href="phases/phase09/demo/phase9.mp4"><b>Watch 20 seconds</b></a> &nbsp; · &nbsp;
  <a href="phases/README.md"><b>Explore all nine phases</b></a> &nbsp; · &nbsp;
  <a href="#results"><b>Results</b></a> &nbsp; · &nbsp;
  <a href="#reproduce"><b>Reproduce</b></a>
</p>

**Which packets should a base station send when the channel estimate is wrong and the queue is filling up?** Nvidia6G follows 100 pedestrians through a ray-traced intersection. Every millisecond, three cooperating agents choose how much power to use and how many users to serve. Gaming, video and web packets compete for the same spectrum.

[![Animated Phase 9 replay with moving users, scheduled beams, site capacity, packet deadlines and energy use](docs/assets/phase9.gif)](phases/phase09/demo/phase9.mp4)

<p align="center"><sub>JUNCTION &nbsp; / &nbsp; 3 sites &nbsp; · &nbsp; 64 antennas per site &nbsp; · &nbsp; up to 24 simultaneous users &nbsp; · &nbsp; 20,000 slots</sub></p>

## Inspect a decision

1. Download [phase9.html](phases/phase09/demo/phase9.html) with **Download raw file** on GitHub. Open the saved file locally. The 61 MiB replay runs offline in a browser without a Python installation or GPU.
2. Select **Inspect peak**. At 7.500 seconds, 1,226 packets are waiting. Choose a site to isolate its beams, then select a user to compare the expected and realized signal quality.
3. Switch between **MAPPO**, **Fixed 8** and **Ideal CSI** at that same instant. Watch the queue, deadlines and power draw change. Step forward by 1 ms to follow an individual decision.

The browser replays a recorded experiment. Python runs the trained policy and radio model. The [JavaScript engine](phases/phase09/web/phase9_engine.js) reconstructs queue and energy statistics from the exported decisions.

## Results

**The biggest change came from channel information.** With imperfect channel state information (CSI), adaptive MAPPO delivered 158 more packets on time than the fixed controller out of 268,658 arrivals. Giving the same actor ideal CSI increased on-time delivery by 15 percentage points.

| Phase 9 controller | On time ↑ | Goodput ↑ | Mean delay ↓ | RF energy ↓ | Modeled Mbit/J ↑ |
|:--|--:|--:|--:|--:|--:|
| Fixed 8 | 83.36% | 46.79 Mbps | 34.49 ms | 0.531 J | 0.621 |
| **Adaptive MAPPO** | **83.42%** | **46.83 Mbps** | 34.51 ms | **0.401 J** | **0.641** |
| MAPPO with ideal CSI · diagnostic | 98.42% | 57.31 Mbps | 8.78 ms | 0.379 J | 0.822 |

All three runs use the same walk, packet arrivals and decoding draws. Goodput counts complete packets delivered by their deadline. Delay covers successful downlink delivery. The walk also contributed to training calibration, so these results do not measure performance on an unseen route.

> [!NOTE]
> MAPPO used **24.4% less radiated energy** than Fixed 8. The estimated **3.05% electrical saving** depends on a processing cost for unused capacity. With that cost set to zero, the two controllers use nearly identical electrical energy. [Check the energy assumptions](phases/phase09/README.md#energy-model-and-sensitivity).

[Per-service results](phases/phase09/results/phase9_metrics.csv) · [Energy audit](phases/phase09/results/phase9_energy.csv) · [Training log](phases/phase09/results/phase9_learning.csv) · [Experiment design](phases/phase09/README.md)

## How a slot works

| Step | Implementation |
|:--|:--|
| **Measure** | [Sionna RT](phases/phase08/radio.py) supplies cached channels for each site and pedestrian. [CSI estimation](phases/phase09/radio.py) adds controlled error to transmitter feedback. |
| **Coordinate** | A [shared MAPPO actor](phases/phase09/mappo.py) reads queue pressure, channel quality, previous failures and neighboring loads. Eco, Balanced and Boost allow 2, 5 or 8 streams per site. |
| **Schedule** | The [packet scheduler](phases/phase09/simulation.py) prioritizes urgency and gaming traffic, with a smaller contribution from the [PPO user scorer](phases/phase01/scheduler.py). Deadlines are 8 ms for gaming, 40 ms for video and 100 ms for web. |
| **Transmit** | [Regularized zero forcing](phases/phase07/simulation.py) separates simultaneous streams. The realized channel and [Sionna NR link abstraction](phases/phase02/downlink.py) determine decoding success. Unfinished packets stay queued until delivery or expiry. |

This independent research simulator uses a 5G NR downlink abstraction to explore wireless scheduling. The results are simulated and omit end-to-end transport delay, hardware measurements and deployment overhead.

## Explore the project

| Start with | Experiments | What to look for |
|:--|:--|:--|
| Single-cell scheduling | [01 · PPO](phases/phase01/README.md) → [02 · PHY and SYS](phases/phase02/README.md) → [03 · Ray tracing](phases/phase03/README.md) | Compare round-robin, Max-C/I, proportional fair and PPO on identical traces. |
| Cooperation | [04 · Interference](phases/phase04/README.md) → [05 · MAPPO](phases/phase05/README.md) | Follow User 22 at 10 seconds as two neighboring sites reduce power. |
| Spatial multiplexing | [06 · Beams](phases/phase06/README.md) → [07 · MU-MIMO](phases/phase07/README.md) → [08 · Massive MIMO](phases/phase08/README.md) | Compare precoders on the same users as the network scales to 24 streams. |
| Dynamic demand | [09 · AI-native network](phases/phase09/README.md) | Inspect missed deadlines, noisy CSI and the cost of spare capacity. |

<details>
<summary><b>Earlier experiment · 27.4% more goodput at matched RF energy</b></summary>

[![Phase 5 cooperative power control](docs/assets/junction.gif)](phases/phase05/demo/phase5.mp4)

In [Phase 5](phases/phase05/README.md#paired-evaluation), 30 users share three single-antenna sites. At 10 seconds, site A keeps transmitting at 10 dBm. Sites B and C drop to 0 and 5 dBm. User 22's SINR rises from −6.19 to +2.98 dB and the user receives 1,064 bits.

![Phase 5 goodput over the 20-second walk](docs/assets/goodput.svg)

Across one held-out walk, MAPPO delivered 7.015 Mbps against 5.506 Mbps for constant power at the same 0.229 J. Jain fairness fell from 0.828 to 0.795. This experiment uses full queues and a different antenna setup from Phase 9. [Compare all four policies](phases/phase05/results/phase5_metrics.csv).

</details>

## Reproduce

For the shortest verification path, clone the repository and run the Phase 9 replay check with Node.js. It checks **901,627 transmission attempts** across the three modes using only built-in Node modules.

```sh
git clone --depth 1 https://github.com/Saif2841/Nvidia6G.git
cd Nvidia6G
node tests/test_phase9_engine.js
```

For Python development, run the following in PowerShell from the repository root with Python 3.13.

```powershell
py -3.13 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m unittest -v
& $python -m phases.phase09.simulation --bundle
```

The bundle command rebuilds the [standalone HTML](phases/phase09/demo/phase9.html) from committed data. Hardware and large-cache tests skip automatically when their prerequisites are absent.

<details>
<summary><b>Regenerate channels, evaluate MAPPO or export video</b></summary>

Install the optional dependencies in the same environment. Ray tracing requires a working Mitsuba backend. Video export uses Microsoft Edge and Playwright.

```powershell
& $python -m pip install -r requirements-rt.txt -r requirements-video.txt
```

Follow the [Phase 9 reproduction steps](phases/phase09/README.md#reproduce) to generate the 7.4 GB channel cache, calibrate the link model and evaluate the supplied checkpoint. Retraining is optional. The [experiment map](phases/README.md#rebuild-dependencies) lists all shared caches and prerequisites.

</details>

[Folder guide](phases/README.md#inside-a-phase) · [Single-cell setup](docs/single-cell.md) · [Tests](tests) · [الشرح بالعربية](phases/phase03/PHASE3_AR.md)
