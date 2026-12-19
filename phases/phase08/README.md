[Nvidia6G](../../README.md) / [All phases](../README.md)

# Phase 8 · Massive MIMO

[Offline simulation](demo/phase8.html) · [Video](demo/phase8.mp4) · [Metrics](results/phase8_metrics.csv) · [Sionna RT](radio.py) · [Scheduling and precoding](simulation.py)

![Three 64-port sites serving 24 of the 100 moving users in Junction](demo/phase8.png)

## Read the replay

Download the HTML file and open it locally. No Python or GPU is needed for playback. All modes show the same 20-second walk, 100 pedestrians and 44 serving-cell changes. The browser reads the recorded decisions and radio measurements.

- **All sites** shows the 24 concurrent downlinks in the eight-user modes. **BS A**, **BS B** and **BS C** isolate a site's links while the other sites remain active in the simulation. Idle users remain visible as smaller pedestrians. Colored lines indicate scheduled receivers. They are schematic connections through a multipath scene.
- Each station card shows the scheduled user IDs in stream order and the power allocated to each stream. A red dot marks a failed block. Click an ID to pause on the displayed transmission. The dropdown can follow a specific user or the first stream. For a waiting user the readings identify their last transmission.
- The 4 × 16 display unwraps the cylindrical antenna array. Each square shows the power on one antenna, summed over streams and averaged over frequencies, relative to the strongest antenna at that site in the displayed slot. Darkness is relative and does not indicate an inactive port.
- One lobe per visible site shows the selected user's beam, or the site's first stream when no active user is selected there. Its radius represents relative gain at an 18° downward cut. The simulator computes every beam. The map samples the cut every 10° and uses four bits per sample for playback.
- At normal speed the map updates highlighted streams every 250 slots and at handovers. Pause, step with the arrows or select four slots per second for individual decisions. Counters include every elapsed slot. The chart plots rolling 100 ms delivered rates. Slot labels start at one and CSV indices at zero.

### Same users, different precoding

**Compare slot 1** highlights the largest SINR difference between the two eight-user modes in the first slot. All 24 users and site powers are identical at that instant. In the saved run, site C sends 1.25 mW on stream 6 to User 31.

| First slot | User 31 SINR | User 31 bits | All 24 users combined |
|---|---:|---:|---:|
| Coordinated RZF | 53.24 dB | 7,936 | 184,192 bits |
| Independent MRT | 5.68 dB | 2,472 | 73,240 bits |

This example illustrates suppression of same-cell and neighboring interference under ideal channel knowledge. It is an extreme case. After this slot, feedback and group membership can diverge between runs.

## Matched comparison

| Mode | Users / site | Goodput | Block errors | Mean successful users / slot | User P05 | Jain |
|---|---:|---:|---:|---:|---:|---:|
| [8 × RZF](results/phase8_massive.csv) | 8 | 181.62 Mbps | 2.40% | 23.42 | 1.347 Mbps | 0.946 |
| [8 × MRT](results/phase8_mrt.csv) | 8 | 50.45 Mbps | 11.52% | 21.24 | 0.282 Mbps | 0.899 |
| [2 × RZF](results/phase8_pair.csv) | 2 | 47.40 Mbps | 0.45% | 5.97 | 0.344 Mbps | 0.945 |

All modes use 64 transmit antennas per site, the same 100 users, channels, site power in every slot and decoding draws. Each run spends 0.1112 J in data transmissions across the three sites. Every user received data in every run. The two-user control is a new matched experiment on the phase 8 array and walk.

In the **8 × RZF** run, the network scheduled 24 distinct receivers every millisecond. All 24 decoded their blocks together in 12,895 of 20,000 slots (64.475%). Across all slots, 468,480 of 480,000 blocks succeeded. Aggregate delivered rate reached 3.83 times the two-user RZF rate, with a 1.95 percentage point increase in block failures. The two eight-user traces and the six-stream control contain 1,080,000 transmissions in total.

## What changed

1. **Radio.** Each base station has four stacked rings of 16 isotropic elements. Both the neighboring chord length and the vertical spacing are half a wavelength. Each user has two receive elements. Sionna RT traces the Junction geometry at 3.5 GHz every 100 ms. Doppler evolves complex responses every 10 ms. Each response is held for ten 1 ms decisions. The 1.8 MHz band uses 12 midpoint samples across 120 subcarriers. The generator compares its first two samples with Sionna's native frequency response.
2. **Association.** Received reference power is averaged over antenna pairs at full pilot power. Phase 4 hysteresis uses a 500 ms exponential filter and a 3 dB lead sustained for 192 ms. Loads range from 27 to 43 users per cell. Each handover preserves feedback and service history.
3. **Grouping.** The frozen PPO scorer ranks associated users each millisecond. The highest-ranked user leads. Each next choice maximizes −0.035 times the zero-based rank minus the sum of squared normalized channel correlations with the selected users, averaged over frequency. Picks are distinct. The two-port combiner is the dominant left singular vector of the serving channel.
4. **Power.** In the eight-user RZF run the existing MAPPO actor uses the group leaders and their interference reports to choose 0, 5 or 10 dBm per site. The other modes replay those exact site budgets. Power is split equally among simultaneous streams. Both learned policies retain their previous weights. Grouping is a heuristic and the power actor was trained for a single scheduled user per site.
5. **Interference.** Regularized zero forcing (RZF) uses the effective channels from each site to all scheduled users to suppress leakage. Maximum ratio transmission (MRT) aligns each beam to its own link. Each site transmits its own data. Eight-user mode counts seven same-site and sixteen other-site streams as interference at each receiver. The [shared digital precoder](../phase07/simulation.py) normalizes every stream separately for each frequency sample.
6. **Delivery.** Each stream uses the full time and frequency allocation with an independent transport block. The Sionna NR link abstraction uses rate-equivalent SINR, outer-loop adaptation, and decoding draws indexed by time and user. The lookup grid clips at 35 dB while CSVs preserve measured SINR. Receive power logs have a −170 dBm floor.

The figures describe one simulated walk, perfect instantaneous channel knowledge, fully digital frequency-dependent weights, full buffers and no extra pilot, coordination or retransmission overhead. RF energy excludes circuitry and computation. This is an optimistic simulation of spatial multiplexing. It does not measure hardware throughput or establish a real-time processing deadline.

## Rebuild

Use Python 3.13 and the [project environment](../../docs/single-cell.md) with a working Mitsuba backend. The local complex cache needs about 7.4 GB and is excluded from Git. The simulation uses the PPO and MAPPO checkpoints, the Junction scene and the phase 4 city image. Running the evaluation rewrites the phase 8 CSVs and replay data.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements-rt.txt -r requirements-video.txt
$env:OPENBLAS_NUM_THREADS = "1"
if (!(Test-Path phases/phase08/data/phase8_mimo.npy)) { & $python -m phases.phase08.radio }
& $python -m phases.phase08.simulation
& $python -m phases.phase08.simulation --bundle
& $python -m unittest -v
node tests/test_phase8_engine.js
& $python -m phases.phase08.video --video
```

Use only the bundle command to rebuild the offline HTML from the exported JSON, template, engine and city image. The optional video export uses Edge and Playwright.
