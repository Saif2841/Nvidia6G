[Nvidia6G](../../README.md) / [All phases](../README.md)

# Phase 7 · Multi-user MIMO

[Download the offline replay](demo/phase7.html) · [20-second video](demo/phase7.mp4) · [Metrics](results/phase7_metrics.csv) · [Simulation code](simulation.py)

![Six concurrent links from three sites in the Junction district](demo/phase7.png)

## Inspect six simultaneous transmissions

Open the downloaded HTML file locally. **Compare slot 1** pauses at time zero, selects User 09 and switches to MU · RZF. Try **MU · MRT** at that same instant. Both modes have identical users and transmit powers at this first decision.

| Site | Stream 1 | Stream 2 | Total TX | TX per stream |
|---|---|---|---:|---:|
| A | User 23 | User 18 | 1.00 mW | 0.50 mW |
| B | User 19 | User 16 | 1.00 mW | 0.50 mW |
| C | User 10 | User 09 | 3.16 mW | 1.58 mW |

User 09 receives a stronger desired signal with MRT, but its companion stream also leaks more power. At this instant, RZF reduces same-cell interference from −60.55 to −164.03 dBm. Effective SINR rises from 6.99 to 48.43 dB. The near-perfect cancellation reflects ideal channel information and serves as an optimistic example.

- Solid and dashed lines identify streams 1 and 2. The lobes show each precoder's relative gain at an 18° downward cut, averaged over frequency and normalized by its own peak. The shapes do not measure coverage distance. Straight lines identify intended receivers through the multipath scene.
- Click a stream row to pause on its displayed decision. Select a pedestrian to follow their most recent transmission. When a user waits, the panel reports the age and source of that previous sample. The three power readings are post-combining values.
- The chart shows a two-second history of network goodput in rolling 100 ms windows. The dashed line shows the alternative stream count with RZF. Summary counters include all elapsed slots. Users served per slot counts successful deliveries.
- At real-time playback, beam highlights sample every 250 slots and on handover. Pause or step to see every decision. The UI numbers slots from one. CSV slots start at zero. The browser replays Python outputs and can seek to any point without rerunning the radio model.

## Matched comparison

The three modes use the same 20-second walk, 30 users, 17 handovers, two receive antennas per user and eight transmit antennas per site. Each site uses the full 1.8 MHz band at 3.5 GHz. The experiment replays the [phase 6 MAPPO site powers](../phase06/results/phase6_joint.csv) at each millisecond. Each method spends 0.16077 J of radiated data energy across the network. Each MU site divides that slot's power equally between two independent streams on the same time and frequency resources.

| Mode | Users / site | Goodput | Block errors | All streams decoded | User P05 | Jain |
|---|---:|---:|---:|---:|---:|---:|
| [MU · RZF](results/phase7_mu.csv) | 2 | 46.21 Mbps | 1.78% | 89.97% | 1.185 Mbps | 0.937 |
| [MU · MRT](results/phase7_mrt.csv) | 2 | 19.25 Mbps | 11.06% | 49.50% | 0.447 Mbps | 0.909 |
| [SU · RZF](results/phase7_su.csv) | 1 | 23.64 Mbps | 0.65% | 98.06% | 0.588 Mbps | 0.947 |

The matched single-user control uses the same digital precoder as MU · RZF. Moving to two streams raised delivered throughput by 95.5% and increased block errors by 1.13 percentage points. The mean successful user count rose from 2.98 to 5.89 per slot. The fifth percentile of per-user goodput rose while Jain fairness decreased. Independent maximum-ratio transmission (MRT) underperformed single-user RZF on this walk, despite scheduling twice as many users.

## How one slot works

1. The simulator reuses [phase 6 Sionna RT channels](../phase06/radio.py) at 12 frequency samples, [phase 5](../phase05/README.md) pilots, associations and per-user decoding draws. The receiver uses the dominant left singular vector of its serving channel for each frequency. This same unit vector projects every interfering channel.
2. The frozen single-user PPO scorer picks a primary per cell. In MU modes, each remaining candidate gets a score of one minus the mean squared normalized channel correlation with the primary, minus 0.12 times the candidate's zero-based PPO rank among remaining users. The largest score wins. This pairing rule is a heuristic. No PPO or MAPPO weights were retrained.
3. Each site constructs a channel matrix H to all scheduled users for each frequency. Coordinated regularized zero forcing (RZF) takes the site's own columns of `Hᴴ (H Hᴴ + α I)⁻¹`, using noise power divided by per-stream transmit power as α. MRT uses the corresponding columns of `Hᴴ`. Both normalize each column to its assigned power. Sites share channel information and transmit only their own users' data.
4. For each receiver the simulator sums undesired stream powers in linear units, separately tracking same-cell and other-cell interference. It combines these with noise, reduces per-frequency SINR to a rate-equivalent value and applies the existing Sionna NR payload and error curves per stream. Link adaptation, throughput history, feedback and waiting times update independently in each run. Subsequent user choices can diverge.

## Scope and reproduction

This is one simulated trajectory with perfect current channel knowledge, instantaneous coordination, a separate digital precoder at each sampled frequency and no extra pilot, feedback or scheduling overhead for the additional stream. The NR lookup grid clips SINR above 35 dB for link adaptation and error lookup. Displayed measurements retain the actual SINR. Power logs use −170 dBm as a reporting floor. The phase 6 codebook uses a different precoder, so its throughput is not the single-user control here.

Use the [project Python environment](../../docs/single-cell.md) and the phase 6 MIMO cache. Regenerating the roughly 2.76 GB cache requires a working Mitsuba backend. Keep the phase 5 data JSON, phase 3 checkpoint, phase 4 radio cache and city render, and phase 6 coordinated CSV. Evaluation rewrites the phase 7 logs and replay data.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements-rt.txt -r requirements-video.txt
if (!(Test-Path phases/phase06/data/phase6_mimo.npy)) { & $python -m phases.phase06.radio }
$env:OPENBLAS_NUM_THREADS = "1"
& $python -m phases.phase07.simulation
& $python -m phases.phase07.simulation --bundle
& $python -m unittest -v
node tests/test_phase7_engine.js
& $python -m phases.phase07.video --video
```

To rebuild only the viewer from included data, use the bundle command. The Node.js test compares 300,000 transmissions to the three CSVs. The optional video command uses Edge and Playwright.
