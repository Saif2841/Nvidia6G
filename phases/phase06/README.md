[Nvidia6G](../../README.md) / [All phases](../README.md)

# Phase 6 · Coordinated MIMO beamforming

[Offline replay](demo/phase6.html) · [20-second video](demo/phase6.mp4) · [Metrics](results/phase6_metrics.csv) · [Radio model](radio.py) · [Controller](simulation.py)

![Three projected antenna patterns and the selected users in the Junction scene](demo/phase6.png)

Open the downloaded HTML locally. **Compare · 8.371 s** pauses on User 30. Switch between **Strongest** and **Coordinated**. All three sites serve the same users at 5, 5 and 0 dBm in this slot. Site B keeps the same beam and the desired power at User 30 stays at −71.04 dBm. The other sites change their directions.

| Mode | A / B / C azimuth | Interference from C | User 30 SINR | Delivered bits |
|---|---|---:|---:|---:|
| Strongest | 180° / 60° / 120° | −74.81 dBm | 3.73 dB | 1,928 |
| Coordinated | 210° / 60° / 150° | −87.39 dBm | 15.01 dB | 6,528 |

The time ruler and CSVs start at zero. The slot badge starts at one. Pause or step for individual decisions. Normal playback samples the beam display every 250 slots and on handover. Cumulative counters include every slot. The browser reads three recorded closed-loop experiments, with receiver measurements rounded to 0.01 dB for display. Python computes every decision before playback.

## Reading the map

- The shapes are relative array gain in an azimuth cut at 18° below horizontal, projected through the city camera. The plot radius is illustrative. The dashed axis points along the selected beam. East is 0° and north is 90°.
- Solid connectors identify scheduled users. Dashed connectors identify the selected user's two interfering sites. The lines are schematic. Multipath and secondary lobes can serve users away from the main beam axis.
- Any user can be inspected. For unscheduled users the SINR describes reception under the three currently active beams. Only the three scheduled users can receive bits.
- **Omni** activates one isotropic transmit port with both receive ports. **Strongest** maximizes desired band-averaged power at each site's scheduled user. **Coordinated** searches the joint codebook for a balance across all three users.

## Experiment

The 20-second Junction walk retains 30 moving receivers, 3 sites, 17 handovers, 3.5 GHz carrier, 1.8 MHz band and one stream per cell. Each transmitter has eight isotropic elements in a horizontal circle spaced half a wavelength between neighbors. Each receiver has a two-element linear array with half-wavelength spacing. Sionna RT traces synthetic arrays every 64 ms and applies Doppler at 1 ms intervals. The simulator samples the midpoint of each of 12 equal frequency groups across the 120 tones. The first two slots are checked against Sionna's complex frequency response.

1. All modes use the same phase 5 omnidirectional pilot measurements, associations and per-user decoding draws. The frozen PPO scheduler selects one user per cell. The frozen MAPPO actor chooses total transmit power per site. Each mode maintains separate delivery history, so schedules and power can diverge after a slot.
2. Each unit-norm precoder steers one stream toward one of 12 azimuths at 30° intervals. The same weights apply across the band. Each receiver uses unit-norm maximal-ratio combining on the desired signal per frequency. The same combiner projects both interfering streams. Their received powers add to the thermal noise.
3. The coordinated controller evaluates all 1,728 triples. For each scheduled user let R be the mean of log2(1 + SINR) across frequency samples, using linear SINR. The controller maximizes the sum of log(0.15 + min(R, 5.5)) over users. The cap approximates the single-layer rate ceiling. Ties use the first maximum in codebook order. This is model-based search with instantaneous channel knowledge. PPO and MAPPO retain their existing roles and weights.
4. Effective SINR is 10 log10(2^R − 1) in dB. Sionna NR payload and error tables plus outer-loop link adaptation determine delivered bits, acknowledgements and the next slot's state.

## Results on one walk

| Controller | Mbps | Block errors | Mean scheduled SINR | Mean interference | RF energy | User P05 | Jain |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Coordinated](results/phase6_joint.csv) | 18.912 | 9.85% | 18.11 dB | −72.61 dBm | 0.161 J | 461 kbps | 0.942 |
| [Strongest](results/phase6_local.csv) | 15.622 | 9.72% | 15.62 dB | −68.82 dBm | 0.162 J | 382 kbps | 0.923 |
| [Omni](results/phase6_single.csv) | 10.260 | 10.42% | 8.90 dB | −70.91 dBm | 0.193 J | 215 kbps | 0.859 |

Mean interference averages post-combining watts over all users and slots before conversion to dBm. RF energy counts radiated data power only. The coordinated run gained 21.1% in delivered rate over independent strongest-beam selection. Its block error rate increased by 0.13 percentage points. These measurements use one geometry and walk, ideal channel information, instantaneous coordination and no beam training overhead. They do not establish real-time hardware feasibility. The phase 5 single-antenna experiment uses a different receiver and frequency resolution. Use the phase 6 controls for comparisons.

## Rebuild

Start in the repository root with the phase 4 cache and city image, phase 5 data JSON, and the PPO and MAPPO checkpoints. Use the [Python environment](../../docs/single-cell.md), a working Mitsuba CUDA backend for tracing, Edge for video and Node.js for replay checks. Allow about 3 GB for the complex channel cache. The trace command refuses to overwrite an existing cache. Evaluation rewrites the phase 6 logs and replay data.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements-rt.txt -r requirements-video.txt
if (!(Test-Path phases/phase06/data/phase6_mimo.npy)) { & $python -m phases.phase06.radio }
& $python -m phases.phase06.simulation
& $python -m phases.phase06.simulation --bundle
& $python -m unittest -v
node tests/test_phase6_engine.js
& $python -m phases.phase06.video --video
```

To rebuild only the viewer with the included data, run the bundle command. The Node.js check compares all 180,000 scheduled transmissions against their CSV rows.
