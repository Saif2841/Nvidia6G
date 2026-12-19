[Nvidia6G](../../README.md) / [All phases](../README.md)

# Junction • Phase 4

Open [phase4.html](demo/phase4.html) in a browser. The file includes all data and works offline. [Video](demo/phase4.mp4) and [still](demo/phase4.png) show the same simulation. The single-cell Junction files remain available.

## Explore

- In **Shared band** all three sites transmit on the same 120 tones. User colors track the serving site. White rings mark the three scheduled users for the displayed slot. Click a user to show dashed paths from the other sites. Click again or press Escape to hide the dashed paths.
- **Isolated** removes inter-cell interference from the denominator. Site assignments, transmit powers, bandwidth per cell, noise, routes and random draws stay unchanged. This ideal comparison does not charge for spectrum separation. It is an upper reference for the link SINR, not a realizable three-way spectrum split.
- Pause for an exact slot. Play at four slots per second for every decision. At real time the simulator computes 1,000 slots per second and refreshes the scheduled highlights every 250 slots or on handover. Signal and interference readings follow the current time. Inspect User 04 at 8.500 s to reproduce the preview.
- The line graph tracks effective SINR for the selected user over two seconds. The three power bars are band-averaged received powers. The combined interference readout sums the other two powers in linear units. Dashed paths show only the strongest path per interfering link. SINR uses the full channel response including multipath. A missing propagation path contributes zero power.
- Network goodput and error rate are cumulative from the start of the walk. Handover events display the latest switch. Each comparison mode maintains its own scheduler state.

## Model and assumptions

The shared Junction geometry has 32 buildings. Three single-layer omnidirectional sites at 14 m each transmit 10 dBm across 1.8 MHz at 3.5 GHz. Each cell is always active with full-buffer traffic. Changes in the other cells' received power come from propagation and mobility. Selecting a different user does not steer the beam or change transmit power. Vehicles and foliage remain visual features.

Sionna RT recomputes geometry every 64 ms, evolves the CIR by Doppler at 1 ms intervals and uses up to three interactions. The code checks its reconstructed frequency response against Sionna CFR for the first two slots. For user u, serving site b and tone k, the numerator is transmit power times squared channel magnitude. The denominator sums the two other sites' received powers and thermal noise with 7 dB noise figure at 290 K. All terms use full-band-equivalent watts because power and noise are uniformly divided over tones. Mean log2(1+SINR) over 120 tones is inverted to obtain effective SINR. This replaces the earlier constant interference assumption.

Initial association uses strongest received power. A causal exponential filter with a 500 ms time constant smooths linear power. A challenger must beat the serving cell by 3 dB for 192 consecutive slots. Handover is instantaneous and keeps the user's throughput, last ACK, scheduling age and OLLA margin. There is no signaling delay or handover packet loss.

Every site uses the same frozen phase 3 PPO scorer on its associated users. Age is normalized by current cell load. All decisions use pre-slot state. Each scheduled transmission uses the phase 2 Sionna NR payload sizes, OLLA and error curves. The actor runs at double precision in the browser and Python for consistent close scores. The three schedulers are independent. No joint training took place.

## Results

[Summary CSV](results/phase4_metrics.csv) covers a single 20-second walk, 30 users and 60,000 transmissions per scenario. The shared band delivered 5.505 Mbps across all cells with 21.81% transport block failures and 17 handovers. Removing inter-cell interference with the same bandwidth per site gave 23.651 Mbps and 0.62% failures. These measurements describe this scenario and one checkpoint.

## Reproduce in PowerShell

Use the project's Python environment with requirements-rt.txt and requirements-video.txt, a working Mitsuba CUDA backend, Node.js and Edge. Start from the project root. The first command creates the radio cache and refuses to overwrite it. Skip that command if the cache is present.

    .\.venv\Scripts\python -m phases.phase04.radio
    .\.venv\Scripts\python -m phases.phase04.simulation --render
    .\.venv\Scripts\python -m phases.phase04.simulation --export
    .\.venv\Scripts\python -m phases.phase04.simulation
    .\.venv\Scripts\python -m unittest
    node tests/test_phase4_engine.js
    .\.venv\Scripts\python -m phases.phase04.video --video

The reference CSVs phase4_reuse.csv and phase4_isolated.csv use zero-based slot indices and one-based cell and user identifiers. The UI displays one-based slot numbers. The browser computes decisions from the checkpoint weights and does not read the reference decisions.
