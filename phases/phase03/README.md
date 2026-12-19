[Nvidia6G](../../README.md) / [All phases](../README.md)

# Phase 3 · Ray-traced channels

[Open the replay](demo/junction_live.html) · [Watch the video](demo/junction_live.mp4) · [Explore the scene](demo/junction.html)

[![Ten pedestrians at the Junction crossing](demo/junction_live.png)](demo/junction_live.mp4)

[Street canyon](rt_channels.py) builds training and test traces. [Junction](junction.py) introduces a separate urban crossing. The [walk generator](junction_walk.py) follows ten users, and the [replay exporter](junction_live.py) packages their channel responses and scheduler into the offline viewer.

Run from the repository root to evaluate the street policy at the crossing and check the recorded replay.

```sh
python -m phases.phase01.scheduler --cache phases/phase03/data/junction.npz --evaluate phases/phase03/models/policy_phase3.pt --results replay.csv
node tests/test_junction_engine.js
```

[Training guide](../../docs/single-cell.md) · [تتبّع الأشعة](PHASE3_AR.md) · [مشهد التقاطع](JUNCTION_AR.md) · [Next experiment](../phase04/README.md)
