[Nvidia6G](../../README.md) / [All phases](../README.md)

# Phase 2 · Sionna PHY and SYS

[Downlink](downlink.py) uses a channel estimate to select the modulation and coding scheme. The realized SINR determines decoding success. The scheduler sees feedback on subsequent slots.

Compare the [original policy](results/results_phase1_on_phase2.csv) and the [retrained policy](results/results_phase2.csv) on the same [synthetic traces](data/synthetic.npz). The [target check](check_target.py) audits block failures against the 10% target.

```sh
python -m phases.phase01.scheduler --evaluate phases/phase02/models/policy_phase2.pt --results replay.csv
python -m phases.phase02.check_target
```

[Training guide](../../docs/single-cell.md) · [الشرح بالعربية](PHASE2_AR.md) · [Next experiment](../phase03/README.md)
