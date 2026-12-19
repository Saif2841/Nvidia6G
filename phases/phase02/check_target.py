"""Check saved trajectories and count transmissions outside the 10% target."""
import csv

import numpy as np
import torch

from phases.paths import PHASE02
from phases.phase02.downlink import DATA_RE, PDSCH, TABLE, TARGET, radio
from phases.phase01.scheduler import Cell, Policy
from sionna.sys.scheduling import PFSchedulerSUMIMO


@torch.no_grad()
def check():
    torch.set_num_threads(1)
    model = Policy()
    model.load_state_dict(torch.load(PHASE02 / 'models/policy_phase2.pt', map_location='cpu', weights_only=True))
    model.eval()
    with np.load(PHASE02 / 'data/synthetic.npz') as f:
        traces = f['test']
    with open(PHASE02 / 'results/results_phase2.csv', newline='') as f:
        expected = {(row['method'], int(row['trajectory'])): float(row['TBLER'])
                    for row in csv.DictReader(f) if row['noise_dB'] == '0'}

    phy, _ = radio()
    print('method attempts failures no_feasible_mcs failures_in_that_group')
    for method in ('PF', 'PPO'):
        outcomes, actual = [], []
        for idx, trace in enumerate(traces):
            env = Cell(trace)
            obs, _ = env.reset(seed=10000 + idx)
            pf = PFSchedulerSUMIMO(env.n, 1, 1, beta=.95, device='cpu', precision='double')
            last = torch.ones(env.n, dtype=torch.float64)
            for t in range(env.slots):
                if method == 'PF':
                    mask = pf(last, torch.from_numpy(env.rate)[None, None])
                    user = mask.flatten().long().argmax().item()
                else:
                    user = model(torch.from_numpy(obs))[0].probs.argmax().item()
                actual.append(env.link.actual[t, user])
                obs, _, _, _, info = env.step(user)
                last = torch.from_numpy(env.delivered)
                outcomes.append(1 - info['ack'])
            np.testing.assert_equal(env.metrics()[-1], expected[method, idx])

        sinr = torch.stack(actual)[:, None].expand(-1, 29)
        indices = torch.arange(29, dtype=torch.int32).expand_as(sinr)
        _, _, _, probs, _ = phy(indices, sinr_eff=sinr,
                                num_allocated_re=torch.full_like(indices, DATA_RE),
                                mcs_table_index=TABLE, mcs_category=PDSCH)
        # Sionna reports +inf for MCS rows without measured curves.
        if not torch.isfinite(probs).any(dim=1).all():
            raise RuntimeError('Missing curves for an entire slot')
        unreachable = ~(probs <= TARGET).any(dim=1)
        failures = torch.tensor(outcomes)
        print(method, len(outcomes), sum(outcomes), int(unreachable.sum()),
              int(failures[unreachable].sum()), flush=True)


if __name__ == '__main__':
    check()
