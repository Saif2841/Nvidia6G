import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from phases.paths import PHASE02, PHASE03
from phases.phase02.downlink import DATA_RE, Downlink


def channel(seed, slots, users):
    rng = np.random.default_rng(seed)
    mean = rng.uniform(-4, 18, users)
    fading = rng.normal(size=(slots, users))
    for t in range(1, slots):
        fading[t] = .96 * fading[t-1] + .28 * fading[t]
    return mean + 4 * fading


class Cell(gym.Env):
    def __init__(self, trace, noise=0):
        self.trace = np.asarray(trace, dtype=float)
        self.slots, self.n = self.trace.shape
        if not np.isfinite(self.trace).all() or self.slots < 1 or self.n < 1:
            raise ValueError("Expected finite SINR in dB for every slot and user")
        self.noise = noise
        self.link = Downlink(self.n)
        self.action_space = gym.spaces.Discrete(self.n)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.n, 4), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.estimate = self.trace + self.np_random.normal(0, self.noise, self.trace.shape)
        self.draw = self.np_random.random(self.trace.shape)
        self.t = self.errors = 0
        self.link.reset(self.estimate, self.trace)
        self.total, self.age, self.feedback = np.zeros((3, self.n))
        self.avg = np.ones(self.n)
        return self.observe(), {}

    def observe(self):
        self.sinr = self.estimate[min(self.t, self.slots-1)]
        self.rate = np.log2(1 + 10 ** (self.sinr.clip(-40, 40) / 10))
        return np.column_stack((self.sinr / 15, np.log(self.avg + .001),
                                self.feedback, self.age / self.n)).astype(np.float32)

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(action)
        i = int(action)
        info = self.link.transmit(self.t, i, self.draw[self.t, i])
        self.errors += 1 - info['ack']
        self.feedback[i] = 1 if info['ack'] else -1
        self.age += 1
        self.age[i] = 0
        self.delivered = np.zeros(self.n)
        self.delivered[i] = info['delivered_bits'] / DATA_RE
        self.total += self.delivered
        before = np.log(self.avg + .001).sum()
        self.avg = .95 * self.avg + .05 * self.delivered
        reward = np.log(self.avg + .001).sum() - before
        self.t += 1
        return self.observe(), float(reward), self.t == self.slots, False, info

    def metrics(self):
        x = self.total / self.t
        jain = x.sum()**2 / (self.n * (x @ x)) if x.any() else 0
        return np.array([x.sum(), np.percentile(x, 5), jain, self.errors / self.t])


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh())
        self.score = nn.Linear(32, 1)
        self.value = nn.Linear(32, 1)

    def forward(self, x):
        h = self.encoder(x)
        return Categorical(logits=self.score(h).squeeze(-1)), self.value(h.mean(-2)).squeeze(-1)


def train(model, traces):
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    for seed, trace in enumerate(traces):
        if seed % 8 == 0:
            print(f"Training episode {seed + 1}/{len(traces)}", flush=True)
        env = Cell(trace)
        obs, _ = env.reset(seed=seed)
        rollout = []
        with torch.no_grad():
            for _ in trace:
                x = torch.from_numpy(obs)
                dist, value = model(x)
                action = dist.sample()
                obs, r, *_ = env.step(action.item())
                rollout.append((x, action, dist.log_prob(action), value, r))
        x, a, old, v, rewards = zip(*rollout)
        x, a, old, v = map(torch.stack, (x, a, old, v))
        adv = torch.zeros_like(v)
        gae = future = 0
        for t in reversed(range(len(trace))):
            gae = rewards[t] + .99 * future - v[t] + .99 * .95 * gae
            adv[t], future = gae, v[t]
        target = adv + v
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        for _ in range(6):
            for idx in torch.randperm(len(trace)).split(128):
                dist, value = model(x[idx])
                ratio = (dist.log_prob(a[idx]) - old[idx]).exp()
                objective = torch.minimum(ratio * adv[idx], ratio.clamp(.8, 1.2) * adv[idx])
                loss = -objective.mean() + .5 * (value-target[idx]).square().mean() - .01 * dist.entropy().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), .5)
                optimizer.step()


@torch.no_grad()
def evaluate(model, trace, seed, noise, method):
    from sionna.sys.scheduling import PFSchedulerSUMIMO
    env = Cell(trace, noise)
    obs, _ = env.reset(seed=seed)
    if method == 'PF':
        pf = PFSchedulerSUMIMO(env.n, 1, 1, beta=.95, device='cpu', precision='double')
        env.delivered = np.ones(env.n)  # preserve the initial unit average
    for t in range(env.slots):
        if method == 'PF':
            mask = pf(torch.from_numpy(env.delivered), torch.from_numpy(env.rate)[None, None])
            action = mask.flatten().long().argmax().item()
            if action != np.argmax(env.rate / env.avg):
                raise AssertionError(f'PF mismatch at slot {t}')
        elif method == 'RR':
            action = t % env.n
        elif method == 'MaxCI':
            action = env.sinr.argmax()
        else:
            action = model(torch.from_numpy(obs))[0].probs.argmax().item()
        obs, *_ = env.step(action)
    return env.metrics()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=PHASE02 / 'data/synthetic.npz')
    parser.add_argument('--episodes', type=int, default=32)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--evaluate', type=Path, metavar='CHECKPOINT',
                      help='Load a saved policy and skip training')
    mode.add_argument('--init', type=Path, metavar='CHECKPOINT',
                      help='Start training from saved weights with a new optimizer')
    parser.add_argument('--save', type=Path, help='Output checkpoint for training')
    parser.add_argument('--results', type=Path, help='Per-trajectory evaluation CSV')
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    if not args.cache.exists() and args.cache == (PHASE02 / 'data/synthetic.npz'):
        np.savez(args.cache, train=[channel(i, 512, 10) for i in range(128)],
                 test=[channel(i, 512, 10) for i in range(1000, 1005)])
    with np.load(args.cache) as data:
        training, testing = data['train'], data['test']
        phase = 'phase3' if 'train_paths' in data.files else 'phase2'
        if 'geometry' in data.files and 'metadata' in data.files:
            if json.loads(str(data['metadata'])).get('scene') == 'junction':
                phase = 'junction'
    output = PHASE02 if phase == 'phase2' else PHASE03
    save = args.save or output / 'models' / f'policy_{phase}.pt'
    results = args.results or output / 'results' / f'results_{phase}.csv'
    source = args.evaluate or args.init
    if args.init and args.init.resolve() == save.resolve():
        parser.error('choose a different --save path to preserve the initial policy')
    if results.suffix.lower() != '.csv' or save.suffix.lower() != '.pt':
        parser.error('use .csv for results and .pt for checkpoints')
    model = Policy()
    if source is not None:
        model.load_state_dict(torch.load(source, map_location='cpu', weights_only=True))
    if args.evaluate is None:
        if not 1 <= args.episodes <= len(training):
            parser.error('episodes must fit the training set')
        train(model, training[:args.episodes])
        torch.save(model.state_dict(), save)
    model.eval()
    fields = ['noise_dB', 'method', 'cell_bits_RE', 'p05_bits_RE', 'Jain', 'TBLER']
    print(*fields, flush=True)
    with results.open('w', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(['trajectory', *fields])
        for noise in (0, 2):
            for method in ('RR', 'MaxCI', 'PF', 'PPO'):
                rows = [evaluate(model, trace, 10000+i, noise, method)
                        for i, trace in enumerate(testing)]
                for i, row in enumerate(rows):
                    writer.writerow([i, noise, method, *row])
                print(noise, method, *np.mean(rows, axis=0).round(4), flush=True)
