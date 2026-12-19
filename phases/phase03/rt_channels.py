"""Generate scheduler inputs with Sionna RT. Replay needs only NumPy and PHY/SYS."""
import argparse
import json
from pathlib import Path

import numpy as np
from phases.paths import PHASE03

TX = (-21., 0., 10.)
USERS = 10
CARRIER = 3.5e9
SPACING = 15_000
TONES = 120
SLOT_S = .001
BLOCK = 64
TX_DBM = 10.
INTERFERENCE_DBM = -84.
NF_DB = 7.
TEMPERATURE = 290.
SCENE = 'simple_street_canyon'
DEFAULT_CACHE = PHASE03 / 'data/street_rt.npz'


def routes(seed):
    """Straight, short pedestrian tracks along three streets, in metres."""
    rng = np.random.default_rng(seed)
    xyz = np.full((USERS, 3), 1.5)
    # Six on the main road, two on the western cross street, two behind corners.
    xyz[:6, 0] = rng.uniform([-65, -48, -15, 3, 24, 45], [-50, -30, 0, 20, 40, 65])
    xyz[:6, 1] = rng.uniform(-6, 6, 6)
    xyz[6:8, 0] = rng.uniform(-26, -19, 2)
    xyz[6:8, 1] = rng.uniform(12, 34, 2) * [1, -1]
    xyz[8:, 0] = rng.uniform(21, 28, 2)
    xyz[8:, 1] = rng.uniform(13, 20, 2) * [1, -1]
    velocity = np.zeros_like(xyz)
    speed = rng.uniform(.8, 1.8, USERS) * rng.choice([-1, 1], USERS)
    velocity[:6, 0] = speed[:6]
    velocity[6:, 1] = speed[6:]
    return xyz, velocity


def effective_db(h, tx_dbm=TX_DBM, interference_dbm=INTERFERENCE_DBM):
    """Equal power per tone. Match mean Gaussian-input capacity across tones."""
    if h.shape[-1] != TONES or not np.isfinite(h).all():
        raise ValueError('Expected finite unnormalized frequency responses for 120 tones')
    noise_w = 1.380649e-23 * TEMPERATURE * TONES * SPACING * 10**(NF_DB / 10)
    denominator_w = noise_w + 10**((interference_dbm - 30) / 10)
    gain = np.square(np.abs(h).astype(np.float64))
    linear = gain * 10**((tx_dbm - 30) / 10) / denominator_w
    equivalent = np.expm1(np.log1p(linear).mean(axis=-1))
    return 10 * np.log10(np.maximum(equivalent, 1e-12))


def setup(rt):
    scene = rt.load_scene(getattr(rt.scene, SCENE))
    scene.frequency = CARRIER
    scene.bandwidth = TONES * SPACING
    scene.tx_array = scene.rx_array = rt.PlanarArray(
        num_rows=1, num_cols=1, pattern='iso', polarization='V')
    scene.add(rt.Transmitter(name='tx', position=TX, power_dbm=TX_DBM))
    for i, pos in enumerate(routes(0)[0]):
        scene.add(rt.Receiver(name=f'u{i}', position=pos.tolist()))
    return scene


def place(scene, xyz, velocity):
    for i, (point, speed) in enumerate(zip(xyz, velocity)):
        receiver = scene.get(f'u{i}')
        receiver.position = point.tolist()
        receiver.velocity = speed.tolist()


def trace(scene, solver, frequencies, seed, slots, *, route_fn=routes, on_first=None):
    xyz, velocity = route_fn(seed)
    sinr = np.empty((slots, USERS), np.float32)
    counts, direct = [], []
    for start in range(0, slots, BLOCK):
        place(scene, xyz + velocity * (start * SLOT_S), velocity)
        paths = solver(scene, max_depth=3, samples_per_src=50_000,
                       max_num_paths_per_src=100_000, los=True, specular_reflection=True,
                       diffraction=True, refraction=False, diffuse_reflection=False, seed=42)
        valid = paths.valid.numpy()[:, 0, :]
        interactions = paths.interactions.numpy()[:, :, 0, :]
        if start == 0 and on_first is not None:
            on_first(paths, valid, interactions)
        counts.append(valid.sum(-1))
        direct.append(np.any(valid & (interactions == 0).all(0), axis=-1))
        length = min(BLOCK, slots - start)
        # Keep physical attenuation. Doppler evolves the complex channel between solves.
        h = paths.cfr(frequencies, sampling_frequency=1/SLOT_S, num_time_steps=length,
                      normalize=False, normalize_delays=False, out_type='numpy')
        sinr[start:start+length] = effective_db(h[:, 0, 0, 0, :, :]).T
    if not np.isfinite(sinr).all() or np.max(counts) == 0:
        raise RuntimeError(f'Invalid RT output for route seed {seed}')
    return sinr, xyz, velocity, np.stack(counts), np.stack(direct)


def generate(output, episodes=32, tests=5, slots=256):
    import sionna.rt as rt
    import mitsuba as mi

    if not (1 <= slots <= 512 and episodes >= 1 and tests >= 1):
        raise ValueError('Use 1..512 slots and positive split sizes')
    if output.suffix != '.npz' or output.exists():
        raise ValueError('Supply a new .npz path to avoid replacing cached traces')
    scene = setup(rt)
    solver = rt.PathSolver()
    frequencies = mi.Float((np.arange(TONES, dtype=np.float32) - TONES//2) * SPACING)
    print('Sionna RT', rt.__version__, mi.variant(), SCENE, flush=True)
    meta = dict(scene=SCENE, version=rt.__version__, backend=mi.variant(), tx_m=TX,
                tx_dbm=TX_DBM, interference_dbm=INTERFERENCE_DBM, noise_figure_db=NF_DB,
                temperature_K=TEMPERATURE, carrier_hz=CARRIER, spacing_hz=SPACING,
                tones=TONES, slot_s=SLOT_S, geometry_interval_slots=BLOCK,
                mapping='mean log2(1+SINR) over tones', solver_seed=42, max_depth=3,
                samples_per_src=50000, max_num_paths_per_src=100000)
    data = {'metadata': json.dumps(meta)}
    for split, seeds in [('train', np.arange(episodes)), ('test', np.arange(tests)+episodes+1000)]:
        rows = []
        for seed in seeds:
            rows.append(trace(scene, solver, frequencies, int(seed), slots))
            if len(rows) == 1 or len(rows) % 4 == 0:
                print(split, len(rows), '/', len(seeds), flush=True)
        data[split+'_seed'] = seeds
        for suffix, values in zip(('', '_xyz', '_velocity', '_paths', '_los'), zip(*rows)):
            data[split+suffix] = np.stack(values)
        print(split, data[split].shape, 'dB percentiles',
              np.percentile(data[split], [0, 5, 50, 95, 100]).round(2),
              'LOS fraction', data[split+'_los'].mean(), flush=True)
    with output.open('xb') as f:
        np.savez_compressed(f, **data)


def render(cache, output):
    """Render test trajectory zero with only first-order paths for legibility."""
    import sionna.rt as rt

    scene = setup(rt)
    with np.load(cache) as data:
        place(scene, data['test_xyz'][0], data['test_velocity'][0])
    # Show two receivers from the first test route, one visible and one occluded.
    for i in range(USERS):
        if i not in (5, 8):
            scene.remove(f'u{i}')
    paths = rt.PathSolver()(scene, max_depth=1, samples_per_src=50000,
                            max_num_paths_per_src=100000, refraction=False,
                            diffraction=True, seed=42)
    camera = rt.Camera(position=[8, -41, 196], look_at=[0, 0, 5])
    scene.render_to_file(camera=camera, filename=str(output), paths=paths, fov=50,
                         resolution=(1280, 860), num_samples=96, show_orientations=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    parser.add_argument('--episodes', type=int, default=32)
    parser.add_argument('--tests', type=int, default=5)
    parser.add_argument('--slots', type=int, default=256)
    parser.add_argument('--render', type=Path, help='Render an existing cache instead of tracing')
    args = parser.parse_args()
    if args.render:
        render(args.cache, args.render)
    else:
        generate(args.cache, args.episodes, args.tests, args.slots)
