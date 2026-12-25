#!/usr/bin/env python3
"""Few real recordings plus many simulated ones: does the simulation help?

Takes the movements of prepared mmRadPose data, simulates every one of them in another random room, and trains the same small
network of RadarHPE-Toolbox twice: with a few real recordings only, and with the simulated ones added. Both are tested on the
real recordings of participant 3, who is never in the training data. Needs RadarHPE-Toolbox and a GPU with 8 GB.

    python examples/mix_with_real.py --real data/mmRadPose            # about 5 minutes

The movements belong to mmRadPose (CC BY-SA 4.0), and so do signals that are simulated from them.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import radarhpe
import torch

import videoradar as vr

FRAMES = 60  # of every recording


def person(name):
    return int(re.match(r'p(\d+)_', name).group(1))


def train(sources, val, iterations, device, seed=0, batch=128):
    """``sources``: list of (range-Doppler cubes, poses); the batches take turns. Returns the error on ``val`` in mm."""
    torch.manual_seed(seed)
    model = radarhpe.create_model('simple_cnn', width=48, device=device)
    poses = torch.cat([pose for _, pose in sources]).to(device)
    model.set_pose_stats(poses.mean(0), poses.std(0) + 1e-3)
    optimizer = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=iterations, pct_start=.1)
    for i in range(iterations):
        radar, pose = sources[i % len(sources)]
        rows = torch.randint(len(pose), (batch,))
        rad = val.to_rad(radar[rows].to(device))
        shift = int(torch.randint(-4, 5, ()))  # the person closer or farther away
        loss = (model(torch.roll(rad, shift, 1)) - pose[rows].to(device)).norm(dim=-1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    model.eval()
    errors = []
    with torch.no_grad():
        for rows in np.array_split(np.arange(0, len(val), 8), 32):
            radar, pose = val.load(rows)
            errors.append((model(val.to_rad(radar.to(device))) - pose.to(device)).norm(dim=-1).mean(1))
    return torch.cat(errors).mean().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--real', required=True, help='mmRadPose, prepared for RadarHPE-Toolbox')
    parser.add_argument('--simulated', default='outputs/mmradpose_movements', help='written on the first run')
    parser.add_argument('--share', type=float, default=.1, help='part of the real training recordings that is used')
    parser.add_argument('--iterations', type=int, default=1800)
    parser.add_argument('--seeds', type=int, default=2)
    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    real, val = (radarhpe.create_dataset('mmradpose', root=args.real, split=s) for s in ('train', 'val'))
    numbers = np.unique(real.recording[real.index])
    random = np.random.default_rng(0)

    if not (Path(args.simulated) / 'info.json').exists():
        motions = []
        for n in numbers:
            motion = vr.Motion.from_mmradpose(args.real, int(n)).placed(random.uniform(2.5, 3.5))
            start = int(random.integers(max(1, len(motion) - FRAMES)))
            motions.append(motion.part(start, start + FRAMES))
            motions[-1].info['person'] = 100 + person(motion.name)
        vr.write_dataset(args.simulated, motions, room='random')
    simulated = radarhpe.create_dataset('mmradpose', root=args.simulated, split='all')
    simulated = simulated.load(range(len(simulated)))

    chosen = np.random.default_rng(1).permutation(numbers)[:max(1, round(args.share * len(numbers)))]
    rows = [r[:FRAMES] for n in chosen for r in [np.flatnonzero(real.recording[real.index] == n)]]
    few = real.load(np.concatenate(rows))
    print(f'{len(chosen)} real recordings with {len(few[1])} frames, {len(simulated[1])} simulated frames, '
          f'tested on {len(val)} real frames of participant 3')
    for name, sources in (('real only', [few]), ('real + simulated', [few, simulated])):
        errors = [train(sources, val, args.iterations, device, seed) for seed in range(args.seeds)]
        print(f'{name:18s} MPJPE ' + ', '.join(f'{e:.1f}' for e in errors) + ' mm', flush=True)


if __name__ == '__main__':
    main()
