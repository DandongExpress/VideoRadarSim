"""Write simulated recordings in the formats that the other projects read."""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from videoradar.motion import Motion
from videoradar.process import rad_cube, range_doppler
from videoradar.radar import load_radar
from videoradar.signal import Room
from videoradar.simulate import frames
from videoradar.version import __version__

RANGE_BINS, DOPPLER_BINS = 48, 48
#: Numbers of the exercises in the recording names of mmRadPose. Movements that it does not have start at 20, all others are 99
ACTIONS = {'raise_arms': 3, 'curl': 4, 'lunge': 7, 'squat': 9, 'walk': 20, 'wave': 21, 'stand': 22}


def recording_names(motions):
    """Names like those of mmRadPose, p<person>_an<orientation>_ac<exercise>_r<repetition>. The simulated people have numbers from
    101 on, so that they are never mistaken for the real ones."""
    names, seen = [], {}
    for m in motions:
        person = int(m.info.get('person', 101))
        key = f'p{person}_an{round(m.heading() / 45) % 8}_ac{ACTIONS.get(m.name, 99)}'
        names.append(f'{key}_r{seen.setdefault(key, 0)}')
        seen[key] += 1
    return names


def write_dataset(folder, motions, radar='ti_iwr6843aop', room=Room(), layout='auto', split='train', max_range=8.0, seed=0,
                  progress=True, **options):
    """Simulate a list of motions and save the data with their labels.

    Layouts:

    * ``'mmradpose'``: ``spec.npy, pose.npy, rec.npy, frame.npy, info.json``. RadarHPE-Toolbox opens the folder with
      ``create_dataset('mmradpose', root=folder, split='all')``; PULSE, Agile and PPPR read the same files. Needs the antennas of
      mmRadPose.
    * ``'rad'``: ``<split>/seq_0000/rad.npy`` and ``pose.npy``, range x azimuth x Doppler. RadarHPE-Toolbox opens it with
      ``create_dataset('xrf55', root=folder, split=split)``, also ``'mmvr'``. For every other radar.
    * ``'auto'``: the first one if the radar allows it.

    Args:
        room: one :class:`~videoradar.signal.Room`, or 'random' for another room in every recording.
        max_range: metres kept in the layout 'rad'.
        **options: passed to :func:`videoradar.simulate`.
    """
    motions = [motions] if isinstance(motions, Motion) else list(motions)
    if not motions:
        raise ValueError('no motions given')
    radar, folder = load_radar(radar), Path(folder)
    fits = radar.virtual_antennas().tolist() == load_radar('ti_iwr6843aop').virtual_antennas().tolist()
    fits = fits and radar.samples >= RANGE_BINS and radar.loops >= DOPPLER_BINS
    if layout == 'auto':
        layout = 'mmradpose' if fits else 'rad'
    if layout == 'mmradpose' and not fits:
        raise ValueError('the layout "mmradpose" needs the virtual antennas of the IWR6843AOP; use layout="rad"')
    if layout not in ('mmradpose', 'rad'):
        raise ValueError('layout must be "auto", "mmradpose" or "rad"')
    if (folder / 'info.json').exists() or (folder / split).exists():
        raise FileExistsError(f'{folder} already holds a data set; choose another folder or delete it')
    folder.mkdir(parents=True, exist_ok=True)

    motions = [m.resampled(radar.frame_rate_hz) for m in motions]
    names, lengths = recording_names(motions), [len(m) for m in motions]
    hips = [m.joints[:, 0] for m in motions]
    rooms = [Room.random(seed + i, float(h[:, 1].mean() - radar.position[1])) if isinstance(room, str) else room
             for i, h in enumerate(hips)]
    pose = np.concatenate([(m.joints - m.joints[:, :1]) * 1000 for m in motions]).astype(np.float32)
    start = np.concatenate([[0], np.cumsum(lengths)])
    if layout == 'mmradpose':
        spec = np.lib.format.open_memmap(folder / 'spec.npy', 'w+', np.float16,
                                         (int(start[-1]), len(radar.channels()), RANGE_BINS, DOPPLER_BINS, 2))
    for i, motion in enumerate(tqdm(motions, disable=not progress, unit='recording')):
        row, rad = int(start[i]), []
        for adc, _ in frames(motion, radar, room=rooms[i], seed=seed + i, **options):
            if layout == 'mmradpose':
                z = torch.view_as_real(range_doppler(adc, RANGE_BINS, DOPPLER_BINS)).half().cpu().numpy()
                spec[row:row + len(z)] = z
                row += len(z)
            else:
                rad.append(rad_cube(adc, radar, max_range=max_range).half().cpu().numpy())
        if layout == 'rad':
            target = folder / split / f'seq_{i:04d}'
            target.mkdir(parents=True)
            np.save(target / 'rad.npy', np.concatenate(rad))
            np.save(target / 'pose.npy', pose[start[i]:start[i + 1]])
    if layout == 'mmradpose':
        spec.flush()
        np.save(folder / 'pose.npy', pose)
        np.save(folder / 'rec.npy', np.repeat(np.arange(len(names)), lengths).astype(np.int32))
        np.save(folder / 'frame.npy', np.concatenate([np.arange(n) for n in lengths]).astype(np.int32))
    # where the person stood, which the labels do not say
    np.save(folder / 'position.npy', np.concatenate(hips).astype(np.float32))
    info = {'recordings': names, 'lengths': lengths, 'simulated': True, 'generator': f'VideoRadarSim {__version__}', 'seed': seed,
            'radar': asdict(radar), 'motions': [{'name': m.name, **m.info} for m in motions], 'rooms': [asdict(r) for r in rooms]}
    (folder / 'info.tmp').write_text(json.dumps(info, indent=1))
    os.replace(folder / 'info.tmp', folder / 'info.json')  # exists only when everything else is complete
    return folder


def merge_datasets(folder, *sources, chunk=256):
    """Join data sets of the layout 'mmradpose' in one folder, for example real and simulated ones.

    PULSE, Agile and PPPR split one folder by the number of the person. Simulated people have numbers from 101, so they become
    training data, and validation and test stay as they are, with real recordings only.
    """
    folder, sources = Path(folder), [Path(s) for s in sources]
    if (folder / 'info.json').exists():
        raise FileExistsError(f'{folder} already holds a data set; choose another folder or delete it')
    infos = [json.loads((s / 'info.json').read_text()) for s in sources]
    names = [name for info in infos for name in info['recordings']]
    if len(set(names)) < len(names):
        raise ValueError('the data sets have recordings with the same name')
    folder.mkdir(parents=True, exist_ok=True)
    first = np.cumsum([0] + [len(info['recordings']) for info in infos])
    load = lambda name: [np.load(s / f'{name}.npy', mmap_mode='r') for s in sources]
    np.save(folder / 'rec.npy', np.concatenate([r + n for r, n in zip(load('rec'), first)]).astype(np.int32))
    np.save(folder / 'frame.npy', np.concatenate(load('frame')).astype(np.int32))
    np.save(folder / 'pose.npy', np.concatenate(load('pose')).astype(np.float32))
    parts, row = load('spec'), 0
    spec = np.lib.format.open_memmap(folder / 'spec.npy', 'w+', np.float16, (sum(map(len, parts)), *parts[0].shape[1:]))
    for part in parts:
        for i in range(0, len(part), chunk):
            block = part[i:i + chunk]
            spec[row:row + len(block)] = block
            row += len(block)
    spec.flush()
    info = {'recordings': names, 'lengths': np.bincount(np.load(folder / 'rec.npy'), minlength=len(names)).tolist(),
            'sources': [{'folder': str(s), 'simulated': bool(i.get('simulated'))} for s, i in zip(sources, infos)]}
    (folder / 'info.json').write_text(json.dumps(info, indent=1))
    return folder
