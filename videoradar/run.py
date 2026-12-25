"""One command for all videos in a folder: video -> room -> human mesh -> radar data and an animation of all steps."""
from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import yaml

from videoradar.radar import load_radar
from videoradar.signal import Room
from videoradar.simulate import simulate
from videoradar.version import __version__

VIDEOS = ('.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v')
SETTINGS = {'start_distance': None, 'fov': None, 'height': None, 'start': 0.0, 'seconds': 10.0, 'radar': 'ti_iwr1843boost',
            'room': {}}
ROOM = {'floor': 0.3, 'wall': 0.1, 'diffuse': 0.3, 'static': True}


def find_videos(folder):
    """All videos in the folder, sorted by name."""
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in VIDEOS and not p.name.startswith('.'))


def read_settings(folder):
    """``settings.yaml`` of the folder as a function: file name -> settings of this video."""
    file = Path(folder) / 'settings.yaml'
    given = (yaml.safe_load(file.read_text(encoding='utf-8')) or {}) if file.is_file() else {}
    for name, values in given.items():
        values = values or {}
        wrong = set(values) - set(SETTINGS)
        wrong |= {f'room: {k}' for k in set(values.get('room') or {}) - {f.name for f in fields(Room)}}
        if wrong:
            raise ValueError(f'{file}, {name}: unknown setting {", ".join(sorted(wrong))}. Possible: {", ".join(SETTINGS)}')

    def settings(name):
        everyone, one = given.get('all') or {}, given.get(name) or {}
        room = {**ROOM, **(everyone.get('room') or {}), **(one.get('room') or {})}
        return {**SETTINGS, **everyone, **one, 'room': room}
    return settings


def fitted_room(options, joints):
    """The room of the settings. Sizes that are not given are chosen so that the person has space."""
    far, side = float(joints[..., 1].max()), float(np.abs(joints[..., 0]).max())
    room = Room(**{'back': max(6.0, far + 1), 'width': max(8.0, 2 * side + 2), **options})
    if far > room.back or side > room.width / 2 + abs(room.x):
        print(f'  note: the person walks through a wall ({far:.1f} m away, up to {side:.1f} m to the side). '
              'Check start_distance and the size of the room')
    return room


def process_video(path, out, start_distance, fov, height, start, seconds, radar, room):
    """Write ``recording.npz``, ``motion.npz``, ``story.gif`` and ``story.png`` for one video."""
    from videoradar.scene import story
    from videoradar.video import download_model, motion_from_landmarks, read_images, read_landmarks
    radar, out = load_radar(radar), Path(out)
    landmarks = read_landmarks(path, download_model(), seconds, start=start)
    motion = motion_from_landmarks(**landmarks, fov_deg=fov, height=height, distance=start_distance)
    motion = motion.resampled(radar.frame_rate_hz).with_mesh()
    room = fitted_room(room, motion.joints)
    recording = simulate(motion, radar, room=room)
    out.mkdir(parents=True, exist_ok=True)
    recording.save(out / 'recording.npz')
    motion.save(out / 'motion.npz')
    images = read_images(path, motion.info['start'] + np.arange(len(motion)) / radar.frame_rate_hz)
    story(images, motion, recording, room, out / 'story.gif', out / 'story.png',
          fov_deg=motion.info['fov_deg'], camera_height=motion.info['camera_height'])
    hips = np.linalg.norm(motion.joints[:, 0, :2], axis=-1)
    print(f'  {len(recording)} radar frames, person {hips.min():.1f} to {hips.max():.1f} m away -> {out}/')
    if start_distance is None and fov is None:
        print(f'  note: distances assume a camera with {motion.info["fov_deg"]:.0f} degrees across the picture. '
              'Give start_distance in settings.yaml to correct them')


def process_folder(folder='videos', out='outputs', again=False):
    """Find the videos in ``folder`` and simulate each one. Finished ones are skipped until they or their settings change.

    Returns the names of the videos that failed.
    """
    folder, out = Path(folder), Path(out)
    videos = find_videos(folder) if folder.is_dir() else []
    if not videos:
        raise FileNotFoundError(f'no video in {folder}/. Put one there ({", ".join(VIDEOS)}) and run this command again')
    settings, failed, stems = read_settings(folder), [], [v.stem for v in videos]
    for i, path in enumerate(videos):
        print(f'[{i + 1}/{len(videos)}] {path.name}')
        result = out / (path.stem if stems.count(path.stem) == 1 else path.name)
        options, stat = settings(path.name), path.stat()
        state = json.dumps({'settings': options, 'size': stat.st_size, 'time': stat.st_mtime, 'version': __version__})
        done = result / 'done.json'
        if done.is_file() and done.read_text() == state and not again:
            print(f'  done before -> {result}/story.gif')
            continue
        try:
            process_video(path, result, **options)
        except (ValueError, OSError) as error:
            print(f'  FAILED: {error}')
            failed.append(path.name)
            continue
        done.write_text(state)
    print(f'{len(videos) - len(failed)} of {len(videos)} videos are ready in {out}/')
    return failed
