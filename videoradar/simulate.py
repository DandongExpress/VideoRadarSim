"""The main function: a moving person in, radar data with pose labels out."""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import torch

from videoradar.body import Body, MeshBody
from videoradar.motion import Motion
from videoradar.radar import Radar, load_radar
from videoradar.scatter import Reflection
from videoradar.signal import Room, add_noise, static_echoes, surface_echoes


@dataclass
class Recording:
    """Simulated radar data and the pose at the middle of every radar frame."""

    adc: torch.Tensor  #: complex64 [T, virtual antennas, samples, chirps]
    joints: np.ndarray  #: [T, 26, 3] metres, world frame
    radar: Radar
    name: str = 'motion'
    info: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.joints)

    @property
    def pose(self):
        """[T, 26, 3] in mm relative to the hips, the labels of mmRadPose and RadarHPE-Toolbox."""
        return ((self.joints - self.joints[:, :1]) * 1000).astype(np.float32)

    def save(self, path):
        """An .npz file with ``adc`` int16 [T, antennas, samples, chirps, 2 (re, im)] like a real capture, ``pose`` in mm relative
        to the hips, and ``joints`` in metres."""
        adc = torch.view_as_real(self.adc).round().clamp(-32768, 32767).to(torch.int16).numpy()
        np.savez_compressed(path, adc=adc, pose=self.pose, joints=self.joints, radar=self.radar.name)


def instants(points, fps, half):
    """Positions ``half`` seconds before, at, and ``half`` seconds after every frame: ``[T, ...]`` -> ``[T, 3, ...]``.

    Velocity and acceleration come from five-point differences, which keep the speed of fast movements (at 15 Hz, a simple
    difference loses 11 % of a 2 Hz movement). Differentiable.
    """
    if len(points) < 2:
        return torch.stack([points] * 3, 1)
    # extended in a straight line at both ends, so that the first and the last frame keep their speed
    first, last = points[:1], points[-1:]
    step0, step1 = points[1:2] - first, last - points[-2:-1]
    q = torch.cat([first - 2 * step0, first - step0, points, last + step1, last + 2 * step1])
    speed = (q[:-4] - 8 * q[1:-3] + 8 * q[3:-1] - q[4:]) / 12 * fps
    bend = (q[1:-3] - 2 * q[2:-2] + q[3:-1]) * fps ** 2
    return torch.stack([points - speed * half + bend * half ** 2 / 2, points,
                        points + speed * half + bend * half ** 2 / 2], 1)


def frames(motion: Motion, radar='ti_iwr6843aop', room=Room(), reflection=Reflection(), noise=True, points=4000, seed=0,
           device=None, batch=None):
    """Like :func:`simulate`, but yields ``(adc, joints)`` in batches, for recordings that do not fit into memory."""
    radar = load_radar(radar)
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    batch = batch or (32 if device.type == 'cuda' else 4)
    motion = motion.resampled(radar.frame_rate_hz)
    if motion.vertices is None:
        body, source = Body(motion.joints, points, seed), motion.joints
    else:
        body, source = MeshBody(motion.vertices, motion.faces, points, seed), motion.vertices
    offset = np.asarray(source) - np.asarray(radar.position, dtype=np.float32)
    if (offset @ radar.axes()[1]).min() < 0:
        raise ValueError('a part of the person is behind the radar. Move the person with motion.placed(distance=...)')
    farthest = float(np.linalg.norm(offset, axis=-1).max())
    if farthest > radar.max_range:
        warnings.warn(f'the person is up to {farthest:.1f} m away, but {radar.name} measures {radar.max_range:.1f} m; '
                      'echoes from beyond are folded to a shorter distance, as in a real radar', stacklevel=2)
    phase = 2 * math.pi * torch.rand(len(body.area), generator=torch.Generator().manual_seed(seed)).to(device)
    moving = instants(torch.as_tensor(source, dtype=torch.float32, device=device), radar.frame_rate_hz, radar.frame_time_s / 2)
    still = static_echoes(radar, room, seed=seed).to(device)[None, :, :, None] if room.static else 0
    for i in range(0, len(moving), batch):
        surface = body(moving[i:i + batch].flatten(0, 1))
        p, n = (x.unflatten(0, (-1, 3)) for x in (surface.points, surface.normals))
        adc = surface_echoes(p, n[:, 1], surface.area, radar, reflection, room, phase, seed) + still
        if noise:
            adc = add_noise(adc, radar, seed * 100003 + i)
        yield adc * radar.adc_gain, motion.joints[i:i + batch]


def simulate(motion: Motion, radar='ti_iwr6843aop', **options) -> Recording:
    """Simulate what the radar measures while a person moves.

    Args:
        motion: see :class:`~videoradar.motion.Motion`, :func:`~videoradar.library.movement` and
            :func:`~videoradar.video.motion_from_video`. It is resampled to the frame rate of the radar.
        radar: name of a built-in radar, a YAML file, or a :class:`~videoradar.radar.Radar`.
        room: a :class:`~videoradar.signal.Room`; an empty space by default.
        reflection: roughness and reflectivity of the skin, see :class:`~videoradar.scatter.Reflection`.
        noise: add the thermal noise of the receiver.
        points: number of points on the skin.
        seed: for skin roughness, room and noise. The same seed gives the same data.
        device: 'cuda' or 'cpu'; by default the GPU, if there is one.
        batch: radar frames computed at once.
    """
    radar = load_radar(radar)
    adc, joints = zip(*((a.cpu(), j) for a, j in frames(motion, radar, **options)))
    return Recording(torch.cat(adc), np.concatenate(joints), radar, motion.name, dict(motion.info))
