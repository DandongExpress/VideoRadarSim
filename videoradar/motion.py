"""Moving people: 26 joints over time, in metres, in the world frame of :mod:`videoradar.radar` (x right, y away, z up)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from videoradar.skeleton import INDEX, JOINTS

FEET = [INDEX[f'{side} {part}'] for side in ('left', 'right') for part in ('ankle', 'toes', 'toe tip')]
SOLE = 0.03  # metres between the lowest foot joint and the floor


@dataclass
class Motion:
    """``joints`` ``[T, 26, 3]`` (order: :data:`videoradar.skeleton.JOINTS`) at ``fps`` frames per second.

    ``vertices`` ``[T, V, 3]`` and ``faces`` ``[F, 3]`` (outward, counter-clockwise) are optional: a body mesh that replaces the
    built-in body.
    """

    joints: np.ndarray
    fps: float
    name: str = 'motion'
    vertices: np.ndarray | None = None
    faces: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.joints = np.asarray(self.joints, dtype=np.float32)
        if self.joints.ndim != 3 or self.joints.shape[1:] != (len(JOINTS), 3):
            raise ValueError(f'joints must be [frames, {len(JOINTS)}, 3], got {self.joints.shape}. '
                             'Use Motion.from_joints for other skeletons')
        if not np.isfinite(self.joints).all():
            raise ValueError('the joints contain values that are not finite')
        if self.fps <= 0:
            raise ValueError('fps must be positive')
        if (self.vertices is None) != (self.faces is None):
            raise ValueError('a mesh needs both vertices and faces')
        if self.vertices is not None:
            self.vertices = np.asarray(self.vertices, dtype=np.float32)
            self.faces = np.asarray(self.faces, dtype=np.int64)
            if len(self.vertices) != len(self.joints):
                raise ValueError(f'{len(self.vertices)} frames of vertices, but {len(self.joints)} frames of joints')

    def __len__(self):
        return len(self.joints)

    @property
    def seconds(self):
        return len(self) / self.fps

    def _change(self, f, **kwargs):
        """Apply ``f`` to all points."""
        return replace(self, joints=f(self.joints), vertices=None if self.vertices is None else f(self.vertices), **kwargs)

    def part(self, start, stop):
        """The frames from ``start`` to ``stop``."""
        return self._change(lambda p: p[start:stop])

    def with_mesh(self, step=0.02):
        """The same movement with a closed human mesh around the skeleton, see :mod:`videoradar.mesh`."""
        from videoradar.mesh import HumanMesh
        mesh = HumanMesh(self.joints, step)
        return replace(self, vertices=mesh(self.joints), faces=mesh.faces)

    def moved(self, x=0.0, y=0.0, z=0.0):
        return self._change(lambda p: p + np.array([x, y, z], np.float32))

    def turned(self, degrees):
        """Turn around the vertical axis through the mean position of the hips. Positive is to the left, seen from above."""
        a, centre = math.radians(degrees), self.joints[:, 0].mean(0) * [1, 1, 0]
        turn = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        return self._change(lambda p: ((p - centre) @ turn.T + centre).astype(np.float32))

    def heading(self):
        """Direction of view on average: 0 degrees towards the radar (-y), positive turned to the left as seen from above."""
        right = (self.joints[:, INDEX['right hip']] - self.joints[:, INDEX['left hip']]
                 + self.joints[:, INDEX['right shoulder']] - self.joints[:, INDEX['left shoulder']])
        forward = np.stack([-right[:, 1], right[:, 0]], 1)  # up x right
        forward = (forward / np.linalg.norm(forward, axis=1, keepdims=True).clip(1e-6)).mean(0)
        return math.degrees(math.atan2(forward[0], -forward[1]))

    def placed(self, distance=3.0, x=0.0, heading=None):
        """Put the person in front of the radar: mean hip position at (x, distance), feet on the floor.

        ``heading``: mean direction of view in degrees, 0 towards the radar; None keeps it.
        """
        m = self if heading is None else self.turned(heading - self.heading())
        hips = m.joints[:, 0].mean(0)
        return m.moved(x - hips[0], distance - hips[1]).on_floor()

    def on_floor(self, every_frame=False):
        """Move the feet to the floor at z = 0. ``every_frame`` is for sources that lost the height of the hips."""
        lowest = self.joints[:, FEET, 2].min(1)
        shift = SOLE - (lowest if every_frame else np.full(len(self), np.percentile(lowest, 5)))
        return self._change(lambda p: (p + shift[:, None, None] * np.array([0, 0, 1])).astype(np.float32))

    def resampled(self, fps):
        """Cubic interpolation to another frame rate."""
        if abs(fps - self.fps) < 1e-6 or len(self) < 4:
            return self if abs(fps - self.fps) < 1e-6 else replace(self, fps=fps)
        from scipy.interpolate import CubicSpline
        old = np.arange(len(self)) / self.fps
        new = np.arange(int(math.floor(old[-1] * fps + 1e-6)) + 1) / fps
        return self._change(lambda p: CubicSpline(old, p, axis=0)(new).astype(np.float32), fps=fps)

    # files -------------------------------------------------------------------------------------------------------------
    def save(self, path):
        extra = {} if self.vertices is None else {'vertices': self.vertices, 'faces': self.faces}
        np.savez_compressed(path, joints=self.joints, fps=self.fps, name=self.name, info=json.dumps(self.info), **extra)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            if 'joints' not in f or 'fps' not in f:
                raise ValueError(f'{path}: expected the arrays "joints" and "fps", found {list(f)}')
            return cls(f['joints'], float(f['fps']), str(f['name']) if 'name' in f else Path(path).stem,
                       f['vertices'] if 'vertices' in f else None, f['faces'] if 'faces' in f else None,
                       json.loads(str(f['info'])) if 'info' in f else {})

    @classmethod
    def from_joints(cls, joints, fps, layout='mmradpose', up='z', unit='m', name='motion', **mesh):
        """Joints of another skeleton, for example the output of a video-to-body method.

        Args:
            joints: ``[T, J, 3]``.
            layout: 'mmradpose' (26 joints), 'smpl' (the first 22 or more joints of SMPL, SMPL-H or SMPL-X, as given by AMASS,
                WHAM, GVHMR and others), 'mediapipe' (33 landmarks) or 'coco' (17 keypoints).
            up: axis that points up: 'z', 'y' or '-y' (camera coordinates).
            unit: 'm' or 'mm'.
        """
        p = np.asarray(joints, dtype=np.float64) * {'m': 1.0, 'mm': 1e-3}[unit]
        turn = {'z': lambda q: q, 'y': lambda q: q[..., [0, 2, 1]] * [1, -1, 1],
                '-y': lambda q: q[..., [0, 2, 1]] * [1, 1, -1]}[up]
        if mesh:
            mesh['vertices'] = turn(np.asarray(mesh['vertices']) * {'m': 1.0, 'mm': 1e-3}[unit])
        return cls(convert(turn(p), layout), fps, name, **mesh)

    @classmethod
    def from_mmradpose(cls, folder, recording=0, fps=15.0):
        """One recording of data prepared for RadarHPE-Toolbox. Those files hold no position in the room, so the feet are put
        on the floor in every frame. The data are licensed under CC BY-SA 4.0, and so are signals simulated from them."""
        folder = Path(folder)
        names = json.loads((folder / 'info.json').read_text())['recordings']
        number = names.index(recording) if isinstance(recording, str) else recording
        rows = np.flatnonzero(np.load(folder / 'rec.npy') == number)
        pose = np.load(folder / 'pose.npy', mmap_mode='r')[rows[0]:rows[-1] + 1]
        # the recordings are in the same frame as ours, with the person facing the radar
        return cls(np.asarray(pose) / 1000, fps, names[number]).on_floor(every_frame=True)


# other skeletons -------------------------------------------------------------------------------------------------------
SMPL = {name: i for i, name in enumerate((
    'hips', 'left hip', 'right hip', 'spine', 'left knee', 'right knee', 'spine2', 'left ankle', 'right ankle', 'chest',
    'left toes', 'right toes', 'neck', 'left collar', 'right collar', 'head', 'left shoulder', 'right shoulder',
    'left elbow', 'right elbow', 'left wrist', 'right wrist'))}
MEDIAPIPE = {'nose': 0, 'left ear': 7, 'right ear': 8, 'left shoulder': 11, 'right shoulder': 12, 'left elbow': 13,
             'right elbow': 14, 'left wrist': 15, 'right wrist': 16, 'left finger': 19, 'right finger': 20, 'left hip': 23,
             'right hip': 24, 'left knee': 25, 'right knee': 26, 'left ankle': 27, 'right ankle': 28, 'left toe': 31,
             'right toe': 32}
COCO = {'nose': 0, 'left ear': 3, 'right ear': 4, 'left shoulder': 5, 'right shoulder': 6, 'left elbow': 7, 'right elbow': 8,
        'left wrist': 9, 'right wrist': 10, 'left hip': 11, 'right hip': 12, 'left knee': 13, 'right knee': 14,
        'left ankle': 15, 'right ankle': 16}


def convert(p, layout):
    """``[T, J, 3]`` in another layout -> ``[T, 26, 3]``. Joints that the source does not have are placed by proportions."""
    if layout == 'mmradpose':
        return p
    source = {'smpl': SMPL, 'mediapipe': MEDIAPIPE, 'coco': COCO}[layout]
    if p.shape[1] <= max(source.values()):
        raise ValueError(f'layout "{layout}" needs at least {max(source.values()) + 1} joints, got {p.shape[1]}')
    j = {name: p[:, i] for name, i in source.items()}
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-6)
    mix = lambda a, b, t: a + (b - a) * t
    if layout != 'smpl':
        j['hips'], j['neck'] = mix(j['left hip'], j['right hip'], .5), mix(j['left shoulder'], j['right shoulder'], .5)
        up = unit(j['neck'] - j['hips'])
        trunk = np.linalg.norm(j['neck'] - j['hips'], axis=-1, keepdims=True)
        j['spine'], j['chest'] = mix(j['hips'], j['neck'], .22), mix(j['hips'], j['neck'], .5)
        # the line between the shoulder joints lies a little below the base of the neck
        j['neck'] = j['neck'] + up * trunk * .08
        ears = mix(j['left ear'], j['right ear'], .5)
        j['head'] = ears - up * trunk * .08
        j['head top'] = ears + unit(j['head'] - j['neck'] + up * trunk * .2) * trunk * .26
        for side in ('left', 'right'):
            j[f'{side} collar'] = mix(j['neck'], j[f'{side} shoulder'], .2)
    else:
        trunk = np.linalg.norm(j['neck'] - j['hips'], axis=-1, keepdims=True)
        j['head top'] = j['head'] + unit(j['head'] - j['neck']) * trunk * .36
    right = unit(j['right hip'] - j['left hip'])
    up = unit(j['neck'] - j['hips'])
    forward = unit(np.cross(up, right))
    shin = np.mean([np.linalg.norm(j[f'{s} knee'] - j[f'{s} ankle'], axis=-1).mean() for s in ('left', 'right')])
    for side in ('left', 'right'):
        ankle, knee = j[f'{side} ankle'], j[f'{side} knee']
        if f'{side} toe' in j:  # tip of the big toe
            j[f'{side} toe tip'] = j[f'{side} toe']
            j[f'{side} toes'] = mix(ankle, j[f'{side} toe'], .7)
        elif f'{side} toes' in j:
            toes = j[f'{side} toes']
            j[f'{side} toe tip'] = toes + unit(toes - ankle) * shin * .15
        else:  # no feet in the source: at a right angle to the shin, pointing forward
            shank = unit(ankle - knee)
            front = unit(forward - (forward * shank).sum(-1, keepdims=True) * shank)
            j[f'{side} toes'] = ankle + front * shin * .36 + shank * shin * .12
            j[f'{side} toe tip'] = j[f'{side} toes'] + front * shin * .15
        elbow, wrist = j[f'{side} elbow'], j[f'{side} wrist']
        straight = unit(wrist - elbow)
        if f'{side} finger' in j:
            straight = unit(j[f'{side} finger'] - wrist)
        j[f'{side} hand tip'] = wrist + straight * np.linalg.norm(wrist - elbow, axis=-1, keepdims=True) * .68
    return np.stack([j[name] for name in JOINTS], 1)
