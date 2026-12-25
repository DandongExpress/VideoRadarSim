"""A closed triangle mesh of a person around a skeleton, without a licensed body model.

The parts of :mod:`videoradar.body` are blended into one smooth surface in a standing pose with the arms held out. The
surface then follows the skeleton: every vertex moves with the parts next to it (linear blend skinning). The mesh keeps its
triangles over time, so the radar sees the right speed at every point of the skin.
"""
from __future__ import annotations

import numpy as np
import torch

from videoradar.body import PARTS, Body
from videoradar.skeleton import INDEX, JOINTS

ARMS_OUT = 50  # degrees between the arms and the body in the rest pose


def rest_pose(joints):
    """The person of ``joints`` [T, 26, 3], standing upright with the arms out and facing +y: ``[26, 3]``."""
    j = {name: joints[:, i] for name, i in INDEX.items()}
    length = lambda a, b: float((j[a] - j[b]).norm(dim=-1).median())
    both = lambda a, b: (length(f'left {a}', f'left {b}') + length(f'right {a}', f'right {b}')) / 2
    out = {'hips': np.zeros(3)}
    for a, b in (('hips', 'spine'), ('spine', 'chest'), ('chest', 'neck'), ('neck', 'head'), ('head', 'head top')):
        out[b] = out[a] + [0, 0, length(a, b)]
    down, side = np.cos(np.radians(ARMS_OUT)), np.sin(np.radians(ARMS_OUT))
    hip, shoulder = length('left hip', 'right hip') / 2, length('left shoulder', 'right shoulder') / 2
    foot = max((length('left ankle', 'left toe tip') + length('right ankle', 'right toe tip')) / 2, .05)
    for name, s in (('right', 1), ('left', -1)):
        arm, leg = np.array([s * side, 0, -down]), np.array([s * .07, 0, -1])
        out[f'{name} collar'] = out['neck'] + [s * shoulder * .2, 0, -.01]
        out[f'{name} shoulder'] = out['neck'] + [s * shoulder, 0, -.04]
        out[f'{name} hip'] = np.array([s * hip, 0, 0])
        for chain, direction in ((('shoulder', 'elbow', 'wrist', 'hand tip'), arm), (('hip', 'knee', 'ankle'), leg)):
            for a, b in zip(chain, chain[1:]):
                out[f'{name} {b}'] = out[f'{name} {a}'] + direction * both(a, b)
        forward = np.array([s * .1, .92, -.38])
        out[f'{name} toes'] = out[f'{name} ankle'] + forward * foot * .7
        out[f'{name} toe tip'] = out[f'{name} ankle'] + forward * foot
    return torch.tensor(np.stack([out[name] for name in JOINTS]), dtype=torch.float64)


def _distance(p, size, bone, shape):
    """Approximate distance in metres of the points ``p`` (side, front, along the bone) from the surface of one body part."""
    w0, w1, d0, d1 = size
    x, y, z = p.unbind(-1)
    if shape == 'ellipsoid':
        w, d, half = (w0 + w1) / 2, (d0 + d1) / 2, bone / 2
        q = torch.sqrt((x / w) ** 2 + (y / d) ** 2 + ((z - half) / half) ** 2)
        return (q - 1) * min(w, d, half)
    u = (z / bone).clamp(0, 1)
    w, d = w0 + (w1 - w0) * u, d0 + (d1 - d0) * u
    beyond = (z - u * bone) / torch.minimum(w, d)  # a round cap at both ends
    return (torch.sqrt((x / w) ** 2 + (y / d) ** 2 + beyond ** 2) - 1) * torch.minimum(w, d)


def surface_net(field, origin, step):
    """Zero surface of a field ``[X, Y, Z]`` that is negative inside: vertices ``[V, 3]`` and faces ``[F, 3]``, looking outwards.

    Naive surface nets (Gibson 1998): one vertex in every cell that the surface crosses, two triangles for every crossed edge.
    """
    inside = field < 0
    corners = np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing='ij'), -1).reshape(-1, 3)
    cut = lambda a, c: a[tuple(slice(k, n - 1 + k) for k, n in zip(c, a.shape))]
    count = sum(cut(inside, c).astype(int) for c in corners)
    cells = np.argwhere((count > 0) & (count < 8))
    number = np.full(count.shape, -1)
    number[tuple(cells.T)] = np.arange(len(cells))
    total, hits = np.zeros((len(cells), 3)), np.zeros((len(cells), 1))
    for a in corners:
        for axis in range(3):
            if a[axis] == 0:
                b = a.copy()
                b[axis] = 1
                fa, fb = (field[tuple((cells + c).T)] for c in (a, b))
                crossed = (fa < 0) != (fb < 0)
                t = np.where(crossed, fa / np.where(crossed, fa - fb, 1), 0)
                total += (a + t[:, None] * (b - a)) * crossed[:, None]
                hits += crossed[:, None]
    vertices = origin + (cells + total / hits) * step
    faces = []
    for axis in range(3):
        u, v = np.eye(3, dtype=int)[(axis + 1) % 3], np.eye(3, dtype=int)[(axis + 2) % 3]
        lower = [slice(None)] * 3
        lower[axis] = slice(0, -1)
        upper = [slice(None)] * 3
        upper[axis] = slice(1, None)
        a, b = inside[tuple(lower)], inside[tuple(upper)]
        for edges, order in ((np.argwhere(a & ~b), (0, 1, 2, 3)), (np.argwhere(~a & b), (3, 2, 1, 0))):
            around = [number[tuple((edges - k).T)] for k in (u + v, v, 0 * u, u)]
            q = np.stack([around[k] for k in order], 1)
            faces += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    return vertices, np.concatenate(faces)


class HumanMesh:
    """A mesh with the bone lengths and the height of the person in ``joints`` [T, 26, 3].

    ``faces`` is [F, 3]; calling the object with joints gives vertices ``[T, V, 3]``. ``step``: size of the triangles in metres.
    """

    def __init__(self, joints, step=0.02, blend=0.012):
        joints = torch.as_tensor(np.asarray(joints), dtype=torch.float64)
        self.body = Body(joints, points=100)
        rest = rest_pose(joints)[None]
        low, high = rest[0].min(0).values - .15, rest[0].max(0).values + .15
        axes = [torch.arange(float(a), float(b), step, dtype=torch.float64) for a, b in zip(low, high)]
        grid = torch.stack(torch.meshgrid(*axes, indexing='ij'), -1)
        field = self._parts(grid.reshape(-1, 3), rest)[1]
        joined = -blend * torch.logsumexp(-field / blend, 0)
        vertices, self.faces = surface_net(joined.reshape(grid.shape[:3]).numpy(), low.numpy(), step)
        self.local, near = self._parts(torch.tensor(vertices), rest)
        self.weights = torch.softmax(-near / .02, 0)  # [parts, V]

    def _frames(self, joints):
        """Start, axes (side, front, along) and stretch of every part: lists of [T, 3], [T, 3, 3], [T]."""
        for (a, _, _, bone, _, _), (start, end, side, front, axis) in zip(self.body.parts, self.body.frames(joints)):
            yield start, torch.stack([side, front, axis], -1), (end - start).norm(dim=-1) / max(bone, 1e-3)

    def _parts(self, p, rest):
        """Local coordinates [parts, N, 3] of points in the rest pose, and their distance from every part [parts, N]."""
        local, distance = [], []
        for (start, axes, _), (_, _, size, bone, shape, _) in zip(self._frames(rest), self.body.parts):
            q = (p - start) @ axes[0]
            local.append(q)
            distance.append(_distance(q, size, max(bone, .02), shape))
        return torch.stack(local), torch.stack(distance)

    def colors(self):
        """A colour for every triangle, [F, 3]: shirt, trousers, shoes, skin, hair, eyes and mouth. For pictures only."""
        skin, hair, shirt, trousers, shoes = (.87, .67, .55), (.16, .11, .09), (.20, .42, .70), (.20, .21, .25), (.93, .93, .93)
        wear = {'head': skin, 'neck': skin, 'forearm': skin, 'hand': skin, 'thigh': trousers, 'shank': trousers, 'foot': shoes}
        part = self.weights.argmax(0).numpy()
        color = np.array([wear.get(name.split()[-1], shirt) for name, *_ in PARTS])[part]
        k = [name for name, *_ in PARTS].index('head')
        side, front, up = self.local[k].numpy().T
        up, head, face = up / up[part == k].max(), part == k, (part == k) & (front > .03)
        color[head & ((front < .02) | (up > .78))] = hair
        color[face & (abs(abs(side) - .033) < .014) & (abs(up - .52) < .07)] = (.05, .05, .05)
        color[face & (abs(side) < .026) & (abs(up - .2) < .05)] = (.65, .25, .25)
        return color[self.faces].mean(1)

    def __call__(self, joints):
        joints = torch.as_tensor(np.asarray(joints), dtype=torch.float64)
        total = 0
        for (start, axes, stretch), q, w in zip(self._frames(joints), self.local, self.weights):
            q = q[None] * torch.stack([torch.ones_like(stretch), torch.ones_like(stretch), stretch], -1)[:, None]
            total = total + w[None, :, None] * (start[:, None] + q @ axes.transpose(1, 2))
        return total.float().numpy()
