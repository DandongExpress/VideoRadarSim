"""A human body around a moving skeleton: points on the skin with normals and areas, no licensed body model needed.

Every body part is an elliptic cylinder or an ellipsoid around one or two joints, with sizes from the anthropometric tables
of Drillis & Contini (1966) and Winter (2009), scaled with the height of the person. The same skin point is followed through
time, so that its movement gives the right Doppler shift. For a more detailed body, hand your own mesh to
:func:`videoradar.simulate`.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from videoradar.skeleton import INDEX, SMALL

# name, from joint, to joint, half width at both ends, half depth at both ends (fractions of the height), shape,
# rest direction (right, forward, up of the body) from which the part swings
PARTS = [
    ('pelvis', 'hips', 'spine', (.098, .088), (.066, .062), 'cylinder', 'up'),
    ('belly', 'spine', 'chest', (.088, .098), (.062, .068), 'cylinder', 'up'),
    ('chest', 'chest', 'neck', (.100, .070), (.068, .050), 'cylinder', 'up'),
    ('neck', 'neck', 'head', (.033, .031), (.033, .031), 'cylinder', 'up'),
    ('head', 'head', 'head top', (.045, .045), (.055, .055), 'ellipsoid', 'up'),
]
for side, out in (('right', 'right'), ('left', 'left')):
    PARTS += [
        (f'{side} shoulder', f'{side} collar', f'{side} shoulder', (.036, .034), (.036, .034), 'cylinder', out),
        (f'{side} upper arm', f'{side} shoulder', f'{side} elbow', (.030, .025), (.030, .025), 'cylinder', out),
        (f'{side} forearm', f'{side} elbow', f'{side} wrist', (.025, .016), (.025, .016), 'cylinder', out),
        (f'{side} hand', f'{side} wrist', f'{side} hand tip', (.024, .024), (.010, .010), 'ellipsoid', out),
        (f'{side} thigh', f'{side} hip', f'{side} knee', (.050, .034), (.052, .034), 'cylinder', 'down'),
        (f'{side} shank', f'{side} knee', f'{side} ankle', (.034, .021), (.034, .023), 'cylinder', 'down'),
        (f'{side} foot', f'{side} ankle', f'{side} toe tip', (.026, .024), (.022, .012), 'ellipsoid', 'forward'),
    ]
REST = {'up': (0, 0, 1), 'down': (0, 0, -1), 'right': (1, 0, 0), 'left': (-1, 0, 0), 'forward': (0, 1, 0)}


@dataclass
class Surface:
    """Points on a moving surface. The first axis is time, the second the skin point."""

    points: torch.Tensor  # [T, N, 3] metres
    normals: torch.Tensor  # [T, N, 3] unit vectors, outwards
    area: torch.Tensor  # [N] square metres that every point stands for


def unit(v, eps=1e-9):
    return v / v.norm(dim=-1, keepdim=True).clamp(min=eps)


def body_frame(joints):
    """[T, 3, 3]: columns are right, forward and up of the trunk."""
    j = lambda name: joints[:, INDEX[name]]
    up = unit(j('neck') - j('hips'))
    right = j('right hip') - j('left hip') + j('right shoulder') - j('left shoulder')
    right = unit(right - (right * up).sum(-1, keepdim=True) * up)
    return torch.stack([right, torch.linalg.cross(up, right), up], -1)


def swing(a, b):
    """Smallest rotation [..., 3, 3] that turns the unit vectors a into b. It adds no spin around the limb."""
    v, c = torch.linalg.cross(a, b), (a * b).sum(-1)
    zero = torch.zeros_like(c)
    k = torch.stack([zero, -v[..., 2], v[..., 1], v[..., 2], zero, -v[..., 0], -v[..., 1], v[..., 0], zero], -1)
    k = k.reshape(*c.shape, 3, 3)
    return torch.eye(3, dtype=a.dtype, device=a.device) + k + k @ k / (1 + c).clamp(min=1e-3)[..., None, None]


class Body:
    """Skin points fixed to a skeleton.

    Args:
        joints: ``[T, 26, 3]`` in metres, any frames of the person. Bone lengths and height are measured on them.
        points: number of skin points. The spacing should be well below the size of a range-angle cell; 4000 is enough for
            the radars included here.
    """

    def __init__(self, joints, points=4000, seed=0):
        joints = torch.as_tensor(joints)
        generator = torch.Generator().manual_seed(seed)
        length = lambda a, b: (joints[:, INDEX[a]] - joints[:, INDEX[b]]).norm(dim=-1).median().item()
        # height = legs + trunk + head, measured along the bones, so that a crouching person does not shrink
        legs = sum(length(f'{s} {a}', f'{s} {b}') for s in ('left', 'right') for a, b in (('hip', 'knee'), ('knee', 'ankle'))) / 2
        trunk = sum(length(a, b) for a, b in (('hips', 'spine'), ('spine', 'chest'), ('chest', 'neck'), ('neck', 'head')))
        self.height = (legs + trunk + length('head', 'head top')) / 0.95  # the ankle is about 5 % above the ground
        self.parts, rough = [], []
        for name, a, b, width, depth, shape, rest in PARTS:
            size = [self.height * s for s in (*width, *depth)]
            bone = length(a, b)
            rough.append(torch.pi * (size[0] + size[1] + size[2] + size[3]) / 2 * max(bone, SMALL))
            self.parts.append((a, b, size, bone, shape, rest))
        total = sum(rough)
        self.samples = []
        for (a, b, size, bone, shape, rest), share in zip(self.parts, rough):
            n = max(8, round(points * share / total))
            # a golden-ratio lattice covers the part evenly
            i = torch.arange(n, dtype=torch.float64)
            u = (i + 0.5) / n
            angle = 2 * torch.pi * ((i * 0.6180339887498949 + torch.rand(1, generator=generator, dtype=torch.float64)) % 1)
            w0, w1, d0, d1 = size
            w, d, half = w0 + (w1 - w0) * u, d0 + (d1 - d0) * u, max(bone, SMALL) / 2
            if shape == 'ellipsoid':
                h = 2 * u - 1
                ring = (1 - h ** 2).sqrt()
            else:
                h, ring = None, torch.ones_like(u)
            x, y = w * ring * angle.cos(), d * ring * angle.sin()
            # area element: |dP/du x dP/dangle| du dangle, every sample stands for 1/n of u and of the angle
            around = 2 * torch.pi * ((w * ring * angle.sin()) ** 2 + (d * ring * angle.cos()) ** 2).sqrt()
            along = torch.zeros_like(u) if h is None else h / half
            normal = torch.stack([angle.cos() * ring / w, angle.sin() * ring / d, along], -1)
            if h is not None:
                # sphere-like: for x = w s cos, y = d s sin, z = half h the element is w d half |normal| dh dangle
                area = 2 * torch.pi * w * d * half * normal.norm(dim=-1) * 2 / n
            else:
                area = around * 2 * half / n
            self.samples.append((u, torch.stack([x, y], -1), unit(normal), area))
        self.area = torch.cat([s[3] for s in self.samples]).float()

    def frames(self, joints):
        """Start, end and the axes (side, front, along) of every body part, each ``[T, 3]``."""
        frame = body_frame(joints)
        for a, b, _, _, _, rest in self.parts:
            start, end = joints[:, INDEX[a]], joints[:, INDEX[b]]
            axis = unit(end - start)
            direction = frame @ torch.tensor(REST[rest], dtype=joints.dtype, device=joints.device)
            turned = swing(direction, axis) @ frame
            # the local axes of the part: for a limb that hangs or stands these are right and forward of the body
            if rest in ('left', 'right'):
                side, front = turned[..., 1], turned[..., 2]
            elif rest == 'forward':
                side, front = turned[..., 0], turned[..., 2]
            else:
                side, front = turned[..., 0], turned[..., 1]
            yield start, end, side, front, axis

    def __call__(self, joints) -> Surface:
        """Skin points for the joints ``[T, 26, 3]`` (metres). Differentiable."""
        points, normals = [], []
        for (start, end, side, front, axis), (u, xy, normal, _) in zip(self.frames(joints), self.samples):
            u, xy, normal = (t.to(joints) for t in (u, xy, normal))
            points.append(start[:, None] + u[None, :, None] * (end - start)[:, None]
                          + xy[None, :, :1] * side[:, None] + xy[None, :, 1:] * front[:, None])
            normals.append(normal[None, :, :1] * side[:, None] + normal[None, :, 1:2] * front[:, None]
                           + normal[None, :, 2:] * axis[:, None])
        return Surface(torch.cat(points, 1), torch.cat(normals, 1), self.area.to(joints))


class MeshBody:
    """Skin points on a triangle mesh with a fixed topology, for example the output of a body model.

    Args:
        vertices: ``[T, V, 3]`` in metres; the mean area over the frames is used.
        faces: ``[F, 3]``. All counter-clockwise or all clockwise seen from outside.
    """

    def __init__(self, vertices, faces, points=4000, seed=0):
        vertices, self.faces = torch.as_tensor(vertices), torch.as_tensor(faces).long()
        some = vertices[:: max(1, len(vertices) // 16)].double()
        a, b, c = (some[:, self.faces[:, k]] for k in range(3))
        normal = torch.linalg.cross(b - a, c - a)
        area = normal.norm(dim=-1).mean(0) / 2
        # the signed volume is negative if the faces look inwards; then the radar would see the far side of the body
        if (normal[0] * (a[0] - some[0].mean(0))).sum() < 0:
            self.faces = self.faces.flip(1)
        generator = torch.Generator().manual_seed(seed)
        # systematic sampling: every triangle gets points in proportion to its area
        steps = (torch.arange(points) + torch.rand(1, generator=generator)) / points * area.sum()
        self.face = torch.searchsorted(area.cumsum(0), steps.double()).clamp(max=len(area) - 1)
        r = torch.rand(points, 2, generator=generator)
        root = r[:, 0].sqrt()
        self.weights = torch.stack([1 - root, root * (1 - r[:, 1]), root * r[:, 1]], -1)
        self.area = torch.full((points,), area.sum().item() / points)

    def __call__(self, vertices) -> Surface:
        corners = vertices[:, self.faces[self.face].to(vertices.device)]  # [T, N, 3 corners, 3]
        points = (corners * self.weights.to(vertices)[None, :, :, None]).sum(2)
        normals = unit(torch.linalg.cross(corners[:, :, 1] - corners[:, :, 0], corners[:, :, 2] - corners[:, :, 0]))
        return Surface(points, normals, self.area.to(vertices))
