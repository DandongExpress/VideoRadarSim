"""Which skin points the radar sees and how strongly they reflect.

Skin and clothes are rough compared with a wavelength of 4 to 5 mm. The reflection of a rough surface with the r.m.s. slope s
is, in the Kirchhoff approximation (Ulaby, Moore & Fung, Microwave Remote Sensing, vol. 2, 1982),

    sigma0(theta) = |R|^2 exp(-tan^2(theta) / (2 s^2)) / (2 s^2 cos^4(theta))        [m^2 of echo area per m^2 of surface]

where theta is the angle between the surface normal and the radar and |R|^2 the reflectivity at normal incidence. For a small
s it becomes a mirror: a sphere of radius a then has the echo area pi a^2 |R|^2, which the tests check. Every skin point keeps
its own random phase, because the roughness is fixed to the skin.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Reflection:
    """``slope``: r.m.s. slope of the surface. ``reflectivity``: |R|^2 at normal incidence; dry skin at 60 GHz has about 0.4
    (Gabriel et al. 1996), clothes and hair scatter a part of it away."""

    slope: float = 0.4
    reflectivity: float = 0.4

    def echo_area(self, cos, area):
        """Echo area in m^2 (radar cross-section) of surface elements seen under the angle with the cosine ``cos``."""
        c = cos.clamp(min=1e-3)
        tan2 = 1 / c ** 2 - 1
        sigma0 = self.reflectivity * torch.exp(-tan2 / (2 * self.slope ** 2)) / (2 * self.slope ** 2 * c ** 4)
        return torch.where(cos > 1e-3, sigma0 * area, torch.zeros_like(cos))


def visible(points, normals, radar_position, cell=0.03, margin=0.06):
    """Which points face the radar with nothing in front of them ``[T, N]``, and the distance of every point ``[T, N]``.

    The view is divided into square cells of ``cell`` metres at the distance of the body. In every cell only the points up to
    ``margin`` metres behind the nearest one are kept, like a depth buffer.
    """
    ray = points - radar_position
    distance = ray.norm(dim=-1)
    facing = -(normals * ray).sum(-1) / distance
    frames, count = distance.shape
    forward = ray.mean(1, keepdim=True)
    forward = forward / forward.norm(dim=-1, keepdim=True)
    up = torch.tensor([0., 0., 1.], dtype=points.dtype, device=points.device).expand_as(forward)
    right = torch.linalg.cross(forward, up)
    right = right / right.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    up = torch.linalg.cross(right, forward)
    depth = (ray * forward).sum(-1).clamp(min=1e-3)
    scale = distance.mean(1, keepdim=True) / cell
    column = ((ray * right).sum(-1) / depth * scale).round().long()
    row = ((ray * up).sum(-1) / depth * scale).round().long()
    column, row = column - column.min(1, keepdim=True).values, row - row.min(1, keepdim=True).values
    width, height = int(column.max()) + 1, int(row.max()) + 1
    index = row * width + column
    nearest = torch.full((frames, width * height), float('inf'), dtype=points.dtype, device=points.device)
    # back sides hide things too, so all points take part
    nearest = nearest.scatter_reduce(1, index, distance.detach(), 'amin')
    return (facing > 0) & (distance <= nearest.gather(1, index) + margin), distance
