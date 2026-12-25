"""From moving surface points to the ADC samples of the radar.

The mixer output of an FMCW radar for one point with the round-trip delay tau is, with the video phase left out,

    x(t) = a exp(j 2 pi (f0 + B t / T) tau),      0 <= t < T while the ADC samples,

so a more distant echo has a higher frequency and a target that moves away has a positive Doppler shift. The amplitude follows
from the radar equation, P_r = P_t G^2 lambda^2 sigma / ((4 pi)^3 d1^2 d2^2). Delays use the true distances from every
transmitter and to every receiver, so the angle of arrival needs no far-field assumption.

Echoes over the floor and the wall behind the person use mirror images: a path over a mirror has the length of the straight
line to the mirrored point.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import torch

from videoradar.radar import C, Radar
from videoradar.scatter import Reflection, visible


@dataclass(frozen=True)
class Room:
    """What surrounds the person. Everything is off by default: an empty space.

    ``floor``: reflection coefficient of the floor at z = 0, 0 to 1. ``wall``: the same for the wall behind the person, at
    y = ``back``; while the person moves, he or she hides a part of it, which shows up at the range of the wall.
    ``diffuse``: part of the power that walls and ceiling scatter in all directions, 0 to 1. It gives the echoes that travel
    from the radar over the person and a wall back to the radar. ``width`` (x) and ``height`` are the size of the room, ``x``
    is the middle between the side walls.

    ``static=True`` adds the echoes of the room itself: mirror-like ones of floor, ceiling, walls and corners, diffuse ones of the
    walls, and those of the ``boxes`` (furniture, pillars), each (x, y, z of the middle of its floor, width, depth, height).
    They do not change over time, so the usual processing removes them.
    """

    floor: float = 0.0
    wall: float = 0.0
    diffuse: float = 0.0
    width: float = 6.0
    back: float = 5.0
    height: float = 2.8
    x: float = 0.0
    boxes: tuple = ()
    static: bool = False

    @classmethod
    def random(cls, seed=0, distance=3.0):
        """A room of random size and materials for a person at ``distance`` metres. Networks that are trained in one room only
        learn the echoes of that room, so change it often."""
        r = np.random.default_rng(seed)
        return cls(floor=float(r.uniform(.1, .5)), wall=float(r.choice([0, r.uniform(.01, .08)])),
                   diffuse=float(np.exp(r.uniform(np.log(.02), np.log(.3)))), width=float(r.uniform(3, 9)),
                   back=float(distance + r.uniform(.8, 4)), height=float(r.uniform(2.4, 3.6)))

    def wall_points(self, count, front, generator):
        """Random points on both side walls, the back wall and the ceiling, with their inward normals; and the total area."""
        u = torch.rand(count, 3, generator=generator)
        depth = self.back - front
        areas = torch.tensor([depth * self.height, depth * self.height, self.width * self.height, self.width * depth])
        side = torch.multinomial(areas, count, replacement=True, generator=generator)
        x, y, z = self.x + (u[:, 0] - 0.5) * self.width, front + u[:, 1] * depth, u[:, 2] * self.height
        half = self.width / 2
        points = torch.stack([
            torch.where(side == 0, self.x - half, torch.where(side == 1, self.x + half, x)),
            torch.where(side == 2, self.back, y),
            torch.where(side == 3, self.height, z)], -1)
        normals = torch.tensor([[1., 0, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]])[side]
        return points, normals, areas.sum().item()

    def mirrors(self):
        """The planes of the room for every axis: (position, reflection coefficient)."""
        half = self.width / 2
        return (((self.x - half, self.wall), (self.x + half, self.wall)), ((self.back, self.wall),),
                ((0.0, self.floor), (self.height, self.wall)))

    def box_mesh(self):
        """Vertices [V, 3] and faces [F, 3] of all boxes."""
        corner = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (0, 1)])
        quads = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
        faces = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        boxes = np.asarray(self.boxes, dtype=np.float64).reshape(-1, 6)
        vertices = np.concatenate([corner * b[3:] + b[:3] for b in boxes]) if len(boxes) else np.zeros((0, 3))
        return vertices, np.concatenate([faces + 8 * i for i in range(len(boxes))]) if len(boxes) else np.zeros((0, 3), int)


def polar(turns):
    """exp(j 2 pi turns), computed in double precision and returned as complex64."""
    angle = (2 * math.pi * (turns % 1)).float()
    return torch.polar(torch.ones_like(angle), angle)


def _element_gain(radar: Radar, direction):
    """Amplitude of one antenna element, relative to boresight, towards the unit vectors ``direction`` [..., 3]."""
    local = direction @ torch.as_tensor(radar.axes(), dtype=direction.dtype, device=direction.device).T
    azimuth = torch.atan2(local[..., 0], local[..., 1])
    elevation = torch.atan2(local[..., 2], local[..., 1])
    half = [math.radians(w) / 2 for w in radar.beamwidth_deg]
    gain = torch.exp(-math.log(2) / 2 * ((azimuth / half[0]) ** 2 + (elevation / half[1]) ** 2))
    return torch.where(local[..., 1] > 0, gain, torch.zeros_like(gain))


def echoes(points, amplitude, radar: Radar, phase=None, back=None, over=None, over_on='way back'):
    """ADC samples of moving point targets.

    Args:
        points: ``[T, 3, N, 3]`` positions half a frame before, at, and half a frame after the middle of every radar frame.
        amplitude: ``[T, N]`` amplitude of every point at a receiver, in square root of milliwatts.
        phase: ``[T, N]`` or ``[N]`` phase of the reflection, in radians.
        back: mirrored positions for the way back to the receivers, if it leads over a mirror. Default: ``points``.
        over: ``[N, 3]`` fixed points that the signal touches on its way back, or with ``over_on='way out'`` on its way out.

    Returns:
        complex64 ``[T, V, samples, loops]``, the axis order of mmRadPose and RadarHPE-Toolbox.
    """
    there = points.double()
    back = there if back is None else back.double()
    count, device = there.shape[2], there.device
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float64, device=device)
    tx, rx = (tensor(p) for p in radar.antenna_positions())
    centre = tensor(radar.position)
    channels = radar.channels()

    def length(p, antennas, via):
        """Distance between the points ``p`` [T, N, 3] and the antennas [K, 3], directly or over fixed points: [T, K, N]."""
        if via is None:
            return (p[:, None] - antennas[:, None]).norm(dim=-1)
        return (p - via).norm(dim=-1)[:, None] + (via - antennas[:, None]).norm(dim=-1)

    if over is not None:
        over = over.double()
    out_over, back_over = (over, None) if over_on == 'way out' else (None, over)

    # length of the path over the frame: a parabola through the three positions, relative to the middle of the frame
    before, middle, after = (length(there[:, k], centre[None], out_over)[:, 0]
                             + length(back[:, k], centre[None], back_over)[:, 0] for k in range(3))
    half = radar.frame_time_s / 2
    speed, bend = (after - before) / (2 * half), (after + before - 2 * middle) / (2 * half ** 2)
    change = lambda t: speed[:, None] * t[:, None] + bend[:, None] * t[:, None] ** 2  # [T, times, N]

    # every virtual antenna: exact path at the middle of the frame, and the movement until its transmitter sends
    to_tx, to_rx = length(there[:, 1], tx, out_over), length(back[:, 1], rx, back_over)
    path = torch.stack([to_tx[:, i] + to_rx[:, j] for i, j in channels], 1)  # [T, V, N]
    sender = tensor([float(i) for i, _ in channels])
    # The beat frequency differs from antenna to antenna, by more than a range cell for a wide array. The mean difference is put
    # in exactly at the end; what is left for the single points counts at the centre of the band.
    offset = path - middle[:, None]
    weight = amplitude.detach().double()[:, None] ** 2
    shift = (offset.detach() * weight).sum(-1) / weight.sum(-1).clamp(min=1e-60)  # [T, V]
    turns = path * radar.start_freq_hz / C + (offset - shift[..., None]) * radar.bandwidth_hz / 2 / C
    turns = turns + change((sender - (len(tx) - 1) / 2) * radar.chirp_time_s) / radar.wavelength
    if phase is not None:
        turns = turns + (phase / (2 * math.pi)).reshape(-1, 1, count)
    antenna = polar(turns) * amplitude[:, None].float()

    # The beat frequency changes while a point moves through the frame. Blocks of chirps with a constant beat frequency
    # follow it: within a block no point moves farther than a sixth of a range cell.
    drift = change(tensor([-half, half])).detach().abs().max().item() / 2 if count else 0.0
    blocks = min(radar.loops, max(1, math.ceil(12 * drift / radar.range_resolution)))
    loops = (torch.arange(radar.loops, dtype=torch.float64, device=device) - (radar.loops - 1) / 2) * radar.loop_time_s
    sample = torch.arange(radar.samples, dtype=torch.float64, device=device) / radar.samples
    parts = []
    for times in torch.tensor_split(loops, blocks):
        mean = change(times.mean()[None])  # [T, 1, N]
        fast = polar((middle + mean[:, 0])[:, :, None] * radar.bandwidth_hz / C * sample)  # [T, N, S], the beat signal
        # the carrier belongs to the start frequency, but ``change`` is counted at the centre of the band
        slow = polar(change(times) / radar.wavelength - mean * radar.bandwidth_hz / 2 / C)  # [T, L, N]
        left = (antenna[:, :, None] * slow[:, None]).flatten(1, 2)
        parts.append((left @ fast).unflatten(1, (len(channels), len(times))))
    return torch.cat(parts, 2).transpose(2, 3) * polar(shift[..., None] * radar.bandwidth_hz / C * sample)[..., None]


def surface_echoes(points, normals, area, radar: Radar, reflection=Reflection(), room=Room(), phase=None, seed=0):
    """ADC samples of a moving surface.

    Args:
        points: ``[T, 3, N, 3]`` like in :func:`echoes`.
        normals: ``[T, N, 3]`` at the middle of the frame.
        area: ``[N]`` square metres that every point stands for.
        phase: ``[N]`` phase of the roughness of every skin point.
    """
    centre = torch.as_tensor(radar.position, dtype=points.dtype, device=points.device)
    constant = 10 ** ((radar.tx_power_dbm + 2 * radar.antenna_gain_dbi) / 10) * radar.wavelength ** 2 / (4 * math.pi) ** 3

    def mirrored(x, name):
        if name == 'direct':
            return x
        x = x.clone()
        if name == 'floor':
            x[..., 2] = -x[..., 2]
        else:
            x[..., 1] = 2 * room.back - x[..., 1]
        return x

    legs = {'direct': 1.0}
    if room.floor:
        legs['floor'] = room.floor
    if room.wall:
        legs['wall'] = room.wall
    ways = {}
    for name, coefficient in legs.items():
        # the mirrored body seen from the real radar is the same as the real body seen from the mirrored radar
        p = mirrored(points, name)
        n = normals if name == 'direct' else mirrored(normals, name) - mirrored(torch.zeros_like(normals), name)
        seen, distance = visible(p[:, 1], n, centre)
        direction = (centre - p[:, 1]) / distance[..., None]
        to_radar = direction if name == 'direct' else mirrored(direction, name) - mirrored(torch.zeros_like(direction), name)
        ways[name] = p, to_radar, distance, seen, coefficient * _element_gain(radar, -direction)

    total = 0
    for out, (p1, d1, r1, seen1, g1) in ways.items():
        for home, (p2, d2, r2, seen2, g2) in ways.items():
            if 'wall' in (out, home) and out != home:
                if 'floor' in (out, home):
                    continue
                # The person stands between radar and wall and hides a part of it. By Babinet's principle the missing
                # field is that of a radiating silhouette: every element of projected area dA adds dA / wavelength.
                shade = (seen1 | seen2) & ((normals * (d1 if out == 'direct' else d2)).sum(-1) > 0)
                projected = area * (normals * (d1 if out == 'direct' else d2)).sum(-1).clamp(min=0)
                sigma = 4 * math.pi * projected ** 2 / radar.wavelength ** 2 * shade
                spread, both = None, shade
            else:
                bisector = d1 + d2
                cos = (normals * bisector).sum(-1) / bisector.norm(dim=-1).clamp(min=1e-6)
                both = seen1 & seen2
                sigma, spread = reflection.echo_area(cos, area) * both, phase
            amplitude = (constant * sigma + 1e-30).sqrt() * g1 * g2 / (r1 * r2)
            # hidden points only cost time, so keep as many as the fullest frame needs
            keep = int(both.sum(1).max().clamp(min=1))
            amplitude, index = (amplitude * both).topk(keep, dim=1)
            pick = lambda x: x.gather(2, index[:, None, :, None].expand(-1, 3, -1, 3))
            total = total + echoes(pick(p1), amplitude, radar, None if spread is None else spread[index],
                                   None if home == out else pick(p2))
    if room.diffuse:
        total = total + _over_the_walls(points, normals, area, radar, reflection, room, ways['direct'], constant, seed)
    return total


def _over_the_walls(points, normals, area, radar, reflection, room, direct, constant, seed):
    """Echoes that touch the person and one wall. Each of N random pairs of a skin point and a wall point stands for a share of
    all pairs (Monte Carlo integration). The pairs stay the same over time, so that their Doppler shift is right."""
    generator = torch.Generator().manual_seed(seed)
    count = points.shape[2]
    skin = torch.multinomial(area.cpu(), count, replacement=True, generator=generator).to(points.device)
    wall, wall_normal, wall_area = room.wall_points(count, min(0.0, radar.position[1]), generator)
    wall, wall_normal = wall.to(points), wall_normal.to(points)
    random_phase = 2 * math.pi * torch.rand(count, generator=generator).to(points)
    _, to_radar, distance, seen, gain = direct
    p, n = points[:, :, skin], normals[:, skin]
    to_wall = wall - p[:, 1]
    d2 = to_wall.norm(dim=-1).clamp(min=0.3)
    to_wall = to_wall / d2[..., None]
    centre = torch.as_tensor(radar.position, dtype=points.dtype, device=points.device)
    wall_ray = centre - wall
    d3 = wall_ray.norm(dim=-1).clamp(min=0.3)
    wall_ray = wall_ray / d3[:, None]
    bisector = to_radar[:, skin] + to_wall
    cos = (n * bisector).sum(-1) / bisector.norm(dim=-1).clamp(min=1e-6)
    lit = seen[:, skin] & ((n * to_wall).sum(-1) > 0)
    body = reflection.echo_area(cos, area.sum() * torch.ones_like(cos)) * lit
    # a matt wall: echo area 4 rho cos(in) cos(out) per area
    lambert = 4 * room.diffuse * (wall_normal * wall_ray).sum(-1).clamp(min=0) * -(wall_normal * to_wall).sum(-1).clamp(max=0)
    power = constant * body * lambert * wall_area / count / (4 * math.pi) / (distance[:, skin] * d2 * d3) ** 2
    amplitude = (power + 1e-30).sqrt() * gain[:, skin] * _element_gain(radar, -wall_ray) * lit
    # both directions of travel are equally strong: one half of the pairs for each, with twice the power
    half = count // 2
    return sum(echoes(p[:, :, part], amplitude[:, part] * math.sqrt(2), radar, random_phase[part], over=wall[part], over_on=way)
               for part, way in ((slice(0, half), 'way back'), (slice(half, None), 'way out')))


def static_echoes(radar: Radar, room: Room, reflection=Reflection(), seed=0, points=20_000):
    """ADC samples ``[V, samples]`` of the empty room, the same for every chirp. Nothing in it is hidden by something else."""
    tx, rx = radar.antenna_positions()
    centre, channels = np.asarray(radar.position, dtype=np.float64), radar.channels()
    constant = 10 ** ((radar.tx_power_dbm + 2 * radar.antenna_gain_dbi) / 10) * radar.wavelength ** 2 / (4 * math.pi) ** 2
    sample = torch.arange(radar.samples, dtype=torch.float64) / radar.samples
    gain = lambda v: float(_element_gain(radar, torch.tensor(v / np.linalg.norm(v), dtype=torch.float64)[None])[0])
    total = torch.zeros(len(channels), radar.samples, dtype=torch.complex64)
    # mirror images of the radar behind one plane, an edge of two planes, or a corner of three: the images of a box-shaped room
    for planes in itertools.product(*[(None, *p) for p in room.mirrors()]):
        coefficient = math.prod(p[1] for p in planes if p)
        if not any(planes) or not coefficient:
            continue
        mirror = lambda q: np.stack([q[..., k] if p is None else 2 * p[0] - q[..., k] for k, p in enumerate(planes)], -1)
        path = torch.tensor([np.linalg.norm(tx[i] - mirror(rx)[j]) for i, j in channels], dtype=torch.float64)
        ways = gain(mirror(centre) - centre) ** 2  # out and back in the same direction
        amplitude = math.sqrt(constant) * coefficient * ways / path.mean().item()
        total += amplitude * polar(path[:, None] * (radar.start_freq_hz + radar.bandwidth_hz * sample) / C)

    generator = torch.Generator().manual_seed(seed + 1)
    radar_at = torch.tensor(centre, dtype=torch.float32)

    def rough(p, sigma, distance):
        """Echoes of fixed points with the echo area ``sigma``, each with its own phase."""
        ray = (p - radar_at) / distance[:, None]
        amplitude = (constant / (4 * math.pi) * sigma).sqrt() * _element_gain(radar, ray) ** 2 / distance ** 2
        phase = 2 * math.pi * torch.rand(len(p), generator=generator)
        still = p[None, None].expand(1, 3, -1, -1)
        return echoes(still, amplitude[None], radar.moved(loops=1), phase)[0, :, :, 0]

    if room.diffuse:
        p, n, area = room.wall_points(points, min(0.0, radar.position[1]), generator)
        distance = (p - radar_at).norm(dim=-1).clamp(min=.3)
        cos = ((radar_at - p) * n).sum(-1).clamp(min=0) / distance
        total += rough(p, 4 * room.diffuse * cos ** 2 * area / points, distance)
    if len(room.boxes):
        from videoradar.body import MeshBody
        vertices, faces = room.box_mesh()
        surface = MeshBody(vertices[None], faces, points, seed)(torch.tensor(vertices[None], dtype=torch.float32))
        p, n = surface.points[0], surface.normals[0]
        seen, distance = visible(surface.points, surface.normals, radar_at)
        cos = ((radar_at - p) * n).sum(-1) / distance[0]
        total += rough(p, reflection.echo_area(cos, surface.area) * seen[0], distance[0])
    return total


def noise_power(radar: Radar) -> float:
    """Thermal noise of one complex ADC sample in milliwatts: k T F times the sample rate."""
    return 1.380649e-23 * 290 * 1e3 * 10 ** (radar.noise_figure_db / 10) * radar.sample_rate_hz


def add_noise(adc, radar: Radar, seed=0):
    generator = torch.Generator(adc.device).manual_seed(seed)
    noise = torch.randn((*adc.shape, 2), generator=generator, device=adc.device)
    return adc + torch.view_as_complex(noise) * math.sqrt(noise_power(radar) / 2)
