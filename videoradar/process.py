"""From ADC samples to the usual radar pictures. ``adc`` is ``[T, antennas, samples, chirps]`` everywhere."""
from __future__ import annotations

import math

import numpy as np
import torch

from videoradar.radar import Radar


def _hann(n, device):
    return torch.hann_window(n + 2, periodic=False, device=device)[1:-1]


def range_doppler(adc, range_bins=48, doppler_bins=48, window=False):
    """Complex range-Doppler cubes ``[T, antennas, range, Doppler]``, velocity zero in the middle (index ``doppler_bins // 2``).

    With the default settings this is the ``spec.npy`` of RadarHPE-Toolbox, PULSE, Agile and PPPR: Hann window over the samples,
    none over the chirps, because the models apply it later. ``window=True`` applies it here, for pictures.
    """
    samples, chirps = adc.shape[-2:]
    range_bins, doppler_bins = min(range_bins, samples), min(doppler_bins, chirps)
    w = _hann(samples, adc.device)
    z = torch.fft.fft(adc * w[:, None], dim=-2)[..., :range_bins, :] / w.sum()
    v = _hann(chirps, adc.device) if window else torch.ones(chirps, device=adc.device)
    z = torch.fft.fftshift(torch.fft.fft(z * v, dim=-1), dim=-1) / v.sum()
    middle = chirps // 2
    return z[..., middle - doppler_bins // 2:middle + (doppler_bins + 1) // 2]


def remove_static(adc):
    """Subtract the mean over the chirps: only what moves is left."""
    return adc - adc.mean(-1, keepdim=True)


def steering(radar: Radar, azimuth, elevation, device='cpu'):
    """``[directions, antennas]`` phases of an echo from azimuth (positive: left) and elevation (positive: up), in radians."""
    cells = torch.as_tensor(radar.virtual_antennas(), dtype=torch.float32, device=device)
    azimuth, elevation = torch.broadcast_tensors(*(torch.as_tensor(a, device=device) for a in (azimuth, elevation)))
    phase = math.pi * (torch.sin(azimuth)[:, None] * torch.cos(elevation)[:, None] * cells[:, 1]
                       + torch.sin(elevation)[:, None] * cells[:, 0])
    return torch.polar(torch.ones_like(phase), phase)


def range_angle(adc, radar: Radar, kind='azimuth', degrees=np.arange(-60, 61, 2), range_bins=None, static=False):
    """Magnitude ``[T, range, angle]``, the maximum over the velocities."""
    adc = adc if static else remove_static(adc)
    z = range_doppler(adc, range_bins or adc.shape[-2], adc.shape[-1], window=True)
    angles = torch.deg2rad(torch.as_tensor(np.asarray(degrees), dtype=torch.float32, device=adc.device))
    s = steering(radar, *((angles, torch.zeros(1)) if kind == 'azimuth' else (torch.zeros(1), angles)), device=adc.device)
    return torch.stack([torch.einsum('av,vrd->rad', s.conj(), f).abs().amax(-1) / s.shape[1] for f in z])


def micro_doppler(adc, doppler_bins=48):
    """Power ``[T, Doppler]`` summed over range and antennas, static echoes removed."""
    return (range_doppler(remove_static(adc), adc.shape[-2], doppler_bins, window=True).abs() ** 2).sum((1, 2))


def rad_cube(adc, radar: Radar, range_bins=64, angle_bins=64, doppler_bins=16, max_range=None):
    """Magnitude ``[T, range, azimuth, Doppler]`` from the row of virtual antennas with the most columns.

    This is the generic layout of RadarHPE-Toolbox for radars other than that of mmRadPose. Azimuth is an FFT over the antennas:
    bin k stands for sin(azimuth) = 2 k / angle_bins - 1, positive to the left. ``max_range`` in metres selects the near range
    bins; they are averaged down or repeated to ``range_bins``.
    """
    z = range_doppler(remove_static(adc), adc.shape[-2], doppler_bins, window=True)
    cells = radar.virtual_antennas()
    rows = [np.flatnonzero(cells[:, 0] == r) for r in np.unique(cells[:, 0])]
    row = max(rows, key=lambda i: len(np.unique(cells[i, 1])))
    columns = cells[row, 1] - cells[row, 1].min()
    if angle_bins <= columns.max():
        raise ValueError(f'angle_bins must be larger than {columns.max()}, the width of the antenna row')
    grid = z.new_zeros(len(z), angle_bins, *z.shape[2:])
    count = torch.zeros(angle_bins, device=z.device)
    for i, c in zip(row, columns):
        grid[:, c] += z[:, i]
        count[c] += 1
    grid = grid / count.clamp(min=1)[:, None, None]
    m = torch.fft.fftshift(torch.fft.fft(grid, dim=1), dim=1).abs() / len(set(columns.tolist()))  # [T, angle, range, Doppler]
    keep = m.shape[2] if max_range is None else min(m.shape[2], max(1, round(max_range / radar.range_resolution)))
    m = m[:, :, :keep].permute(0, 1, 3, 2).flatten(0, 1)
    m = torch.nn.functional.adaptive_avg_pool1d(m, range_bins)
    return m.unflatten(0, (len(z), angle_bins)).permute(0, 3, 1, 2)
