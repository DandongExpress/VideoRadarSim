"""Pictures of a simulated recording. All maps use one blue scale: the darker, the stronger."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from videoradar.process import micro_doppler, range_angle, range_doppler, remove_static
from videoradar.skeleton import BONES

INK, SOFT, LINE = '#191919', '#666666', '#e7e7e7'
BLUE = '#257de0'
SCALE = ['#ffffff', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']


def _start():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': LINE, 'axes.labelcolor': SOFT, 'xtick.color': SOFT,
                         'ytick.color': SOFT, 'axes.titlesize': 10, 'axes.titlecolor': INK, 'axes.titlelocation': 'left'})
    return plt, LinearSegmentedColormap.from_list('blue', SCALE)


def _db(power, below=40):
    """Power -> dB below the maximum, cut at ``-below``."""
    d = 10 * np.log10(np.asarray(power, dtype=np.float64) + 1e-30)
    return np.maximum(d - d.max(), -below)


def draw_pose(ax, joints, radar=None):
    for a, b in BONES:
        ax.plot(*joints[[a, b]].T, color=BLUE, linewidth=2, solid_capstyle='round')
    x, y, _ = joints[0]
    ax.set(xlim=(x - .9, x + .9), ylim=(y - .9, y + .9), zlim=(0, 1.8), xticks=[], yticks=[], zticks=[0, 1])
    ax.set_box_aspect((1, 1, 1), zoom=1.25)
    ax.view_init(8, -70)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor('white')
        axis.pane.set_edgecolor(LINE)


def _maps(recording):
    """Range over time, velocity over time, range-azimuth and range-Doppler maps, and their axes, cut around the person."""
    adc, radar = recording.adc, recording.radar
    distance = np.linalg.norm(recording.joints - np.asarray(radar.position), axis=-1)
    near, far = max(0, distance.min() - .8), min(radar.max_range, distance.max() + 1.5)
    bins = slice(int(near / radar.range_resolution), int(far / radar.range_resolution) + 1)
    fast = min(radar.loops, 2 * int(2.4 / radar.velocity_resolution))
    rd = (range_doppler(remove_static(adc), radar.samples, fast, window=True).abs() ** 2).mean(1)
    angles = np.arange(-60, 61, 2)
    ra = range_angle(adc, radar, degrees=angles) ** 2
    ranges = (bins.start * radar.range_resolution, bins.stop * radar.range_resolution)
    speed = fast / 2 * radar.velocity_resolution
    return rd[:, bins].numpy(), ra[:, bins].numpy(), micro_doppler(adc, fast).numpy(), ranges, speed


def overview(recording, path):
    """The movement in five poses, and what the radar sees over time."""
    plt, blue = _start()
    rd, ra, doppler, ranges, speed = _maps(recording)
    seconds = len(recording) / recording.radar.frame_rate_hz
    figure = plt.figure(figsize=(11, 6.2), layout='constrained')
    top, bottom = figure.subfigures(2, 1, height_ratios=(1, 1.25))
    picks = np.linspace(0, len(recording) - 1, 5).round().astype(int)
    for i, k in enumerate(picks):
        ax = top.add_subplot(1, 5, i + 1, projection='3d')
        draw_pose(ax, recording.joints[k])
        ax.set_title(f'{k / recording.radar.frame_rate_hz:.1f} s')
    axes = bottom.subplots(1, 3)
    show = lambda ax, image, extent: ax.imshow(image, cmap=blue, aspect='auto', origin='lower', extent=extent, vmin=-40, vmax=0)
    show(axes[0], _db(rd.sum(2)).T, (0, seconds, *ranges))
    axes[0].set(title='Distance over time', xlabel='time (s)', ylabel='distance (m)')
    show(axes[1], _db(doppler).T, (0, seconds, -speed, speed))
    axes[1].set(title='Velocity over time', xlabel='time (s)', ylabel='velocity (m/s), + away')
    k = picks[2]
    picture = show(axes[2], _db(ra[k])[:, ::-1], (-60, 60, *ranges))
    axes[2].set(title=f'Distance and direction at {k / recording.radar.frame_rate_hz:.1f} s', xlabel='azimuth (degrees), + right',
                ylabel='distance (m)')
    figure.colorbar(picture, ax=axes, label='dB below the maximum', shrink=.8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def animate(recording, path, max_frames=120):
    """GIF: the person next to the range-Doppler and range-azimuth maps."""
    plt, blue = _start()
    from matplotlib.animation import FuncAnimation, PillowWriter
    rd, ra, _, ranges, speed = _maps(recording)
    rd, ra = _db(rd), _db(ra)
    frames = min(len(recording), max_frames)
    figure = plt.figure(figsize=(9.6, 3.4), layout='constrained')
    ax, a, b = figure.add_subplot(131, projection='3d'), figure.add_subplot(132), figure.add_subplot(133)
    options = dict(cmap=blue, aspect='auto', origin='lower', vmin=-40, vmax=0)
    left = a.imshow(rd[0], extent=(-speed, speed, *ranges), **options)
    a.set(title='Distance and velocity', xlabel='velocity (m/s), + away', ylabel='distance (m)')
    right = b.imshow(ra[0][:, ::-1], extent=(-60, 60, *ranges), **options)
    b.set(title='Distance and direction', xlabel='azimuth (degrees), + right')

    def update(k):
        ax.clear()
        draw_pose(ax, recording.joints[k])
        left.set_data(rd[k])
        right.set_data(ra[k][:, ::-1])
        return left, right

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(figure, update, frames).save(path, PillowWriter(fps=min(20, recording.radar.frame_rate_hz)), dpi=90)
    plt.close(figure)
