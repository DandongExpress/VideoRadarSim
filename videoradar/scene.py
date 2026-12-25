"""Pictures of the scene in 3D, and an animation of all steps: video, room, human mesh, simulated radar."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from videoradar.mesh import HumanMesh
from videoradar.plot import INK, SOFT, _db, _start
from videoradar.process import range_angle, range_doppler, remove_static

EDGE, ACCENT = '#b9b9b5', '#c2410c'


class Camera:
    """A pinhole camera at ``eye`` that looks at ``target``; ``fov_deg`` is the horizontal field of view."""

    def __init__(self, eye, target, fov_deg):
        self.eye = np.asarray(eye, dtype=np.float64)
        forward = np.asarray(target, dtype=np.float64) - self.eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        self.axes = np.stack([right, np.cross(right, forward), forward])
        self.focal = 1 / math.tan(math.radians(fov_deg) / 2)

    def __call__(self, points):
        """Points [..., 3] -> picture coordinates [..., 2] from -1 to 1 (right, up), and the depth."""
        p = (np.asarray(points, dtype=np.float64) - self.eye) @ self.axes.T
        return p[..., :2] / np.maximum(p[..., 2:], .05) * self.focal, p[..., 2]

    def line(self, a, b, steps=60):
        """A straight line, cut where it passes behind the camera."""
        p, depth = self(np.linspace(a, b, steps))
        return p[depth > .1].T


def draw_mesh(ax, vertices, faces, camera, color=(.42, .67, .95), light=(-.35, -.75, .55), flat=False):
    from matplotlib.collections import PolyCollection
    corners = vertices[faces].astype(np.float64)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    smooth = np.zeros_like(vertices, dtype=np.float64)
    for k in range(3):
        np.add.at(smooth, faces[:, k], normal)
    shade = normal.copy() if flat else smooth[faces].mean(1)
    shade /= np.linalg.norm(shade, axis=1, keepdims=True).clip(1e-12)
    front = ((camera.eye - corners.mean(1)) * normal).sum(1) > 0
    p, depth = camera(corners[front])
    order = np.argsort(-depth.mean(1))
    light, color = np.asarray(light) / np.linalg.norm(light), np.asarray(color)
    color = color[front][order] if color.ndim == 2 else color  # one colour per triangle, or one for all
    level = .38 + .62 * np.clip(shade[front][order] @ light, 0, 1)
    ax.add_collection(PolyCollection(p[order], facecolors=np.clip(level[:, None] * color, 0, 1),
                                     edgecolors='face', linewidths=.4))


def draw_room(ax, room, camera, front=0.0):
    """Floor, side walls and back wall from ``front`` on, and the boxes."""
    from matplotlib.patches import Polygon
    left, right, back, top = room.x - room.width / 2, room.x + room.width / 2, room.back, room.height
    planes = [([left, front, 0], [right, front, 0], [right, back, 0], [left, back, 0], '#e6e2da'),
              ([left, back, 0], [right, back, 0], [right, back, top], [left, back, top], '#eeeeec'),
              ([left, front, 0], [left, back, 0], [left, back, top], [left, front, top], '#e3e5e8'),
              ([right, front, 0], [right, back, 0], [right, back, top], [right, front, top], '#e3e5e8')]
    for *corners, color in planes:
        loop = np.concatenate([camera.line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])], 1).T
        if len(loop) > 2:
            ax.add_patch(Polygon(loop, facecolor=color, edgecolor=EDGE, linewidth=1))
    vertices, faces = room.box_mesh()
    if len(faces):
        draw_mesh(ax, vertices, faces, camera, color=(.80, .74, .64), flat=True)


def _picture(ax, title):
    ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect='equal', xticks=[], yticks=[])
    ax.set_title(title, fontsize=11)
    for side in ax.spines.values():
        side.set_visible(False)


def _echo_labels(ax, room, radar, camera):
    """The mirror-like echoes of the empty room and how far away the radar sees them."""
    at = np.asarray(radar.position, dtype=np.float64)
    left, right = room.x - room.width / 2, room.x + room.width / 2
    for x, y in ((at[0], room.back), (left, room.back), (right, room.back)):
        point = np.array([x, y, at[2]])
        ax.plot(*camera.line(at, point), color=ACCENT, linewidth=1.3, linestyle=(0, (4, 3)))
        (px, py), _ = camera(point)
        ax.plot(px, py, 'o', color=ACCENT, markersize=4)
        ax.annotate(f'{np.linalg.norm(point - at):.1f} m', (px, py), (0, 7),
                    textcoords='offset points', ha='center', color=INK, fontsize=9)
    (px, py), _ = camera(at)
    ax.plot(px, py, 's', color=ACCENT, markersize=8)
    ax.annotate('radar', (px, py), (10, -4), textcoords='offset points', color=INK, fontsize=9)


def film(motion, path, room, fov_deg=60.0, camera_height=1.0, size=640):
    """Write a video of the person as a camera at the place of the radar would see it, with clothes and a face.

    Such videos show nobody, so they can be shared, and the true movement is known.
    """
    import cv2
    plt, _ = _start()
    mesh = HumanMesh(motion.joints)
    vertices, colors = mesh(motion.joints), mesh.colors()
    camera = Camera((0, 0, camera_height), (0, 1, camera_height), fov_deg)
    figure = plt.figure(figsize=(size / 100, size / 100), dpi=100)
    ax = figure.add_axes((0, 0, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), motion.fps, (size, size))
    for v in vertices:
        ax.clear()
        draw_room(ax, room, camera, front=.4)
        draw_mesh(ax, v, mesh.faces, camera, color=colors)
        ax.set(xlim=(-1, 1), ylim=(-1, 1))
        ax.axis('off')
        figure.canvas.draw()
        video.write(cv2.cvtColor(np.asarray(figure.canvas.buffer_rgba())[..., :3], cv2.COLOR_RGB2BGR))
    video.release()
    plt.close(figure)


def story(images, motion, recording, room, path, still=None, fov_deg=65.0, camera_height=1.0, size=(12.0, 7.4), dpi=80):
    """Animation (GIF) of all steps for the same moments: video, static room, human mesh, simulated radar.

    Args:
        images: ``[T, H, W, 3]`` frames of the video at the times of the radar frames.
        motion: the movement with a mesh, at the frame rate of the radar.
        recording: made with a room with ``static=True``.
        still: file name for one picture from the middle.
        fov_deg, camera_height: of the video, so that the mesh is seen from the same place.
    """
    plt, blue = _start()
    from matplotlib.animation import PillowWriter
    radar, count = recording.radar, min(len(images), len(motion), len(recording))
    res, rate = radar.range_resolution, radar.frame_rate_hz
    far = min(int((room.back * 1.45) / res), radar.samples)
    raw = range_doppler(recording.adc, far, radar.loops, window=True)
    profile = _db((raw.abs() ** 2).sum((1, 3)).numpy(), 50)
    fast = min(radar.loops, 2 * int(2.4 / radar.velocity_resolution))
    speed = fast / 2 * radar.velocity_resolution
    near = int((room.back + .4) / res)
    moving = _db((range_doppler(remove_static(recording.adc), near, fast, window=True).abs() ** 2).mean(1).numpy(), 35)
    # seen from above: distance and direction on a grid of the room
    angles = np.arange(-60, 61, 2)
    polar_map = _db(range_angle(recording.adc, radar, degrees=angles)[:, :near].numpy() ** 2, 30)
    span = room.back * .62
    gx, gy = np.meshgrid(np.linspace(-span, span, 160), np.linspace(.3, room.back, 160))
    r = np.clip(np.round(np.hypot(gx, gy) / res).astype(int), 0, near - 1)
    a = np.round((np.degrees(np.arctan2(-gx, gy)) - angles[0]) / 2).astype(int)
    outside = (a < 0) | (a >= len(angles)) | (np.hypot(gx, gy) / res >= near)
    above = polar_map[:, r, a.clip(0, len(angles) - 1)]
    above[:, outside] = -30

    figure = plt.figure(figsize=size, facecolor='white')
    grid = figure.add_gridspec(2, 3, left=.055, right=.985, top=.93, bottom=.08, hspace=.24, wspace=.17, height_ratios=(1.12, 1))
    top, low = [figure.add_subplot(grid[0, k]) for k in range(3)], [figure.add_subplot(grid[1, k]) for k in range(3)]

    shape = images.shape[1] / images.shape[2]
    _picture(top[0], '1  Video')
    video = top[0].imshow(images[0], extent=(-1, 1, -shape, shape))
    top[0].set_ylim(-shape, shape)

    _picture(top[1], '2  Static environment and its echoes')
    wide = max(room.width, room.back)
    outer = Camera((room.x - .38 * wide, -.62 * wide, .72 * wide), (room.x, room.back * .46, .2), 62)
    draw_room(top[1], room, outer, front=-.3)
    _echo_labels(top[1], room, radar, outer)

    eye = Camera((0, 0, camera_height), (0, 1, camera_height), fov_deg)

    options = {'cmap': blue, 'origin': 'lower', 'vmax': 0}
    low[0].imshow(profile[:count].T, aspect='auto', extent=(0, count / rate, 0, far * res), vmin=-50, **options)
    low[0].set(xlabel='time (s)', ylabel='distance (m)')
    low[0].set_title('4  Simulated mmWave: all echoes', fontsize=11)
    middle = np.linalg.norm(motion.joints[count // 6, 0] - np.asarray(radar.position))
    for name, y in (('back wall', room.back), ('person', middle)):
        low[0].annotate(name, (count / rate * (.985 if name == 'back wall' else .17), y), (0, 8), textcoords='offset points',
                        ha='right' if name == 'back wall' else 'center', color=INK, fontsize=9,
                        bbox={'facecolor': 'white', 'alpha': .75, 'edgecolor': 'none', 'pad': 1.5})
    cursor = low[0].axvline(0, color=ACCENT, linewidth=1.5)
    velocity = low[1].imshow(moving[0], aspect='auto', extent=(-speed, speed, 0, near * res), vmin=-35, **options)
    low[1].set(xlabel='velocity (m/s), + away', ylabel='distance (m)')
    low[1].set_title('4  Static echoes removed', fontsize=11)
    plan = low[2].imshow(above[0], aspect='equal', extent=(-span, span, .3, room.back), vmin=-30, **options)
    low[2].set(xlabel='to the right (m)', ylabel='distance (m)')
    low[2].set_title('4  Seen from above', fontsize=11)
    true, = low[2].plot([], [], '+', color=ACCENT, markersize=10, markeredgewidth=1.8)
    low[2].annotate('+ hips of the mesh', (.98, .04), xycoords='axes fraction', ha='right', color=SOFT, fontsize=9)

    def update(k):
        video.set_data(images[k])
        top[2].clear()
        _picture(top[2], '3  Human mesh')
        draw_room(top[2], room, eye, front=.4)
        draw_mesh(top[2], motion.vertices[k], motion.faces, eye)
        top[2].set_ylim(-shape, shape)
        cursor.set_xdata([(k + .5) / rate] * 2)
        velocity.set_data(moving[k])
        plan.set_data(above[k])
        true.set_data(motion.joints[k, :1, 0], motion.joints[k, :1, 1])

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    writer = PillowWriter(fps=min(20, rate))
    with writer.saving(figure, str(path), dpi):
        for k in range(count):
            update(k)
            writer.grab_frame()
            if still and k == count // 2:
                figure.savefig(still, dpi=130)
    plt.close(figure)
