"""Skeletons, movements, bodies, and the geometry of the video step."""
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from videoradar import BONES, JOINTS, MOVEMENTS, Body, Motion, movement, simulate
from videoradar.motion import MEDIAPIPE, SMPL
from videoradar.skeleton import INDEX
from videoradar.video import locate, motion_from_landmarks, motion_from_video, usual_fov


@pytest.mark.parametrize('name', MOVEMENTS)
def test_movements_are_plausible(name):
    m = movement(name, 4, height=1.8, distance=3, x=.5, heading=40)
    assert m.joints[:, 0, :2].mean(0) == pytest.approx([.5, 3], abs=1e-3)
    assert 0 <= m.joints[..., 2].min() < .08 and 1.7 < m.joints[..., 2].max() < 2.3
    length = np.linalg.norm([m.joints[:, a] - m.joints[:, b] for a, b in BONES], axis=-1)
    assert np.ptp(length[[i for i, (a, b) in enumerate(BONES) if 'head' not in JOINTS[b]]], axis=1).max() < .02
    assert np.abs(np.diff(m.joints, axis=0)).max() * m.fps < 6


def test_people_keep_their_balance():
    for name in ('squat', 'lunge', 'curl', 'raise_arms', 'stand', 'wave'):
        y = lambda n, m=movement(name, 3.4): m.joints[:, INDEX[n], 1]  # the person looks along -y
        behind = (y('hips') + y('neck')) / 2 - np.maximum(y('left ankle'), y('right ankle'))
        assert behind.max() < .08, name


def test_heading():
    for degrees in (-120, -45, 0, 90):
        assert movement('squat', 1, heading=degrees).heading() == pytest.approx(degrees, abs=1)
    m = movement('squat', 1)
    assert m.joints[0, INDEX['right hip'], 0] < m.joints[0, INDEX['left hip'], 0]  # facing the radar: right is on its left
    assert m.placed(4, x=1, heading=90).heading() == pytest.approx(90, abs=1)


def test_body_has_the_size_of_a_person():
    m = movement('stand', 1, height=1.75)
    body = Body(m.joints)
    s = body(torch.tensor(m.joints[:2]))
    assert body.height == pytest.approx(1.75, abs=.08)
    assert 1.5 < s.area.sum() < 2.2  # about 1.9 m^2 (Du Bois)
    assert s.normals.norm(dim=-1).numpy() == pytest.approx(1, abs=1e-5)
    a, b = (torch.tensor(m.joints[0, [bone[k] for bone in BONES]]) for k in (0, 1))
    def to_bone(p):  # noqa: E306
        t = (((p[:, None] - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1).clamp(min=1e-9)).clamp(0, 1)
        return (p[:, None] - a - t[..., None] * (b - a)).norm(dim=-1).min(1).values
    outwards = to_bone(s.points[0] + .005 * s.normals[0]) > to_bone(s.points[0])
    assert outwards.float().mean() > .9  # some skin of the trunk is close to another bone


def volume(vertices, faces):
    a, b, c = (vertices[faces[:, k]].astype(np.float64) for k in range(3))
    return float((a * np.cross(b - a, c - a)).sum() / 6)


def test_mesh_is_closed_and_has_the_size_of_a_person():
    person = movement('raise_arms', 2).with_mesh()
    edges = np.sort(np.stack([person.faces, np.roll(person.faces, -1, 1)], -1).reshape(-1, 2), 1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] % 2 == 0).all()  # no holes
    assert person.vertices.shape[0] == len(person)
    for vertices in person.vertices[::15]:
        assert .055 < volume(vertices, person.faces) < .080  # cubic metres; positive: the faces look outwards
        assert vertices[:, 2].max() - vertices[:, 2].min() > 1.6
        assert abs(vertices[:, 2].min()) < .05


def test_mesh_follows_the_person():
    person = movement('walk', 1).with_mesh()
    turned = movement('walk', 1).turned(50).moved(x=.4).with_mesh()
    expected = Motion(person.joints, person.fps, vertices=person.vertices, faces=person.faces).turned(50).moved(x=.4)
    assert np.abs(turned.vertices - expected.vertices).max() < .005


def test_mesh_and_skin_points_give_the_same_echo_strength():
    person = movement('walk', 1, x=.3)
    power = [float((simulate(m, noise=False, points=2000).adc.abs() ** 2).mean()) for m in (person, person.with_mesh())]
    assert abs(10 * math.log10(power[0] / power[1])) < 2


def test_skin_moves_smoothly_with_the_arms():
    m = movement('raise_arms', 2.6)
    points = Body(m.joints)(torch.tensor(m.joints)).points.numpy()
    fastest = np.abs(np.diff(points, axis=0)).max() * m.fps
    assert fastest < 1.6 * np.abs(np.diff(m.joints, axis=0)).max() * m.fps + .3


def test_resampling_keeps_the_movement():
    m = movement('wave', 3, fps=60)
    back = m.resampled(15).resampled(60)
    n = min(len(m), len(back))
    assert np.abs(m.joints[60:n - 60] - back.joints[60:n - 60]).max() < .02


def test_other_skeletons():
    m = movement('squat', 1)
    smpl = np.zeros((len(m), 24, 3))
    for name, i in SMPL.items():
        smpl[:, i] = m.joints[:, INDEX['chest' if name == 'spine2' else name]]
    # SMPL files often have y up: world (x, y, z) -> (x, z, -y)
    out = Motion.from_joints(smpl[..., [0, 2, 1]] * [1, 1, -1] * 1000, 30, 'smpl', up='y', unit='mm')
    error = np.linalg.norm(out.joints - m.joints, axis=-1)
    assert error[:, [i for i, n in enumerate(JOINTS) if n in SMPL]].max() < 1e-4 and error.max() < .15
    with pytest.raises(ValueError, match='needs at least'):
        Motion.from_joints(smpl[:, :10], 30, 'smpl')
    with pytest.raises(ValueError, match='from_joints'):
        Motion(smpl, 30)


def camera(m, fov, size, height):
    """What MediaPipe would report for a perfect camera at the place of the radar."""
    world = np.zeros((len(m), 33, 3))
    j = lambda n: m.joints[:, INDEX[n]]
    names = {'left ear': 'head', 'right ear': 'head', 'nose': 'head', 'left toe': 'left toe tip', 'right toe': 'right toe tip',
             'left finger': 'left hand tip', 'right finger': 'right hand tip'}
    for name, i in MEDIAPIPE.items():
        world[:, i] = j(names.get(name, name))
    p = (world - [0, 0, height])[..., [0, 2, 1]] * [1, -1, 1]  # x right, y down, z forward
    used = np.isin(np.arange(33), list(MEDIAPIPE.values()))
    focal = size[0] / 2 / math.tan(math.radians(fov) / 2)
    image = np.where(used[None, :, None], p[..., :2] / np.where(used[None, :, None], p[..., 2:], 1) * focal / size + .5, 0)
    hips = (p[:, 23:24] + p[:, 24:25]) / 2
    return np.where(used[None, :, None], p - hips, 0), image, np.broadcast_to(used, p.shape[:2]).astype(float), hips[:, 0]


def test_position_from_landmarks():
    m = movement('walk', 3, distance=3.5, x=-.4)
    size = (1280, 720)
    world, image, seen, hips = camera(m, 65, size, 1.2)
    focal = size[0] / 2 / math.tan(math.radians(65) / 2)
    assert locate(world, (image - .5) * size, seen, focal) == pytest.approx(hips, abs=1e-3)
    out = motion_from_landmarks(world, image, seen, 30, size, upright=False, smooth=0)
    assert out.info['camera_height'] == pytest.approx(1.2, abs=.03)
    limbs = [INDEX[f'{s} {n}'] for s in ('left', 'right') for n in ('hip', 'knee', 'ankle', 'shoulder', 'elbow', 'wrist')]
    assert np.linalg.norm(out.joints - m.joints, axis=-1)[10:-10][:, limbs].max() < .06
    out = motion_from_landmarks(world, image, seen, 30, size)  # the smoothing takes a little away
    assert np.linalg.norm(out.joints - m.joints, axis=-1)[10:-10][:, limbs].mean() < .06


def test_usual_field_of_view():
    assert usual_fov((1920, 1080)) == pytest.approx(65)
    assert usual_fov((1080, 1920)) == pytest.approx(39.4, abs=.1)  # a phone held upright


def test_distance_instead_of_the_field_of_view():
    m = movement('walk', 3, distance=3.5)
    world, image, seen, hips = camera(m, 47, (512, 512), 1.0)
    start = np.linalg.norm(hips[:30], axis=1)
    out = motion_from_landmarks(world, image, seen, 30, (512, 512), distance=float(np.median(start)))
    assert out.info['fov_deg'] == pytest.approx(47, abs=1)


def test_people_do_not_lean_towards_the_camera():
    m = movement('squat', 3)
    world, image, seen, _ = camera(m, 65, (1280, 720), 1.2)
    a = math.radians(15)  # what MediaPipe does
    leaning = world @ np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]).T
    height = lambda p: p.joints[:, INDEX['neck']] - p.joints[:, INDEX['left ankle']]
    straight, corrected, raw = (motion_from_landmarks(w, image, seen, 30, (1280, 720), upright=u)
                                for w, u in ((world, True), (leaning, True), (leaning, False)))
    assert np.abs(height(corrected) - height(straight)).max() < .02
    assert np.abs(height(raw) - height(straight)).max() > .25


def test_arms_do_not_push_the_body_away():
    m = movement('stand', 4, distance=2.5)
    p = m.joints.copy()
    reach = .45 * np.sin(np.arange(len(p)) / m.fps * math.pi) ** 2  # both arms towards the camera and back
    for side in ('left', 'right'):
        for name, part in (('elbow', .5), ('wrist', 1), ('hand tip', 1.2)):
            p[:, INDEX[f'{side} {name}'], 1] -= part * reach
    world, image, seen, _ = camera(replace(m, joints=p), 65, (1280, 720), 1.2)
    world[:, 13:23, 2] *= .4  # MediaPipe sees too little of the depth
    hips = motion_from_landmarks(world, image, seen, m.fps, (1280, 720)).joints[:, 0]
    assert np.ptp(hips[:, 1]) < .02


def test_missing_video(tmp_path):
    with pytest.raises(FileNotFoundError, match='no video'):
        motion_from_video(tmp_path / 'a.mp4')


def test_motion_files(tmp_path):
    m = movement('curl', 1)
    m.info['person'] = 5
    m.save(tmp_path / 'm.npz')
    back = Motion.load(tmp_path / 'm.npz')
    assert (back.joints == m.joints).all() and back.fps == m.fps and back.name == 'curl' and back.info == m.info


def test_reading_a_video(tmp_path, monkeypatch):
    """Everything of the video step except the network: file, frame rate, time stamps, axes."""
    pytest.importorskip('mediapipe')
    import cv2
    from mediapipe.tasks.python import vision
    m = movement('squat', 2, distance=3.2, x=.3)
    size = (640, 480)
    world, image, seen, _ = camera(m, 60, size, 1.0)
    file = cv2.VideoWriter(str(tmp_path / 'v.avi'), cv2.VideoWriter_fourcc(*'MJPG'), 30, size)
    for _ in range(len(m)):
        file.write(np.zeros((480, 640, 3), np.uint8))
    file.release()
    times, absent = [], [20, 21]  # nobody found in these frames

    class Detector:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def detect_for_video(self, picture, milliseconds):
            i = len(times)
            times.append(milliseconds)
            point = lambda p, v=1.: type('P', (), {'x': p[0], 'y': p[1], 'z': p[-1], 'visibility': v})()
            if i in absent:
                return type('R', (), {'pose_landmarks': [], 'pose_world_landmarks': []})()
            return type('R', (), {'pose_landmarks': [[point(p, v) for p, v in zip(image[i], seen[i])]],
                                  'pose_world_landmarks': [[point(p) for p in world[i]]]})()

    monkeypatch.setattr(vision.PoseLandmarker, 'create_from_options', lambda options: Detector())
    with pytest.raises(FileNotFoundError, match='pose model is missing'):
        motion_from_video(tmp_path / 'v.avi', model=tmp_path / 'none.task')
    (tmp_path / 'm.task').write_bytes(b'x')
    out = motion_from_video(tmp_path / 'v.avi', model=tmp_path / 'm.task', fov_deg=60)
    assert out.fps == 30 and len(out) == len(m) and times == [int(i * 1000 / 30) for i in range(60)]
    knees = [INDEX['left knee'], INDEX['right knee'], INDEX['left hip']]
    assert np.linalg.norm(out.joints - m.joints, axis=-1)[5:-5][:, knees].mean() < .05
    del times[:]
    absent[:] = range(6)
    later = motion_from_video(tmp_path / 'v.avi', model=tmp_path / 'm.task', fov_deg=60)
    assert later.info['start'] == pytest.approx(6 / 30) and len(later) == len(m) - 6
