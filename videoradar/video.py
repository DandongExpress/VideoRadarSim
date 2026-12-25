"""Video -> moving skeleton, with MediaPipe Pose (Apache 2.0, runs on a CPU): ``pip install "videoradar[video]"``.

MediaPipe gives, for every frame, 33 landmarks in metres around the hips and the same landmarks in the image. The distance to the
camera follows from both: it is the only place where the 3D landmarks fall on the 2D ones. This needs the focal length of the
camera; without it, 65 degrees along the longer side of the picture are assumed, which is typical for phones and webcams.

The radar is put where the camera was. For better bodies from a video, run a mesh method of your choice and hand its joints to
:meth:`videoradar.Motion.from_joints`; most of them need a GPU and a registration for the body model.
"""
from __future__ import annotations

import contextlib
import hashlib
import math
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

from videoradar.motion import Motion

MODEL = 'pose_landmarker_heavy.task'
MODEL_URL = f'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/{MODEL}'
MODEL_SHA256 = '64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b'


def usual_fov(size):
    """Horizontal field of view in degrees of a camera with 65 degrees along the longer side of the picture (width, height)."""
    return math.degrees(2 * math.atan(math.tan(math.radians(65 / 2)) * size[0] / max(size)))


def locate(world, image, weight, focal):
    """Position of the hips in camera coordinates (x right, y down, z forward).

    Args:
        world: ``[T, J, 3]`` landmarks around the hips in metres, axes like the camera.
        image: ``[T, J, 2]`` the same landmarks in pixels, relative to the centre of the image.
        weight: ``[T, J]``, 0 for landmarks that cannot be seen.
        focal: focal length in pixels.

    Returns:
        ``[T, 3]``, the least-squares solution of (X + t) projected = image.
    """
    u = image / focal  # (X + tx) - u (Z + tz) = 0 is linear in t
    w = np.sqrt(weight)[..., None]
    rows = np.zeros((*world.shape[:2], 2, 3))
    rows[..., 0, 0] = rows[..., 1, 1] = 1
    rows[..., 2] = -u
    right = u * world[..., 2:] - world[..., :2]
    a, b = (rows * w[..., None]).reshape(len(world), -1, 3), (right * w).reshape(len(world), -1, 1)
    normal = a.transpose(0, 2, 1) @ a + 1e-9 * np.eye(3)
    return np.linalg.solve(normal, a.transpose(0, 2, 1) @ b)[..., 0]


def motion_from_landmarks(world, image, visibility, fps, size, fov_deg=None, tilt_deg=0.0, height=None,
                          distance=None, upright=True, smooth=0.5, name='video', start=0.0):
    """Landmarks of a whole video, see :func:`read_landmarks` -> :class:`Motion`.

    Args:
        fov_deg: horizontal field of view of the picture. If the video was cropped, it is smaller than that of the camera.
            By default 65 degrees along the longer side.
        tilt_deg: how far the camera looks up (negative: down).
        height: height of the person in metres, if you know it.
        distance: metres between camera and person in the first second. Measure it if you do not know the field of view, which is
            then worked out from it.
        upright: turn the person so that the trunk is above the feet while standing. Switch it off for somebody who lies or sits.
        smooth: seconds; longer removes more jitter and also fast movements. Depth is smoothed over twice this time, the
            distance of the whole body over four times.
    """
    from scipy.signal import savgol_filter
    world, image, visibility = (np.asarray(a, dtype=np.float64) for a in (world, image, visibility))
    fov_deg = fov_deg or usual_fov(size)
    focal = size[0] / 2 / math.tan(math.radians(fov_deg) / 2)
    if height:
        # MediaPipe guesses the size of the person; legs and trunk are 0.81 of the height
        length = lambda a, b: np.median(np.linalg.norm(world[:, a] - world[:, b], axis=-1))
        legs = (length(23, 25) + length(25, 27) + length(24, 26) + length(26, 28)) / 2
        trunk = np.median(np.linalg.norm((world[:, 11] + world[:, 12] - world[:, 23] - world[:, 24]) / 2, axis=-1))
        world = world * height * .78 / (legs + trunk)
    if upright:
        # MediaPipe lets people lean towards the camera, by 11 to 17 degrees in our check. Nobody can stand like that: when the
        # body is stretched, the trunk is above the feet
        middle = lambda *k: world[:, list(k)].mean(1)
        body = middle(11, 12, 23, 24) - middle(27, 28)
        length = np.linalg.norm(body, axis=1)
        body = np.median(body[length >= np.percentile(length, 60)], axis=0)
        a = math.atan2(body[2], -body[1]) - math.radians(tilt_deg)
        world = world @ np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]).T
    centre = (image - .5) * np.asarray(size)
    weight = visibility.clip(0, 1) ** 2 + 1e-6
    # Elbows and hands do not tell where somebody stands: their depth is a rough guess, and an arm that is stretched towards the
    # camera would push the whole body backwards
    weight[:, 13:23] *= 1e-6
    where = locate(world, centre, weight, focal)
    if distance:
        first = max(1, int(fps))
        for _ in range(5):  # the distance is nearly proportional to the focal length
            focal *= distance / np.median(np.linalg.norm(where[:first], axis=-1))
            where = locate(world, centre, weight, focal)
        fov_deg = 2 * math.degrees(math.atan(size[0] / 2 / focal))
    # single frames are noisy, and noise looks like speed to a radar. Depth is two to four times as noisy as the rest
    window = int(smooth * fps) // 2 * 2 + 1
    def filtered(x, w):
        w = min(w, (len(x) - 1) // 2 * 2 + 1)
        return savgol_filter(x, w, 2, axis=0) if w > 3 else x
    pose = np.concatenate([filtered(world[..., :2], window), filtered(world[..., 2:], 2 * window + 1)], -1)
    path = np.concatenate([filtered(where[:, :2], 2 * window + 1), filtered(where[:, 2:], 4 * window - 1)], -1)
    joints = pose + path[:, None]
    # camera (x right, y down, z forward) -> world (x right, y away, z up)
    p = joints[..., [0, 2, 1]] * [1, 1, -1]
    t = math.radians(tilt_deg)
    p = p @ np.array([[1, 0, 0], [0, math.cos(t), math.sin(t)], [0, -math.sin(t), math.cos(t)]])
    motion = Motion.from_joints(p, fps, 'mediapipe', name=name)
    camera = motion
    motion = camera.on_floor()
    camera_height = float(motion.joints[0, 0, 2] - camera.joints[0, 0, 2])  # the feet tell how high the camera was
    motion.info.update(source='video', fov_deg=fov_deg, camera_height=camera_height, start=start)
    return motion


def download_model(model=None):
    """Get the pose model from Google, if it is not there yet. Returns its path."""
    model = Path(model or Path.home() / '.cache' / 'videoradar' / MODEL)
    if not model.is_file():
        print(f'downloading the pose model once (Google MediaPipe, Apache 2.0, 31 MB): {MODEL_URL}')
        data = urllib.request.urlopen(MODEL_URL, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
            raise OSError('the downloaded pose model is not the expected file. Try again')
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_bytes(data)
    return model


def read_images(path, times, width=480):
    """The frames of a video at the given seconds: ``[T, H, W, 3]``."""
    import cv2
    video = cv2.VideoCapture(str(path))
    fps, images, index, frame = video.get(cv2.CAP_PROP_FPS), [], -1, None
    for t in times:
        while index < round(t * fps):
            ok, new = video.read()
            if not ok:
                break
            frame, index = new, index + 1
        small = cv2.resize(frame, (width, round(width * frame.shape[0] / frame.shape[1])), interpolation=cv2.INTER_AREA)
        images.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    video.release()
    return np.stack(images)


@contextlib.contextmanager
def quiet():
    """Hide the start messages that MediaPipe writes directly to the terminal. Yields a file that is still shown."""
    try:
        terminal = sys.stderr.fileno() == 2
    except (OSError, ValueError, AttributeError):  # notebooks and tests have their own sys.stderr
        terminal = False
    saved = os.dup(2)
    screen = os.fdopen(os.dup(saved), 'w') if terminal else sys.stderr
    with open(os.devnull, 'w') as nothing:
        os.dup2(nothing.fileno(), 2)
    try:
        yield screen
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        if terminal:
            screen.close()


def read_landmarks(path, model=None, max_seconds=None, progress=True, start=0.0):
    """Run MediaPipe Pose on a video. This is the slow part; keep the result if you want to try camera settings.

    Returns:
        the arguments of :func:`motion_from_landmarks`: ``world`` [T, 33, 3] in metres, ``image`` [T, 33, 2] relative to the size
        of the picture, ``visibility`` [T, 33], ``fps``, ``size`` (width, height), ``name``, and ``start``, the second of the
        video in which a person is seen first.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'no video {path}')
    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
    except ImportError as error:
        raise ImportError('videos need MediaPipe: pip install "videoradar[video]"') from error
    model = Path(model or Path.home() / '.cache' / 'videoradar' / MODEL)
    if not model.is_file():
        raise FileNotFoundError(f'the pose model is missing: {model}\nDownload it once (Google, Apache 2.0, 31 MB):\n'
                                f'  mkdir -p "{model.parent}" && curl -L -o "{model}" {MODEL_URL}')
    video = cv2.VideoCapture(str(path))
    fps, size = video.get(cv2.CAP_PROP_FPS), None
    if not video.isOpened() or not 1 <= fps <= 480:
        raise ValueError(f'cannot read {path}')
    options = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)), num_poses=1,
                                           running_mode=vision.RunningMode.VIDEO)
    from tqdm import tqdm
    world, image, visibility, missing, first = [], [], [], 0, 0
    total = round(min(video.get(cv2.CAP_PROP_FRAME_COUNT) - start * fps, (max_seconds or math.inf) * fps))
    with quiet() as screen, vision.PoseLandmarker.create_from_options(options) as detector, \
            tqdm(total=max(total, 0) or None, disable=not progress, unit='frame', file=screen) as bar:
        index = 0
        for _ in range(round(start * fps)):
            video.grab()
        while max_seconds is None or index < max_seconds * fps:
            ok, frame = video.read()
            if not ok:
                break
            size = frame.shape[1], frame.shape[0]
            picture = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            found = detector.detect_for_video(picture, int(index * 1000 / fps))
            index += 1
            bar.update()
            if found.pose_landmarks:
                first = index - 1 if not world else first
                w, p = found.pose_world_landmarks[0], found.pose_landmarks[0]
                world.append([[k.x, k.y, k.z] for k in w])
                image.append([[k.x, k.y] for k in p])
                visibility.append([k.visibility for k in p])
            elif world:  # keep the last pose, so that the time does not jump
                missing += 1
                world.append(world[-1]), image.append(image[-1]), visibility.append(visibility[-1])
    video.release()
    if len(world) < 5:
        raise ValueError(f'no person found in {path}. The whole body must be visible')
    if missing > .2 * len(world):
        print(f'note: no person in {missing} of {len(world)} frames; the result will be poor there')
    return {'world': np.array(world), 'image': np.array(image), 'visibility': np.array(visibility), 'fps': fps, 'size': size,
            'name': path.stem, 'start': (round(start * fps) + first) / fps}


def motion_from_video(path, model=None, max_seconds=None, progress=True, **camera):
    """The movement of one person in a video.

    Film the whole body with a camera that does not move. Nothing is uploaded; everything runs on your computer.

    Args:
        path: video file, everything that OpenCV can read.
        model: path of ``pose_landmarker_heavy.task``. It is not part of this package; download it once from
            ``videoradar.video.MODEL_URL`` (Google, Apache 2.0, 31 MB).
        max_seconds: use only the beginning.
        **camera: ``fov_deg``, ``tilt_deg``, ``height``, ``distance``, ``upright`` and ``smooth``,
            see :func:`motion_from_landmarks`.
    """
    return motion_from_landmarks(**read_landmarks(path, model, max_seconds, progress), **camera)
