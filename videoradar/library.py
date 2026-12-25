"""Built-in movements, so that everything runs without a video or a dataset.

They are made of joint angles and the segment lengths of Winter, Biomechanics and Motor Control of Human Movement (2009),
relative to the height of the person. Good enough for demos, tests and pretraining, but smoother than real people.
"""
from __future__ import annotations

import numpy as np

from videoradar.motion import Motion
from videoradar.skeleton import JOINTS


def pose(height, lean=0., hip=(0., 0.), spread=(4., 4.), knee=(0., 0.), shoulder=(0., 0.), out=(8., 8.), elbow=(10., 10.),
         heading=0., path=(0., 0.)):
    """Joint angles in degrees, each a number or an array over time -> joints ``[T, 26, 3]`` with the feet on the floor.

    Pairs are (right, left). ``hip`` and ``shoulder`` lift the limb to the front, ``spread`` and ``out`` to the side, ``knee`` and
    ``elbow`` bend, ``lean`` tilts the trunk forward. ``heading`` 0 looks towards the radar. ``path``: (x, y) of the hips.
    """
    flat = [lean, *hip, *spread, *knee, *shoulder, *out, *elbow, heading, *path]
    frames = max(np.size(a) for a in flat)
    flat = [np.broadcast_to(np.asarray(a, dtype=np.float64), frames) for a in flat]
    lean, hr, hl, ar, al, kr, kl, sr, sl, our, oul, er, el = (np.deg2rad(a) for a in flat[:13])
    heading, x, y = np.deg2rad(flat[13]), flat[14], flat[15]
    vec = lambda a, b, c: np.stack(np.broadcast_arrays(a, b, c), -1).astype(np.float64)
    zero = np.zeros(frames)
    up = vec(zero, np.sin(lean), np.cos(lean))
    j = {'hips': np.zeros((frames, 3))}
    for name, share in (('spine', .06), ('chest', .15), ('neck', .29), ('head', .34)):
        j[name] = up * share * height
    j['head top'] = j['head'] + vec(zero, np.sin(lean) * .5, np.cos(lean * .5)) * .13 * height
    for side, sign, h, a, k, s, o, e in (('right', 1, hr, ar, kr, sr, our, er), ('left', -1, hl, al, kl, sl, oul, el)):
        limb = lambda lift, spread: vec(sign * np.sin(spread), np.sin(lift) * np.cos(spread), -np.cos(lift) * np.cos(spread))
        j[f'{side} hip'] = vec(sign * .052 * height, zero, zero)
        j[f'{side} knee'] = j[f'{side} hip'] + .245 * height * limb(h, a)
        shank = limb(h - k, a)
        j[f'{side} ankle'] = j[f'{side} knee'] + .246 * height * shank
        # the sole stays flat unless the shin swings back
        tilt = np.clip(k - h - np.deg2rad(20), 0, None) * .8
        foot = vec(sign * .1, np.cos(tilt), -np.sin(tilt))
        j[f'{side} toes'] = j[f'{side} ankle'] + .085 * height * foot + .028 * height * vec(zero, -np.sin(tilt), -np.cos(tilt))
        j[f'{side} toe tip'] = j[f'{side} toes'] + .035 * height * foot
        j[f'{side} collar'] = j['neck'] + vec(sign * .02 * height, zero, zero) - .01 * height * up
        j[f'{side} shoulder'] = j['neck'] + vec(sign * .105 * height, zero, zero) - .02 * height * up
        upper = limb(s, o)
        bend = vec(zero, np.cos(s), np.sin(s))
        lower = np.cos(e)[:, None] * upper + np.sin(e)[:, None] * bend
        j[f'{side} elbow'] = j[f'{side} shoulder'] + .172 * height * upper
        j[f'{side} wrist'] = j[f'{side} elbow'] + .146 * height * lower
        j[f'{side} hand tip'] = j[f'{side} wrist'] + .10 * height * lower
    p = np.stack([j[name] for name in JOINTS], 1)  # right, forward, up of the person
    c, s = np.cos(heading)[:, None], np.sin(heading)[:, None]
    world = np.stack([-p[..., 0] * c + p[..., 1] * s + x[:, None], -p[..., 0] * s - p[..., 1] * c + y[:, None], p[..., 2]], -1)
    return world


def _wave(t, period):
    """0 at rest, 1 at the turning point, smooth at both ends."""
    return (1 - np.cos(2 * np.pi * t / period)) / 2


def squat(t, height, speed=1., amount=1.):
    w = _wave(t, 3 / speed) * amount
    return pose(height, lean=50 * w, hip=(90 * w,) * 2, spread=(9, 9), knee=(125 * w,) * 2, shoulder=(5 + 75 * w,) * 2)


def raise_arms(t, height, speed=1., amount=1.):
    return pose(height, out=(8 + 80 * _wave(t, 2.6 / speed) * amount,) * 2, elbow=(5, 5))


def curl(t, height, speed=1., amount=1.):
    return pose(height, elbow=(8 + 125 * _wave(t, 2.2 / speed) * amount,) * 2)


def lunge(t, height, speed=1., amount=1.):
    w = _wave(t, 3.4 / speed) * amount
    right = (np.floor(t * speed / 3.4) % 2 == 0)
    front, back = 70 * w, -8 * w
    return pose(height, lean=6 * w, hip=(np.where(right, front, back), np.where(right, back, front)),
                knee=(np.where(right, 78 * w, 75 * w), np.where(right, 75 * w, 78 * w)), out=(20, 20), elbow=(40, 40))


def wave(t, height, speed=1., amount=1.):
    start = np.clip(t / .8, 0, 1)
    start = start * start * (3 - 2 * start)
    return pose(height, out=(8 + 70 * start, 8), shoulder=(90 * start, 0),  # the upper arm to the side, the forearm up
                elbow=(10 + start * (75 + 32 * amount * np.sin(2 * np.pi * 1.1 * speed * t)), 10))


def walk(t, height, speed=1., amount=1.):
    """In a circle, so that the person comes closer and goes away."""
    pace, radius = 1.0 * speed, .8 * amount
    angle = pace * t / radius
    step = 2 * np.pi * t * pace / (.80 * height)
    s = np.sin(step)
    lift = lambda p: 6 + 52 * np.clip(np.sin(p + .9), 0, None) ** 2
    return pose(height, lean=4, hip=(24 * s, -24 * s), knee=(lift(step), lift(step + np.pi)), shoulder=(-22 * s, 22 * s),
                elbow=(22, 22), heading=np.rad2deg(angle) + 180, path=(radius * np.cos(angle), radius * np.sin(angle)))


def stand(t, height, speed=1., amount=1.):
    """Standing, with a little sway."""
    return pose(height, lean=1 + .8 * np.sin(2 * np.pi * .3 * speed * t), path=(.006 * np.sin(2 * np.pi * .23 * t), 0))


MOVEMENTS = {f.__name__: f for f in (walk, squat, raise_arms, curl, lunge, wave, stand)}


def movement(name, seconds=4.0, fps=30.0, height=1.72, speed=1.0, amount=1.0, distance=3.0, x=0.0, heading=0.0) -> Motion:
    """A built-in movement, ``distance`` metres in front of the radar. ``heading``: 0 looks towards the radar."""
    if name not in MOVEMENTS:
        raise KeyError(f'no movement "{name}", choose from {", ".join(MOVEMENTS)}')
    t = np.arange(int(round(seconds * fps))) / fps
    motion = Motion(MOVEMENTS[name](t, height, speed, amount), fps, name).on_floor(every_frame=True)
    motion = motion.turned(heading) if heading else motion
    hips = motion.joints[:, 0].mean(0)
    return motion.moved(x - hips[0], distance - hips[1])


def random_movements(count, seed=0, seconds=4.0, fps=30.0, names=None, distance=(2.0, 5.0), people=20):
    """Movements of different people, speeds, places and directions, for a data set."""
    r = np.random.default_rng(seed)
    names = list(names or [n for n in MOVEMENTS if n != 'stand'])
    heights = r.normal(1.71, .09, people).clip(1.5, 1.95)
    motions = []
    for i in range(count):
        person = int(r.integers(people))
        far = r.uniform(*distance)
        m = movement(names[i % len(names)], seconds, fps, heights[person], r.uniform(.7, 1.4), r.uniform(.7, 1.1), far,
                     x=r.uniform(-.35, .35) * far, heading=r.uniform(-90, 90))
        m.info = {'person': 101 + person, 'height': round(float(heights[person]), 3)}
        motions.append(m)
    return motions
