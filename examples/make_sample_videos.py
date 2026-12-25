#!/usr/bin/env python3
"""Make the sample videos of the folder videos/: built-in movements, filmed by a virtual camera at the place of the radar."""
import videoradar as vr

ROOM = vr.Room(back=5.5, width=7)

if __name__ == '__main__':
    for name in ('walk', 'raise_arms', 'squat'):
        person = vr.movement(name, seconds=6, fps=15, distance=3.0)
        vr.scene.film(person, f'videos/sample_{name}.mp4', ROOM, fov_deg=60)
        print(f'videos/sample_{name}.mp4')
