#!/usr/bin/env python3
"""From a movement to radar data, step by step. Needs no video, no GPU and no download.

    python examples/quickstart.py
"""
import videoradar as vr

# 1. a moving person: a built-in movement, a video, or joints from elsewhere
person = vr.movement('walk', seconds=6, height=1.75, distance=3.0)
# person = vr.motion_from_video('me.mp4', distance=3.0)          # metres between camera and person at the start
# person = vr.Motion.from_joints(joints, fps=30, layout='smpl', up='y').placed(distance=3.0)

# 2. a radar: a built-in one, with your own changes, or your own YAML file
radar = vr.load_radar('ti_iwr6843aop', position=(0, 0, 1.1))
print(radar.summary())

# 3. the signal of the ADC, with the echoes of a room
recording = vr.simulate(person, radar, room=vr.Room(floor=.3, diffuse=.1, back=5))
print('ADC samples', tuple(recording.adc.shape), ' pose labels', recording.pose.shape)

# 4. the usual processing
print('range-Doppler', tuple(vr.range_doppler(recording.adc).shape))
print('velocity over time', tuple(vr.micro_doppler(recording.adc).shape))

# 5. a picture
vr.plot.overview(recording, 'outputs/quickstart.png')
print('picture -> outputs/quickstart.png')
