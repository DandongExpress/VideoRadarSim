# Tutorials

## Install

```bash
git clone https://github.com/DandongExpress/VideoRadarSim.git
cd VideoRadarSim
pip install -e .            # add [video] for videos and [dev] for the tests
```

A GPU is used if PyTorch finds one, but a CPU is enough: a few seconds for one movement.

## 1. See what a radar sees

```bash
videoradar demo --gif
```

Open `outputs/demo/overview.png`. While the person goes down, the hips move back and the knees come forward, so the echo spreads over
several distances. In the middle, speed over time: negative means towards the radar.

Then try `videoradar simulate walk --distance 4 -r ti_iwr1843boost`. The dark line is the trunk, the spikes around it are the legs.
This pattern is called micro-Doppler.

## 2. Change one thing at a time

```python
import videoradar as vr

person = vr.movement('squat', seconds=3)
for bandwidth in (0.5e9, 1e9, 4e9):
    radar = vr.load_radar('ti_iwr6843aop', bandwidth_hz=bandwidth, samples=256)
    print(radar.summary())
    recording = vr.simulate(person, radar)
    vr.plot.overview(recording, f'outputs/{bandwidth / 1e9:.1f}GHz.png')
```

More bandwidth, finer distance. More samples, larger range: without `samples=256`, 4 GHz would only reach 2.4 m, and a
person farther away would appear at a wrong, shorter distance. Other things to change: `loops` (finer velocity), `chirp_time_s` (largest
velocity), `tx` and `rx` (direction), `position` and `pitch_deg` (where the radar hangs).

## 3. Your own radar

Write a YAML file and pass its path wherever a radar name is expected:

```yaml
start_freq_hz: 60.0e+9
bandwidth_hz: 3.0e+9       # while the ADC samples
samples: 128
sample_rate_hz: 4.0e+6
loops: 64                  # chirps of one transmitter per frame
chirp_time_s: 60.0e-6      # from one chirp to the next
frame_rate_hz: 20
tx: [[0, 0], [2, -1], [4, 0]]          # column (right), row (down), in half wavelengths
rx: [[0, 0], [1, 0], [2, 0], [3, 0]]
position: [0, 0, 1.2]
```

## 4. A person from a video

```bash
pip install -e ".[video]"
python run.py
```

This finds every video in the folder [`videos/`](../videos) and writes the radar data and an animation of all steps to `outputs/`. The
first run downloads the pose model (Google, Apache 2.0, 31 MB). Three samples are included. Then put your own video there:

- Keep the camera still and the whole body in view. Walk towards the camera and back, and you will see the line in the picture follow
  you. The video stays on your computer.
- Measure the distance between camera and person at the start: it sets the scale of everything. Write it into `videos/settings.yaml`,
  with the size of your room. The radar is put where the camera was.

```yaml
me.mp4:
  start_distance: 3.5
  room: {back: 5, width: 6}
```

The true movement of the samples is known, so you can check the video step. Compare `outputs/sample_walk/motion.npz` with
`vr.movement('walk', seconds=6, fps=15, distance=3.0)`.

## 5. A person from motion capture or another method

```python
motion = vr.Motion.from_joints(joints, fps=60, layout='smpl', up='y')     # [frames, 22 or more joints, 3]
motion = motion.placed(distance=3, heading=0)                             # 3 m away, facing the radar
motion.save('walk.npz')                                                   # then: videoradar simulate walk.npz
```

Layouts: `smpl` (also SMPL-H and SMPL-X, so AMASS and most video methods), `mediapipe`, `coco`, `mmradpose`.

## 6. Data for a network

```python
motions = [vr.Motion.load(f).placed(distance=3) for f in files]
for i, m in enumerate(motions):
    m.info['person'] = 101 + i // 10        # numbers from 101 keep simulated people apart from the real ones
vr.write_dataset('data/simulated', motions, room='random')
```

RadarHPE-Toolbox opens the folder as `mmradpose`. For PULSE, Agile and PPPR, join it with the real data first:
`vr.merge_datasets('data/both', 'data/mmRadPose', 'data/simulated')`. A complete run with real and simulated data is
[`examples/mix_with_real.py`](../examples/mix_with_real.py).

## 7. Gradients

`Body` and `surface_echoes` are differentiable in the joints, so a pose can be fitted to a signal. `tests/test_physics.py` shows how.
