# Limitations

## What to expect from simulated training data

- Simulated signals have the right distance, velocity, direction and level, but they do **not** match a real recording value by value.
- The echoes of the room matter. A network that was trained on real data from one room expects the echoes of that room, and its error
  is larger on simulated data. The reverse holds as well.
- **Use movements of real people.** The built-in movements are for demos, tests and teaching. In our check with mmRadPose they did not
  help a network on real recordings. What helped a little, and more than ordinary augmentation, was to simulate the movements of a few
  real recordings again, in many random rooms, and to train on both. That check covers one data set, one radar and one validation person.
- Simulation alone does not replace real recordings: a network trained only on simulated data stays far behind one trained on real data.
- Always test on real recordings, and do not report results on simulated data as results of a radar.

## Video step

- **People who walk** are the easy case: distance, speed and direction over time follow from where the body is.
- **People who stand and only move their arms** are the hard one. Expect little more than the right place of the person: these echoes
  are weak, and the depth of an arm from one camera is uncertain.
- An empty space (the default of `simulate`) lacks the echoes over floor and walls, which a real radar shows behind the person.
- With `static=True`, the echoes of a room have the right distances. Their strength depends on materials that you have to guess. The
  mirror-like echo of the back wall can be too strong, because real walls are not perfectly flat.
- The room is **not** reconstructed from the video. Measure it, and give its size and furniture yourself.

What to know when you film:

- One person, whole body visible, camera at rest.
- **Give the distance** between camera and person at the start (`start_distance` in `videos/settings.yaml`, or `distance=` in Python), or the field of view of the
  picture. Without them, distances and walking speeds have the wrong scale; a cropped video has a smaller field of view than the
  camera.
- MediaPipe lets people lean towards the camera. This is corrected for people who stand (`upright`); switch it off for others.
- Smoothing removes jitter and, with it, very fast movements.

## Radar settings

- `ti_iwr6843aop` was compared with real recordings of mmRadPose. `ti_iwr6843isk` and `ti_awr2243` were not compared with real data.
- `ti_iwr1843boost` and `ti_iwr6843isk` use published settings; the height of the radar and the direction of the raised transmitter are
  assumed.
- `ti_awr2243`: MMVR does not publish its waveform, so all chirp settings are assumptions. The antenna
  positions were not checked against the documents of TI.

## Data sets

- Layout `mmradpose`: 26 joints, the same axes and order as mmRadPose. Works with the released weights.
- Layout `rad`: opens as `xrf55` or `mmvr` in RadarHPE-Toolbox, but holds 26 joints and one radar, not the exact files of
  those data sets.
