<p align="center">
  <img src="assets/video_to_mmwave.gif" alt="VideoRadarSim — video, static environment and its echoes, human mesh, and the simulated mmWave signal, in step" width="100%">
</p>

<p align="center">
  <b>VideoRadarSim</b><br>
  <i>From ordinary video to trainable mmWave radar data — physics-first, toolbox-ready.</i><br>
  Developed by <a href="https://zhengshuntian.github.io/">Shuntian Zheng</a>, University of Warwick
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python"></a>
  <a href="https://github.com/DandongExpress/RadarHPE-Toolbox"><img src="https://img.shields.io/badge/companion-RadarHPE--Toolbox-0A66C2" alt="Toolbox"></a>
  <img src="https://img.shields.io/badge/status-v0.2%20alpha-orange" alt="Status">
</p>

<p align="center">
  <a href="#why-this-matters">Why</a> ·
  <a href="#what-you-get">What you get</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#ecosystem">Ecosystem</a> ·
  <a href="#roadmap">Roadmap</a>
</p>

---

## Why this matters

Millimeter-wave radar can sense human motion **without cameras** — privacy-preserving, illumination-invariant, and deployable on low-cost chips. It is a natural fit for eldercare, rehab monitoring, smart spaces, and any setting where continuous video is unacceptable.

But progress is bottlenecked by **data**:

| Reality today | What that costs |
|---|---|
| Real mmWave capture needs radar hardware, careful sync, and labeled pose | Weeks of lab time per environment |
| Public datasets are small, scene-specific, and hard to extend | Models overfit rooms and radar chips |
| Simulators are fragmented (Doppler-only, depth-camera dependent, paper-specific) | Every lab re-implements glue code |

**VideoRadarSim** attacks that bottleneck at the source.

> Turn the world’s abundant video into **physics-grounded, pose-labeled mmWave signals** — so researchers can train, ablate, and deploy sensing systems without waiting for another full radar collection campaign.

We are not building a black-box video-to-heatmap generator. We are building an **open, extensible physical pipeline**: video → 3D human mesh → radar scatterers → FMCW IF → Range-Angle-Doppler heatmaps, with export formats that plug into [RadarHPE-Toolbox](https://github.com/DandongExpress/RadarHPE-Toolbox).

In our own tests against a real 60 GHz radar, with motion capture as input, VideoRadarSim had the best overall scores among the simulators we tried.

That separation of concerns is the point: each stage can be improved independently, validated against physics, and reused across papers — instead of another one-off simulation script that dies with the paper.

---

## What you get

<table>
<tr>
<td width="50%">

**For researchers**
- Physics-guided FMCW synthesis (chirp → IF → FFT)
- TI radar profiles from single chips to a cascade; your own radar is one YAML file
- Pose-labeled synthetic heatmaps for pretraining & ablation
- Export layout ready for RadarHPE-Toolbox

</td>
<td width="50%">

**For the community**
- MIT-licensed, pip-installable Python package
- Runnable demos with **no GPU and no video download**
- Documented physics assumptions & known limitations
- A path from MVP → video backends → sim-to-real

</td>
</tr>
</table>

```text
RGB Video / Mesh  →  3D Human  →  Scatterers  →  FMCW IF  →  Heatmap  →  Trainable Data
     (abundant)        (pose GT)     (physics)     (radar)     (HPE-ready)   (scale)
```

---

## Quick start

### Your videos → radar data, with one command

```bash
git clone https://github.com/DandongExpress/VideoRadarSim.git
cd VideoRadarSim
pip install -e ".[video]"

python run.py
```

`run.py` finds every video in the folder [`videos/`](videos) and simulates what a radar at the place of the camera would measure. Three
samples are included. **Put your own videos there and run it again.**

For every video, `outputs/` gets an animation like the one at the top of this page, `recording.npz` (ADC samples and 3D pose labels) and `motion.npz` (joints and human
mesh). Write the distance to the person and the size of your room into [`videos/settings.yaml`](videos/settings.yaml); they are not taken
from the video. It runs on a CPU, and your videos stay on your computer. The first run downloads the pose model of MediaPipe (31 MB).

### Without a video

```bash
videoradar demo --gif                                 # a person who squats: no video, no GPU, no download
videoradar simulate walk --room -r ti_iwr1843boost    # another movement and radar, with the echoes of a room
videoradar radars                                     # the built-in radars
```

`videoradar demo` and `simulate` write `recording.npz` (ADC samples and 3D pose labels), `overview.png` and, with `--gif`, an animation:

<p align="center"><img src="assets/demo.gif" alt="A simulated walk: skeleton, distance and velocity, distance and direction" width="90%"></p>

### Python API

```python
import videoradar as vr

person = vr.movement('walk', seconds=6, distance=3.0)
recording = vr.simulate(person, 'ti_iwr6843aop', room=vr.Room(floor=0.3, diffuse=0.1))

recording.adc                       # complex ADC samples: frames, antennas, samples, chirps
recording.pose                      # 26 joints in mm, relative to the hips
vr.range_doppler(recording.adc)     # the input of RadarHPE-Toolbox, PULSE, Agile and PPPR
```

The person can also come from a video, from any skeleton, or from a mesh:

```python
person = vr.motion_from_video('walk.mp4', distance=3.5)                       # pip install "videoradar[video]"
person = vr.Motion.from_joints(joints, fps=30, layout='smpl', up='y')          # AMASS, WHAM, GVHMR, ...
person = vr.Motion(joints, fps=30, vertices=vertices, faces=faces)             # your own body mesh
person = person.with_mesh()                                                    # or a closed mesh around any skeleton
```

### Data for RadarHPE-Toolbox

```bash
videoradar dataset -n 200 -o data/simulated           # another person, place, direction and room in every recording
```

```python
import radarhpe
data = radarhpe.create_dataset('mmradpose', root='data/simulated', split='all')
```

For PULSE, Agile and PPPR, join it with the real recordings. Simulated people have numbers from 101, so they are only used for
training, and validation and test stay real:

```python
vr.merge_datasets('data/both', 'data/mmRadPose', 'data/simulated')
```

[`examples/mix_with_real.py`](examples/mix_with_real.py) trains a network of the toolbox with a few real and many simulated recordings.

> **v0.2 note:** the simulator was written anew. The video step uses MediaPipe Pose, whose model file is downloaded once. Please read the [limitations](docs/limitations.md) before you train on simulated data.

---

## Architecture

| Module | Role |
|--------|------|
| `videoradar.video` · `videoradar.motion` · `videoradar.library` | The moving person: from a video, from other skeletons, or a built-in movement |
| `videoradar.body` · `videoradar.mesh` · `videoradar.scatter` | Skin points or a closed mesh around the skeleton (or your mesh) → visible points and their echo strength |
| `videoradar.radar` · `videoradar.signal` | Radar settings and antennas; FMCW signal, echoes of the room and its furniture, noise |
| `videoradar.process` · `videoradar.plot` · `videoradar.scene` | Range / Doppler / angle FFT, micro-Doppler; pictures and animations |
| `videoradar.run` | All steps for a folder of videos |
| `videoradar.dataset` | Data sets in the layouts of RadarHPE-Toolbox |

Built-in radars: `ti_iwr6843aop` (antenna on package) · `ti_iwr1843boost` (77 GHz) · `ti_iwr6843isk` (60 GHz) · `ti_awr2243` (cascade of four chips). Your own radar is a YAML file of a dozen lines.

Docs: [Physics](docs/physics_assumptions.md) · [Limitations](docs/limitations.md) · [Tutorials](docs/Tutorials.md) · [Roadmap](docs/roadmap.md)

---

## Ecosystem

VideoRadarSim is the **data generation** layer of a broader open stack for deployable mmWave human sensing:

| Project | Role | Venue |
|---------|------|-------|
| **VideoRadarSim** (this repo) | Video / mesh → synthetic mmWave data | Open infrastructure |
| [RadarSceneStudio](https://github.com/DandongExpress/RadarSceneStudio) | A sentence or a few lines of text → rooms and moving people, as input for this simulator | Open infrastructure |
| [RadarHPE-Toolbox](https://github.com/DandongExpress/RadarHPE-Toolbox) | Unified train / eval / model zoo | Open infrastructure |
| [PPPR](https://github.com/DandongExpress/PPPR) | Physics-informed human representation | UbiComp / IMWUT 2026 |
| [PULSE](https://github.com/DandongExpress/Doppler-Prompting-for-Stable-mmWave-based-Human-Pose-Estimation) | Doppler prompting for stable pose | ICML 2026 |
| [Agile mmWave HPE](https://github.com/DandongExpress/Agile-MmWave-Hpe) | Lightweight pose estimation for edge devices | ICME 2026 |

```text
  Video ──► VideoRadarSim ──► Synthetic Heatmaps
                                    │
                                    ▼
                         RadarHPE-Toolbox
                         (datasets · metrics · models)
                                    │
                    ┌───────────────┼───────────────┐
                    ▼               ▼               ▼
                  PPPR            PULSE         Agile-HPE
              (representation)  (stability)   (edge preprocess)
```

If you care about **privacy-preserving sensing that survives new rooms and new radar chips**, this stack is meant to be shared ground — not another isolated paper dump.

---

## Roadmap

| Version | Focus |
|---------|--------|
| **v0.1** | Mesh → FMCW → heatmap; TI profiles |
| **v0.2** (now) | New core: ADC signal with absolute level, MIMO in azimuth and elevation, room echoes, GPU, differentiable; video step; Toolbox data sets |
| **v0.3** | Better depth from video; PPPR-style joint scatterers; better materials and rooms |
| **v0.4** | Real-vs-synthetic reports; multi-person; community model recipes |

See [docs/roadmap.md](docs/roadmap.md) for the full checklist.

---

## Call for collaborators

We welcome:

- Ports of new scatterer / radar / vision backends
- Real-vs-synthetic evaluation on public HPE datasets
- Industry partners who need scalable labeled radar data for health & smart-space deployment
- Tutorials, bug reports, and PRs that make the first-hour experience smoother

Open an issue before large PRs so we can align on API shape. Stars and citations help this become shared infrastructure.

---

## Citation

If you use VideoRadarSim, please **star this repository**, cite the method paper(s) corresponding to any RadarHPE models you train on the synthetic data, and consider citing [RadarHPE-Toolbox](https://github.com/DandongExpress/RadarHPE-Toolbox) when you use the shared loaders and metrics.

BibTeX for related method papers is maintained in the Toolbox README and in this repo’s [`CITATION.cff`](CITATION.cff).

---

## License

Released under the [MIT License](LICENSE).
