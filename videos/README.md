# Put your videos here

```bash
pip install -e ".[video]"
python run.py
```

`run.py` finds every video in this folder (mp4, mov, avi, mkv, webm, m4v) and writes to `outputs/<name of the video>/`:

| File | Content |
|---|---|
| `story.gif`, `story.png` | Video, room, human mesh and simulated radar, side by side |
| `recording.npz` | ADC samples of the radar and the 3D poses |
| `motion.npz` | Joints and human mesh over time |

Finished videos are skipped until they or their settings change. Everything runs on your computer, and git ignores the videos you put
here.

**When you film:** one person, the whole body in view, a camera that does not move. Measure the distance to the person at the start and
write it into [`settings.yaml`](settings.yaml) as `start_distance`; without it, distances and speeds are only roughly right.

**The samples** `sample_*.mp4` show nobody. They are built-in movements, filmed by a virtual camera
([`make_sample_videos.py`](../examples/make_sample_videos.py)), and you may use them freely. Delete them if you only want your own.
