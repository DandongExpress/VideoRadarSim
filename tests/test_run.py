"""One command for a folder of videos."""
import json
from pathlib import Path

import numpy as np
import pytest

from videoradar import movement, run
from videoradar.cli import main
from videoradar.mesh import HumanMesh
from videoradar.video import MODEL

SAMPLES = Path(__file__).parents[1] / 'videos'


def test_finds_videos_and_skips_the_finished_ones(tmp_path, monkeypatch, capsys):
    folder, calls = tmp_path / 'videos', []
    folder.mkdir()
    for name in ('b.MP4', 'a.mov', 'a.avi', 'broken.mkv', 'notes.txt', '.hidden.mp4'):
        (folder / name).write_bytes(b'x')

    def fake(path, out, **settings):
        if path.stem == 'broken':
            raise ValueError('no person found')
        calls.append((path.name, out.name, settings))
        out.mkdir(parents=True)

    monkeypatch.setattr(run, 'process_video', fake)
    (folder / 'settings.yaml').write_text('all: {seconds: 5}\nb.MP4: {start_distance: 3, room: {back: 4}}\n')
    assert run.process_folder(folder, tmp_path / 'out') == ['broken.mkv']  # the others are still processed
    assert [c[:2] for c in calls] == [('a.avi', 'a.avi'), ('a.mov', 'a.mov'), ('b.MP4', 'b')]
    assert calls[2][2]['seconds'] == 5 and calls[2][2]['start_distance'] == 3
    assert calls[2][2]['room']['back'] == 4 and calls[2][2]['room']['static'] and 'back' not in calls[0][2]['room']
    assert 'no person found' in capsys.readouterr().out
    monkeypatch.setattr(run, 'process_video', lambda path, out, **_: (calls.append(path.name), out.mkdir(exist_ok=True)))
    del calls[:]
    (folder / 'settings.yaml').write_text('all: {seconds: 5}\nb.MP4: {start_distance: 3.5}\n')
    run.process_folder(folder, tmp_path / 'out')
    assert calls == ['b.MP4', 'broken.mkv']  # changed settings, and the one that failed


def test_mistakes_get_a_clear_message(tmp_path):
    with pytest.raises(FileNotFoundError, match='no video in'):
        run.process_folder(tmp_path)
    (tmp_path / 'settings.yaml').write_text('me.mp4: {distance: 3, room: {depth: 4}}')
    with pytest.raises(ValueError, match='unknown setting distance, room: depth'):
        run.read_settings(tmp_path)
    with pytest.raises(SystemExit, match='no video in'):
        main(['run', str(tmp_path / 'empty')])


def test_room_has_space_for_the_person(capsys):
    joints = movement('walk', 2, distance=8).joints
    assert run.fitted_room({}, joints).back > joints[..., 1].max()
    assert not capsys.readouterr().out
    run.fitted_room({'back': 5}, joints)
    assert 'through a wall' in capsys.readouterr().out


def test_settings_of_the_samples():
    settings = run.read_settings(SAMPLES)
    names = [p.name for p in run.find_videos(SAMPLES) if p.name.startswith('sample_')]
    assert len(names) == 3 and all(settings(name)['fov'] == 60 for name in names)


def test_every_part_of_the_mesh_has_a_color():
    mesh = HumanMesh(movement('stand', .2).joints)
    colors = mesh.colors()
    assert colors.shape == mesh.faces.shape and 0 <= colors.min() and colors.max() <= 1
    assert len(np.unique(colors.round(2), axis=0)) > 6


def test_sample_video_from_start_to_end(tmp_path):
    """The movement in the sample video is known. Needs MediaPipe and its model."""
    pytest.importorskip('mediapipe')
    if not (Path.home() / '.cache' / 'videoradar' / MODEL).is_file():
        pytest.skip('the pose model is not downloaded')
    settings = {**run.read_settings(SAMPLES)('sample_walk.mp4'), 'seconds': 3}
    run.process_video(SAMPLES / 'sample_walk.mp4', tmp_path, **settings)
    out = np.load(tmp_path / 'recording.npz')
    truth = movement('walk', 6, fps=15, distance=3.0).resampled(10).joints[:len(out['joints'])]
    assert np.median(np.linalg.norm(out['joints'][:, 0, :2] - truth[:, 0, :2], axis=-1)) < .4
    assert np.linalg.norm((out['joints'] - out['joints'][:, :1]) - (truth - truth[:, :1]), axis=-1).mean() < .16
    assert (tmp_path / 'story.gif').stat().st_size > 1e5
    assert json.loads(str(np.load(tmp_path / 'motion.npz')['info']))['start'] == 0
