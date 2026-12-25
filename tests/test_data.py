"""Data sets, formats and the command line."""
import json

import numpy as np
import pytest
import torch

from videoradar import (
    MeshBody,
    Motion,
    Room,
    load_radar,
    merge_datasets,
    movement,
    rad_cube,
    range_doppler,
    simulate,
    write_dataset,
)
from videoradar.cli import main
from videoradar.library import random_movements

SMALL = dict(points=300, device='cpu', progress=False)


def test_same_seed_same_data():
    m = movement('squat', .5)
    a, b, c = (simulate(m, points=300, device='cpu', seed=s).adc for s in (3, 3, 4))
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert a.shape == (8, 12, 64, 128) and a.dtype == torch.complex64
    whole = simulate(m, points=300, device='cpu', noise=False, batch=8).adc
    parts = simulate(m, points=300, device='cpu', noise=False, batch=2).adc
    assert (whole - parts).norm() < .01 * whole.norm()


def test_mmradpose_layout(tmp_path):
    motions = random_movements(4, seconds=.6, people=2) + [movement('squat', .4)]
    out = write_dataset(tmp_path / 'd', motions, room='random', **SMALL)
    spec, pose, rec, frame = (np.load(out / f'{n}.npy') for n in ('spec', 'pose', 'rec', 'frame'))
    info = json.loads((out / 'info.json').read_text())
    assert spec.shape == (len(pose), 12, 48, 48, 2) and spec.dtype == np.float16
    assert pose.shape[1:] == (26, 3) and np.abs(pose[:, 0]).max() == 0 and 700 < np.abs(pose).max() < 1500
    assert len(info['recordings']) == len(set(info['recordings'])) == 5 and info['lengths'] == np.bincount(rec).tolist()
    assert (frame[rec == 1] == np.arange((rec == 1).sum())).all() and info['simulated'] is True
    alone = simulate(motions[-1], points=300, device='cpu', seed=4, room=Room(**info['rooms'][-1]))
    expected = torch.view_as_real(range_doppler(alone.adc)).numpy()
    assert np.abs(spec[rec == 4] - expected).max() < .02 * np.abs(expected).max()
    with pytest.raises(FileExistsError):
        write_dataset(out, motions, **SMALL)


def test_layout_for_other_radars(tmp_path):
    out = write_dataset(tmp_path / 'h', [movement('walk', .5)], 'ti_iwr1843boost', **SMALL)
    rad = np.load(out / 'train/seq_0000/rad.npy')
    assert rad.shape == (5, 64, 64, 16) and np.load(out / 'train/seq_0000/pose.npy').shape == (5, 26, 3)
    with pytest.raises(ValueError, match='virtual antennas'):
        write_dataset(tmp_path / 'x', [movement('walk', .5)], 'ti_iwr1843boost', layout='mmradpose', **SMALL)


def test_rad_cube_axes():
    radar = load_radar('ti_iwr1843boost')
    m = movement('wave', .5, distance=3, x=-1.5)  # on the left of the radar
    rad = rad_cube(simulate(m, radar, points=500, device='cpu').adc, radar, max_range=8).mean((0, 3))
    r, a = np.unravel_index(int(rad.argmax()), rad.shape)
    assert (r + .5) * 8 / 64 == pytest.approx(3.3, abs=.35)
    assert np.rad2deg(np.arcsin(2 * a / 64 - 1)) == pytest.approx(26, abs=8)


def test_radarhpe_toolbox_reads_the_data(tmp_path):
    radarhpe = pytest.importorskip('radarhpe')
    from radarhpe.data.mmradpose_dataset import BONES, JOINTS

    import videoradar
    assert (videoradar.JOINTS, videoradar.BONES) == (JOINTS, BONES)
    motions = random_movements(2, seconds=.5)
    data = radarhpe.create_dataset('mmradpose', root=write_dataset(tmp_path / 'a', motions, **SMALL), split='all')
    assert len(data) == 16 and data[3]['rad'].shape == (64, 64, 16) and data[3]['pose'].shape == (26, 3)
    write_dataset(tmp_path / 'b', motions, 'ti_iwr6843isk', **SMALL)
    assert radarhpe.create_dataset('xrf55', root=tmp_path / 'b', split='train')[0]['rad'].shape == (64, 64, 16)


def test_real_and_simulated_data_in_one_folder(tmp_path):
    radarhpe = pytest.importorskip('radarhpe')
    from radarhpe.utils.download_util import sample_dir
    simulated = write_dataset(tmp_path / 'a', random_movements(3, seconds=.5), **SMALL)
    both = merge_datasets(tmp_path / 'b', sample_dir(), simulated)
    train, test = (radarhpe.create_dataset('mmradpose', root=both, split=s) for s in ('train', 'test'))
    assert len(train) == 24 and len(test) == len(radarhpe.load_sample())  # the sample holds test participants
    assert (train.load([5])[0].numpy() == np.load(simulated / 'spec.npy')[5]).all()
    assert (test.load([7])[1].numpy() == radarhpe.load_sample().load([7])[1].numpy()).all()
    with pytest.raises(ValueError, match='same name'):
        merge_datasets(tmp_path / 'c', simulated, simulated)


def test_processing_equals_the_toolbox():
    """The range-Doppler cubes of the toolbox sample come out of its raw frame, so real and simulated data are treated alike."""
    pytest.importorskip('radarhpe')
    from radarhpe.utils.download_util import sample_dir
    raw, spec = np.load(sample_dir() / 'adc_frame.npy'), np.load(sample_dir() / 'spec.npy')[10]
    adc = torch.view_as_complex(torch.from_numpy(raw.astype(np.float32)))[None]
    ours = torch.view_as_real(range_doppler(adc))[0].numpy()
    assert np.abs(ours - spec).max() < 2e-3 * np.abs(spec).max()


def test_mesh_instead_of_the_built_in_body():
    m = movement('squat', .5)
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * [.2, .12, .85] + [0, 0, .85]
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6],
                      [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    box = np.repeat(corners[None], len(m), 0) + m.joints[:, :1] * [1, 1, 0]
    recording = simulate(Motion(m.joints, m.fps, vertices=box, faces=faces), points=2000, device='cpu')
    power = (range_doppler(recording.adc, 48, 128, True).abs() ** 2).sum((0, 1, 3))
    assert int(power.argmax()) * recording.radar.range_resolution == pytest.approx(2.88, abs=.15)
    assert MeshBody(box, faces).area.sum().item() == pytest.approx(2 * (.4 * .24 + .4 * 1.7 + .24 * 1.7), rel=1e-3)


def test_person_out_of_range():
    with pytest.raises(ValueError, match='behind the radar'):
        simulate(movement('squat', .5, distance=.1), points=100, device='cpu')
    with pytest.warns(UserWarning, match='folded'):
        simulate(movement('squat', .5, distance=12), points=100, device='cpu')


def test_command_line(tmp_path, capsys):
    main(['demo', '--seconds', '0.5', '--gif', '--device', 'cpu', '-o', str(tmp_path / 'demo')])
    assert {p.name for p in (tmp_path / 'demo').iterdir()} == {'motion.npz', 'recording.npz', 'overview.png', 'animation.gif'}
    with np.load(tmp_path / 'demo/recording.npz') as f:
        assert f['adc'].dtype == np.int16 and f['adc'].shape == (8, 12, 64, 128, 2)
    main(['simulate', str(tmp_path / 'demo/motion.npz'), '--device', 'cpu', '--room', '-r', 'ti_iwr1843boost',
          '-o', str(tmp_path / 's')])
    main(['dataset', '-n', '2', '--seconds', '0.5', '--device', 'cpu', '-o', str(tmp_path / 'data')])
    main(['radars'])
    assert 'ti_awr2243' in capsys.readouterr().out
    with pytest.raises(SystemExit, match='no video'):
        main(['simulate', 'missing.mp4', '-o', str(tmp_path / 'v')])
