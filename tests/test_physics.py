"""The simulated signal against theory: exact delays, resolution, signs, echo area, radar equation."""
import math

import numpy as np
import pytest
import torch

from videoradar import Body, MeshBody, Radar, Reflection, Room, echoes, list_radars, load_radar, movement, range_doppler, simulate
from videoradar.process import remove_static, steering
from videoradar.radar import C
from videoradar.scatter import visible
from videoradar.signal import add_noise, noise_power, static_echoes, surface_echoes
from videoradar.simulate import instants

RADARS = list_radars()


def target(radar, position, velocity=(0, 0, 0)):
    """One moving point, seen from the radar: ``position`` relative to it."""
    p = torch.tensor(position, dtype=torch.float64) + torch.tensor(radar.position, dtype=torch.float64)
    step = torch.tensor(velocity, dtype=torch.float64) * radar.frame_time_s / 2
    return torch.stack([p - step, p, p + step])[None, :, None]


def exact(radar, position, velocity):
    """Brute force: the true distance at the time of every chirp."""
    tx, rx = radar.antenna_positions()
    sample = np.arange(radar.samples) / radar.samples
    out = []
    for i, j in radar.channels():
        t = (np.arange(radar.loops) - (radar.loops - 1) / 2) * radar.loop_time_s + (i - (len(tx) - 1) / 2) * radar.chirp_time_s
        p = np.asarray(position) + np.asarray(radar.position) + np.asarray(velocity) * t[:, None]
        delay = (np.linalg.norm(p - tx[i], axis=1) + np.linalg.norm(p - rx[j], axis=1)) / C
        out.append(np.exp(2j * np.pi * (radar.start_freq_hz + radar.bandwidth_hz * sample[:, None]) * delay))
    return np.stack(out)


def one(n=1):
    return torch.ones(1, n, dtype=torch.float64)


@pytest.mark.parametrize('name', RADARS)
@pytest.mark.parametrize('position, velocity', [((0, 3, 0), (0, 0, 0)), ((.8, 3, .4), (-.5, 1.5, .3))])
def test_signal_equals_exact_delays(name, position, velocity):
    radar = load_radar(name)
    signal, truth = echoes(target(radar, position, velocity), one(), radar)[0].numpy(), exact(radar, position, velocity)
    match = np.vdot(truth, signal) / np.linalg.norm(truth) / np.linalg.norm(signal)
    assert match.real > .96  # also the absolute phase


@pytest.mark.parametrize('name', RADARS)
def test_range_velocity_and_direction(name):
    radar = load_radar(name)
    speed = .4 * radar.max_velocity
    for azimuth, elevation in ((0, 0), (25, 0), (-25, 12)):  # degrees; positive: left, up
        a, e = np.deg2rad([azimuth, elevation])
        direction = np.array([-np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])
        x = echoes(target(radar, 4 * direction, speed * direction), one(), radar)
        z = range_doppler(x, radar.samples, radar.loops, True)[0]
        power = (z.abs() ** 2).sum(0)
        r, d = np.unravel_index(int(power.argmax()), power.shape)
        assert abs(r * radar.range_resolution - 4) <= radar.range_resolution
        assert abs((d - radar.loops // 2) * radar.velocity_resolution - speed) <= radar.velocity_resolution  # positive: away
        # the transmitters send at different times, so remove the phase of the movement in between
        sender = torch.tensor([i for i, _ in radar.channels()])
        cell = z[:, r, d] * torch.exp(-2j * math.pi * 2 * speed * sender * radar.chirp_time_s / radar.wavelength)
        angles = torch.deg2rad(torch.arange(-60., 61))
        spectrum = (steering(radar, angles, torch.full((121,), float(e))).conj() @ cell).abs()
        assert abs(int(spectrum.argmax()) - 60 - azimuth) <= 3
        if len(np.unique(radar.virtual_antennas()[:, 0])) > 1:
            spectrum = (steering(radar, torch.full((121,), float(a)), angles).conj() @ cell).abs()
            assert abs(int(spectrum.argmax()) - 60 - elevation) <= 4


def test_two_targets_are_separated_at_the_range_resolution():
    radar = load_radar('ti_iwr1843boost')
    def dip(gap):  # noqa: E306
        p = torch.cat([target(radar, (0, 3, 0)), target(radar, (0, 3 + gap, 0))], 2)
        phase = torch.tensor([0., math.pi / 2 - 4 * math.pi * gap * (radar.start_freq_hz + radar.bandwidth_hz / 2) / C])
        x = echoes(p, one(2), radar, phase)[0, 0, :, 0]
        s = torch.fft.fft(x, 4096).abs()
        k = lambda r: round(r / radar.range_resolution * 4096 / radar.samples)
        return float(s[k(3):k(3 + gap) + 1].min() / s.max())
    assert dip(2 * radar.range_resolution) < .6 and dip(.4 * radar.range_resolution) > .8


def test_radar_numbers_from_the_papers():
    boost = load_radar('ti_iwr1843boost')
    assert boost.max_range == pytest.approx(11, abs=.1)
    assert boost.range_resolution == pytest.approx(C / 2 / (60.012e12 * 256 / 4.4e6), rel=1e-3)
    aop = load_radar('ti_iwr6843aop')
    assert (aop.range_resolution, aop.velocity_resolution) == (pytest.approx(.148, abs=.002), pytest.approx(.078, abs=.001))
    assert len({tuple(c) for c in load_radar('ti_awr2243').virtual_antennas().tolist()}) == 86  # MMVR, section 3.2


def sphere(radius, centre, rings=60):
    u, v = np.meshgrid(np.linspace(0, np.pi, rings + 1), np.linspace(0, 2 * np.pi, 2 * rings, endpoint=False), indexing='ij')
    p = np.stack([np.sin(u) * np.cos(v), np.sin(u) * np.sin(v), np.cos(u)], -1).reshape(-1, 3) * radius + centre
    i = np.arange(rings * 2 * rings)
    right = i // (2 * rings) * 2 * rings + (i + 1) % (2 * rings)
    down = 2 * rings
    return p, np.concatenate([np.stack([i, i + down, right], 1), np.stack([right, i + down, right + down], 1)])


@pytest.mark.parametrize('slope', [.05, .15])
def test_echo_area_of_a_sphere(slope):
    """A smooth sphere has the echo area pi a^2 |R|^2 (geometrical optics), and (1 - a / d)^2 of it at the distance d."""
    centre, radius = np.array([0, 5, 0.]), .2
    vertices, faces = sphere(radius, centre)
    surface = MeshBody(vertices[None], faces, 200_000)(torch.tensor(vertices[None]).float())
    assert surface.area.sum().item() == pytest.approx(4 * math.pi * radius ** 2, rel=.01)
    direction = -surface.points / surface.points.norm(dim=-1, keepdim=True)
    area = Reflection(slope, .4).echo_area((surface.normals * direction).sum(-1), surface.area).sum().item()
    expected = math.pi * radius ** 2 * .4 * (1 - radius / 5) ** 2
    assert area == pytest.approx(expected * (1 + slope ** 2), rel=.01)


def test_only_the_near_side_is_seen_even_if_the_faces_look_inwards():
    vertices, faces = sphere(.3, np.array([0, 3, 0.]))
    for f in (faces, faces[:, ::-1].copy()):
        s = MeshBody(vertices[None], f, 5000)(torch.tensor(vertices[None]).float())
        seen, _ = visible(s.points, s.normals, torch.zeros(3))
        assert s.points[seen][:, 1].max() < 3 and .4 < seen.float().mean() < .52


def test_a_body_part_hides_what_is_behind_it():
    points, normals = [], []
    for y in (2., 3.):
        v, f = sphere(.3, np.array([0, y, 0.]))
        s = MeshBody(v[None], f, 5000)(torch.tensor(v[None]).float())
        points.append(s.points), normals.append(s.normals)
    seen, _ = visible(torch.cat(points, 1), torch.cat(normals, 1), torch.zeros(3))
    assert seen[0, :5000].float().mean() > .38 and seen[0, 5000:].float().mean() < .02


def test_radar_equation_and_noise():
    radar = load_radar('ti_iwr6843aop').moved(position=(0, 0, 0))
    power = {}
    for distance in (2., 4.):
        v, f = sphere(.1, np.array([0, distance, 0.]))
        v = torch.tensor(v[None]).float()
        s = MeshBody(v, f, 20_000)(v)
        phase = 2 * math.pi * torch.rand(20_000, generator=torch.Generator().manual_seed(1))
        repeat = s.points[:, None].expand(-1, 3, -1, -1)
        power[distance] = np.mean([surface_echoes(repeat, s.normals, s.area, radar, Reflection(.3, .4), phase=phase.roll(k * 997))
                                   .abs().square().mean().item() for k in range(24)])
    # P_r = P_t G^2 lambda^2 sigma / ((4 pi)^3 R^4), measured to the near side of the sphere
    gain = 10 ** ((radar.tx_power_dbm + 2 * radar.antenna_gain_dbi) / 10)
    sigma = .4 * math.pi * .1 ** 2 * (1 - .1 / 4) ** 2
    expected = gain * radar.wavelength ** 2 * sigma / (4 * math.pi) ** 3 / (4 - .1) ** 4
    assert power[4.] == pytest.approx(expected, rel=.35)  # the echo area of a rough sphere fluctuates (speckle)
    assert 10 * math.log10(power[2.] / power[4.]) == pytest.approx(12.4, abs=2)
    noise = add_noise(torch.zeros(4, 12, 64, 128, dtype=torch.complex64), radar)
    assert noise.abs().square().mean().item() == pytest.approx(noise_power(radar), rel=.02)
    assert 10 * math.log10(noise_power(radar)) == pytest.approx(-174 + 14 + 10 * math.log10(3.76e6), abs=.1)


def test_floor_adds_an_echo_from_below_at_a_longer_range():
    radar = load_radar('ti_iwr6843aop')
    motion = movement('squat', 1.)
    options = dict(noise=False, points=1000, device='cpu')
    plain, floor = (simulate(motion, radar, room=r, **options).adc for r in (Room(), Room(floor=.8)))
    ghost = range_doppler(floor - plain, 48, 128, True)
    body = range_doppler(plain, 48, 128, True)
    centre = lambda z: ((z.abs() ** 2).sum((0, 1, 3)) * torch.arange(48)).sum() / (z.abs() ** 2).sum()
    assert .8 < centre(ghost) - centre(body) < 5
    def elevation(z):  # noqa: E306
        angles = torch.deg2rad(torch.arange(-60., 61))
        s = steering(radar, torch.zeros(121), angles)
        return float((torch.einsum('av,tvrd->atrd', s.conj(), z).abs() ** 2).sum((1, 2, 3)).argmax() - 60)
    assert elevation(ghost) < elevation(body) - 5


def test_walls_add_later_echoes_only():
    motion = movement('wave', 1.)
    options = dict(noise=False, points=1000, device='cpu')
    plain, room = (simulate(motion, room=r, **options).adc for r in (Room(), Room(diffuse=.3, width=5, back=5)))
    extra = (range_doppler(room - plain, 48, 128, True).abs() ** 2).sum((0, 1, 3))
    assert extra[24:40].sum() > 10 * extra[:17].sum() and extra.sum() > 0


@pytest.mark.parametrize('name', ['ti_iwr1843boost', 'ti_iwr6843aop'])
def test_back_wall_has_the_right_distance_and_strength(name):
    radar = load_radar(name)
    back = 5.0
    wall = static_echoes(radar, Room(floor=0, wall=.2, diffuse=0, back=back, width=1000, height=1000, static=True))
    profile = torch.fft.fft(wall, 4096, dim=1).abs().mean(0)
    distance = float(profile.argmax()) / 4096 * radar.samples * radar.range_resolution
    assert distance == pytest.approx(back, abs=radar.range_resolution / 2)
    # a flat mirror is like a second radar at twice the distance (Friis)
    received = radar.tx_power_dbm + 2 * radar.antenna_gain_dbi + 20 * math.log10(radar.wavelength / (4 * math.pi * 2 * back) * .2)
    assert 10 * math.log10(float((wall.abs() ** 2).mean())) == pytest.approx(received, abs=.3)


def test_static_echoes_do_not_change_and_can_be_removed():
    person, options = movement('walk', 1.0), {'floor': .3, 'wall': .1, 'diffuse': .3, 'boxes': ((1.5, 4, 0, .5, .5, 1),)}
    empty = simulate(person, room=Room(**options), noise=False, points=500).adc
    full = simulate(person, room=Room(**options, static=True), noise=False, points=500).adc
    added = full - empty
    assert (added - added[:1, :, :, :1]).abs().max() < 1e-3 * added.abs().max()
    assert (remove_static(full) - remove_static(empty)).abs().max() < 1e-3 * remove_static(empty).abs().max()


def test_a_box_is_seen_at_its_front_face():
    radar = load_radar('ti_iwr1843boost')
    room = Room(boxes=((0, 3.25, 0, .5, .5, 2),), static=True)
    vertices, faces = room.box_mesh()
    corners = vertices[faces]
    assert (np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) * corners[:, 0]).sum() / 6 == pytest.approx(.5)
    profile = torch.fft.fft(static_echoes(radar, room), dim=1).abs().mean(0)
    assert float(profile.argmax()) * radar.range_resolution == pytest.approx(3.0, abs=.1)


def test_speed_of_fast_movements_is_kept():
    t = torch.arange(60, dtype=torch.float64) / 15
    x = torch.sin(2 * math.pi * 2 * t)[:, None]
    p = instants(x, 15., .001)
    speed = ((p[:, 2] - p[:, 0]) / .002)[5:-5, 0]
    assert speed.abs().max() == pytest.approx(4 * math.pi, rel=.04)


def test_gradient_reaches_the_joints():
    """The simulator is differentiable: the power changes as a finite difference predicts."""
    radar = load_radar('ti_iwr6843aop').moved(samples=16, loops=4, chirp_time_s=1e-4)
    joints = torch.tensor(movement('stand', .2).joints[:3], dtype=torch.float64)
    body = Body(joints, 300)
    def loss(shift):  # noqa: E306
        s = body(joints + shift * torch.tensor([0., 1, 0]))
        x = surface_echoes(s.points[:, None].expand(-1, 3, -1, -1), s.normals, s.area.double(), radar)
        return torch.view_as_real(x).double()[..., 0].sum() * 1e6
    shift = torch.zeros((), dtype=torch.float64, requires_grad=True)
    loss(shift).backward()
    step = 2e-6
    with torch.no_grad():
        numeric = (loss(torch.tensor(step)) - loss(torch.tensor(-step))) / (2 * step)
    assert shift.grad.item() == pytest.approx(numeric.item(), rel=.05) and abs(numeric) > 0


def test_settings_are_checked(tmp_path):
    file = tmp_path / 'mine.yaml'
    text = ('start_freq_hz: 60e9\nbandwidth_hz: 2e9\nsamples: 128\nloops: 32\nchirp_time_s: 1e-4\nframe_rate_hz: 20\n'
            'tx: [[0, 0]]\nrx: [[0, 0], [1, 0]]\n')
    file.write_text(text)  # YAML reads 60e9 as text
    assert load_radar(file).start_freq_hz == 60e9 and load_radar(file).name == 'mine'
    file.write_text(text + 'bandwith: 1\n')
    with pytest.raises(ValueError, match='bandwith'):
        load_radar(file)
    with pytest.raises(FileNotFoundError, match='ti_iwr1843boost'):
        load_radar('iwr9999')
    with pytest.raises(ValueError, match='longer than one frame'):
        Radar('x', 60e9, 1e9, 64, 1000, 1e-4, 20, [[0, 0]], [[0, 0]])
