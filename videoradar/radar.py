"""The radar: waveform, antennas and where it stands.

World frame of the whole package, in metres: x to the right as seen from the radar, y away from the radar, z up.

Antenna positions are given on a grid with half a wavelength between neighbours, as (column, row): columns count to the right
and rows count down, both as seen from the radar looking at the scene. With the phase convention of :mod:`videoradar.signal`
(a longer path has a larger phase) the phase then grows with the column for a target on the left and with the row for a target
above the radar. mmRadPose and RadarHPE-Toolbox use the same signs.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml

C = 299_792_458.0
PRESETS = Path(__file__).parent / 'presets'


@dataclass(frozen=True)
class Radar:
    """FMCW radar with time-division MIMO: the transmitters send one after the other."""

    name: str
    start_freq_hz: float  #: frequency at the first ADC sample
    bandwidth_hz: float  #: swept while the ADC samples (slope x samples / sample rate), it sets the range resolution
    samples: int  #: ADC samples per chirp
    loops: int  #: chirps per transmitter in one frame
    chirp_time_s: float  #: from the start of one chirp to the start of the next, idle time included
    frame_rate_hz: float
    tx: tuple  #: (column, row) of every transmitter, in the order in which they send
    rx: tuple  #: (column, row) of every receiver
    sample_rate_hz: float = 5e6  #: only used for the noise bandwidth
    tx_power_dbm: float = 12.0
    antenna_gain_dbi: float = 6.0  #: of one element at boresight, for the transmitter and for the receiver
    beamwidth_deg: tuple = (110.0, 110.0)  #: half-power width of one element, azimuth and elevation
    noise_figure_db: float = 14.0
    position: tuple = (0.0, 0.0, 1.0)
    yaw_deg: float = 0.0  #: 0 looks along +y, positive turns to the left
    pitch_deg: float = 0.0  #: positive looks up
    roll_deg: float = 0.0  #: around the line of sight, positive clockwise as seen from behind; 90 swaps azimuth and elevation
    adc_gain: float = 6.0e5  #: ADC counts per square root of a milliwatt at the antenna
    grid: tuple = field(default=())  #: optional order of the virtual channels as (row, column); () keeps TX by TX
    source: str = ''  #: where the numbers come from

    def __post_init__(self):
        # YAML reads 60e9 as a string (it wants 60.0e+9), so convert everything that should be a number
        for name in ('start_freq_hz', 'bandwidth_hz', 'chirp_time_s', 'frame_rate_hz', 'sample_rate_hz', 'tx_power_dbm',
                     'antenna_gain_dbi', 'noise_figure_db', 'yaw_deg', 'pitch_deg', 'roll_deg', 'adc_gain'):
            object.__setattr__(self, name, float(getattr(self, name)))
        for name in ('samples', 'loops'):
            object.__setattr__(self, name, int(getattr(self, name)))
        for name in ('tx', 'rx', 'grid'):
            object.__setattr__(self, name, tuple(tuple(int(v) for v in p) for p in getattr(self, name)))
        for name in ('position', 'beamwidth_deg'):
            object.__setattr__(self, name, tuple(float(v) for v in getattr(self, name)))
        if min(self.start_freq_hz, self.bandwidth_hz, self.chirp_time_s, self.frame_rate_hz, self.samples, self.loops) <= 0:
            raise ValueError(f'{self.name}: frequencies, times and counts must be positive')
        if self.frame_time_s > 1 / self.frame_rate_hz + 1e-9:
            raise ValueError(f'{self.name}: the chirps of a frame take {self.frame_time_s * 1e3:.1f} ms, '
                             f'longer than one frame at {self.frame_rate_hz:g} Hz')
        if self.grid and sorted(self.grid) != sorted(self._cells()):
            raise ValueError(f'{self.name}: grid does not list the virtual antennas of tx and rx')

    # derived quantities ------------------------------------------------------------------------------------------------
    @property
    def wavelength(self) -> float:
        """At the centre of the sampled band."""
        return C / (self.start_freq_hz + self.bandwidth_hz / 2)

    @property
    def spacing(self) -> float:
        """Half a wavelength at the start frequency, the unit of the antenna grid."""
        return C / self.start_freq_hz / 2

    @property
    def loop_time_s(self) -> float:
        return self.chirp_time_s * len(self.tx)

    @property
    def frame_time_s(self) -> float:
        return self.loop_time_s * self.loops

    @property
    def range_resolution(self) -> float:
        return C / (2 * self.bandwidth_hz)

    @property
    def max_range(self) -> float:
        """Echoes from farther away appear at a wrong, shorter range (complex sampling)."""
        return self.range_resolution * self.samples

    @property
    def velocity_resolution(self) -> float:
        return self.wavelength / (2 * self.frame_time_s)

    @property
    def max_velocity(self) -> float:
        """Faster movement along the line of sight wraps around. Time-division MIMO divides it by the number of transmitters."""
        return self.wavelength / (4 * self.loop_time_s)

    # antennas ----------------------------------------------------------------------------------------------------------
    def _cells(self):
        return [(t[1] + r[1], t[0] + r[0]) for t in self.tx for r in self.rx]

    def channels(self):
        """[(transmitter, receiver)] of every virtual antenna, in the order of the data."""
        pairs = [(i, j) for i in range(len(self.tx)) for j in range(len(self.rx))]
        if not self.grid:
            return pairs
        cells = self._cells()
        return [pairs[cells.index(cell)] for cell in self.grid]

    def virtual_antennas(self) -> np.ndarray:
        """[V, 2] (row, column) of every virtual antenna, in the order of the data."""
        return np.array(self.grid or self._cells())

    def axes(self) -> np.ndarray:
        """Rows: right, forward, up of the radar in world coordinates."""
        y, p = np.deg2rad([self.yaw_deg, self.pitch_deg])
        right = np.array([np.cos(y), np.sin(y), 0])
        forward = np.array([-np.sin(y) * np.cos(p), np.cos(y) * np.cos(p), np.sin(p)])
        up = np.cross(right, forward)
        r = np.deg2rad(self.roll_deg)
        return np.stack([np.cos(r) * right - np.sin(r) * up, forward, np.sin(r) * right + np.cos(r) * up])

    def antenna_positions(self):
        """World positions of the transmitters [TX, 3] and receivers [RX, 3]."""
        right, _, up = self.axes()
        place = lambda cells: np.array([np.asarray(self.position) + self.spacing * (c * right - r * up) for c, r in cells])
        return place(self.tx), place(self.rx)

    def moved(self, **changes) -> 'Radar':
        """A copy with other settings, for example ``radar.moved(position=(0, 0, 1.5), pitch_deg=-10)``."""
        return replace(self, **changes)

    def summary(self) -> str:
        cells = self.virtual_antennas()
        return (f'{self.name}: {self.start_freq_hz / 1e9:g} GHz, {self.bandwidth_hz / 1e9:.2f} GHz sampled, '
                f'{len(self.tx)} TX x {len(self.rx)} RX ({len(set(map(tuple, cells.tolist())))} positions), '
                f'range {self.range_resolution * 100:.1f} cm up to {self.max_range:.1f} m, '
                f'velocity {self.velocity_resolution:.3f} m/s up to +-{self.max_velocity:.1f} m/s, {self.frame_rate_hz:g} Hz')


def list_radars():
    return sorted(p.stem for p in PRESETS.glob('*.yaml'))


def load_radar(name, **changes) -> Radar:
    """A built-in radar by name (see :func:`list_radars`) or a YAML file with the fields of :class:`Radar`."""
    if isinstance(name, Radar):
        return name.moved(**changes)
    path = Path(name)
    if path.suffix not in ('.yaml', '.yml'):
        path = PRESETS / f'{name}.yaml'
    if not path.is_file():
        raise FileNotFoundError(f'no radar "{name}". Built-in: {", ".join(list_radars())}, or the path of a YAML file')
    settings = yaml.safe_load(path.read_text(encoding='utf-8'))
    unknown = set(settings) - set(Radar.__dataclass_fields__)
    if unknown:
        raise ValueError(f'{path}: unknown settings {sorted(unknown)}')
    return Radar(**{'name': path.stem, **settings, **changes})
