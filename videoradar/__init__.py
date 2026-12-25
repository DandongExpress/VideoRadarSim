"""VideoRadarSim: from a moving person to mmWave radar data with pose labels.

    import videoradar as vr

    motion = vr.movement('squat', distance=3)             # or vr.motion_from_video('me.mp4'), vr.Motion.load('motion.npz')
    recording = vr.simulate(motion)                       # ADC samples and poses
    vr.write_dataset('outputs/demo', [motion])            # files that RadarHPE-Toolbox, PULSE, Agile and PPPR read
"""
from videoradar import plot, scene
from videoradar.body import Body, MeshBody
from videoradar.dataset import merge_datasets, write_dataset
from videoradar.library import MOVEMENTS, movement, random_movements
from videoradar.mesh import HumanMesh
from videoradar.motion import Motion
from videoradar.process import micro_doppler, rad_cube, range_angle, range_doppler, remove_static
from videoradar.radar import Radar, list_radars, load_radar
from videoradar.scatter import Reflection
from videoradar.signal import Room, add_noise, echoes, static_echoes, surface_echoes
from videoradar.simulate import Recording, frames, simulate
from videoradar.skeleton import BONES, JOINTS
from videoradar.version import __version__
from videoradar.video import motion_from_video
