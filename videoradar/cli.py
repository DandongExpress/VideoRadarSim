"""Command line: ``videoradar run | demo | radars | simulate | dataset``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from videoradar import __version__
from videoradar.dataset import write_dataset
from videoradar.library import MOVEMENTS, movement, random_movements
from videoradar.motion import Motion
from videoradar.radar import list_radars, load_radar
from videoradar.run import VIDEOS, process_folder
from videoradar.signal import Room
from videoradar.simulate import simulate


def read_motion(args):
    """A built-in movement, a video, or a motion file."""
    if args.input in MOVEMENTS:
        return movement(args.input, args.seconds, distance=args.distance)
    path = Path(args.input)
    if path.suffix.lower() in VIDEOS:
        from videoradar.video import motion_from_video
        motion = motion_from_video(path, args.model, args.seconds, fov_deg=args.fov, height=args.height,
                                   distance=args.start_distance)
        print(f'field of view of the camera: {motion.info["fov_deg"]:.0f} degrees')
        if args.start_distance:
            return motion  # the place is known
    elif path.suffix == '.npz':
        motion = Motion.load(path)
    else:
        raise ValueError(f'"{args.input}" is neither a movement ({", ".join(MOVEMENTS)}) nor a video nor an .npz file')
    return motion if args.keep_place else motion.placed(args.distance)


def run_simulate(args):
    motion = read_motion(args)
    room = Room.random(args.seed, args.distance) if args.room else Room()
    recording = simulate(motion, args.radar, room=room, seed=args.seed, device=args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(recording.radar.summary())
    motion.save(out / 'motion.npz')
    recording.save(out / 'recording.npz')
    print(f'{len(recording)} frames -> {out}/recording.npz')
    from videoradar.plot import animate, overview
    overview(recording, out / 'overview.png')
    print(f'picture -> {out}/overview.png')
    if args.gif:
        animate(recording, out / 'animation.gif')
        print(f'animation -> {out}/animation.gif')


def run_dataset(args):
    motions = random_movements(args.recordings, args.seed, args.seconds, names=args.movements)
    room = 'random' if args.room else Room()
    folder = write_dataset(args.out, motions, args.radar, room=room, seed=args.seed, device=args.device)
    frames = sum(len(m.resampled(load_radar(args.radar).frame_rate_hz)) for m in motions)
    print(f'{len(motions)} recordings, {frames} frames -> {folder}')
    name = 'mmradpose' if (folder / 'spec.npy').exists() else 'xrf55'
    split = 'all' if name == 'mmradpose' else 'train'
    print(f"open it with RadarHPE-Toolbox: radarhpe.create_dataset('{name}', root='{folder}', split='{split}')")


def main(argv=None):
    parser = argparse.ArgumentParser(prog='videoradar', description='From a moving person to mmWave radar data with pose labels.')
    parser.add_argument('--version', action='version', version=__version__)
    commands = parser.add_subparsers(dest='command', required=True)

    def add(name, text):
        p = commands.add_parser(name, help=text, description=text, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        p.add_argument('-r', '--radar', default='ti_iwr6843aop', help='built-in radar or YAML file')
        p.add_argument('--seed', type=int, default=0)
        p.add_argument('--device', help='cuda or cpu; by default the GPU, if there is one')
        return p

    for name, text in (('simulate', 'simulate one movement, video or motion file'), ('demo', 'simulate a person who squats')):
        p = add(name, text)
        if name == 'simulate':
            p.add_argument('input', help=f'{", ".join(MOVEMENTS)}, a video, or a file written by Motion.save')
        else:
            p.set_defaults(input='squat')
        p.add_argument('-o', '--out', default=f'outputs/{name}')
        p.add_argument('--seconds', type=float, default=6.0, help='length; for a video, the part from its beginning')
        p.add_argument('--distance', type=float, default=3.0, help='metres between radar and person')
        p.add_argument('--room', action='store_true', help='add echoes of the floor and the walls of a random room')
        p.add_argument('--gif', action='store_true', help='also write an animation')
        p.add_argument('--keep-place', action='store_true', help='leave the person where the video or the file puts them')
        p.add_argument('--fov', type=float,
                       help='video: horizontal field of view in degrees; if not given, 65 along the longer side of the picture')
        p.add_argument('--start-distance', type=float, metavar='M',
                       help='video: measured metres between camera and person in the first second; replaces --fov and --distance')
        p.add_argument('--height', type=float, help='video: height of the person in metres')
        p.add_argument('--model', help='video: path of the MediaPipe pose model')
        p.set_defaults(run=run_simulate)

    p = add('dataset', 'write a data set of built-in movements for RadarHPE-Toolbox')
    p.add_argument('-o', '--out', default='outputs/dataset')
    p.add_argument('-n', '--recordings', type=int, default=50)
    p.add_argument('--seconds', type=float, default=4.0)
    p.add_argument('--movements', nargs='+', choices=list(MOVEMENTS), help='by default all except stand')
    p.add_argument('--no-room', dest='room', action='store_false', help='empty space instead of random rooms')
    p.set_defaults(run=run_dataset)

    p = commands.add_parser('run', help='find all videos in a folder and simulate each one', description=process_folder.__doc__)
    p.add_argument('folder', nargs='?', default='videos', help='folder with videos and an optional settings.yaml (videos)')
    p.add_argument('-o', '--out', default='outputs', help='folder for the results (outputs)')
    p.add_argument('--again', action='store_true', help='also repeat the finished ones')
    p.set_defaults(run=lambda args: sys.exit(1 if process_folder(args.folder, args.out, args.again) else 0))

    p = commands.add_parser('radars', help='list the built-in radars')
    p.set_defaults(run=lambda args: print('\n'.join(load_radar(n).summary() for n in list_radars())))

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, OSError, ImportError, KeyError) as error:
        sys.exit(f'videoradar: {error.args[0] if isinstance(error, KeyError) else error}')


if __name__ == '__main__':
    main()
