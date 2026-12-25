"""The 26 joints used throughout: the skeleton of mmRadPose, PULSE, Agile, PPPR and RadarHPE-Toolbox."""
JOINTS = (
    'hips',
    'right hip', 'right knee', 'right ankle', 'right toes', 'right toe tip',
    'left hip', 'left knee', 'left ankle', 'left toes', 'left toe tip',
    'spine', 'chest',
    'right collar', 'right shoulder', 'right elbow', 'right wrist', 'right hand tip',
    'left collar', 'left shoulder', 'left elbow', 'left wrist', 'left hand tip',
    'neck', 'head', 'head top',
)
BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5),
    (0, 6), (6, 7), (7, 8), (8, 9), (9, 10),
    (0, 11), (11, 12), (12, 23), (23, 24), (24, 25),
    (23, 13), (13, 14), (14, 15), (15, 16), (16, 17),
    (23, 18), (18, 19), (19, 20), (20, 21), (21, 22),
)
INDEX = {name: i for i, name in enumerate(JOINTS)}
SMALL = 0.02  # metres; bones that are missing in a source are at least this long
