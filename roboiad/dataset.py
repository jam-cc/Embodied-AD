"""Portable calibrated-normal capture manifest, with no fixed dataset paths."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .geometry import composite, validate_intrinsics, validate_pose


def read_dataset(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    frames = []
    for row in data['frames']:
        if row.get('label', 'normal') != 'normal':
            raise ValueError('Training/reference captures must be explicitly normal')
        frame = dict(row)
        frame['rgb'] = str((path.parent/row['rgb']).resolve())
        frame['mask'] = str((path.parent/row['mask']).resolve())
        frame['K'] = validate_intrinsics(row['K'])
        frame['T_camera_reference'] = validate_pose(row['T_camera_reference'])
        template = str(row['template'])
        if template not in ['template0', 'template1', 'template2', 'template3']:
            raise ValueError('template must be template0 ... template3')
        frame['template'] = template
        frames.append(frame)
    if not frames:
        raise ValueError('Capture manifest contains no normal frames')
    return data['category'], frames


def image_for(frame):
    rgb = Image.open(frame['rgb']).convert('RGB')
    mask = np.asarray(Image.open(frame['mask']).convert('L'))
    return composite(rgb, mask)
