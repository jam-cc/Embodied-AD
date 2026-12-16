"""Build a normal-only capture manifest from the image and foreground shards."""
import argparse
import json
from pathlib import Path

import numpy as np


def prepare(root):
    rows = []
    frames = json.loads((root / 'frames.json').read_text())
    for frame in frames:
        rgb = Path(frame['file_path']+'.png')
        if rgb.parts[:2] != ('train', 'good'):
            continue
        template = frame['instance']
        mask = Path('foreground') / template / rgb.name
        c2w = np.array(frame['transform_matrix'])
        w2c = np.linalg.inv(c2w @ np.diag([1, -1, -1, 1]))
        rows.append(dict(label='normal', rgb=str(rgb), mask=str(mask), template=template,
                         K=frame['camera_K'], T_camera_reference=w2c.tolist()))
    output = root / 'captures.json'
    output.write_text(json.dumps(dict(category=root.name, frames=rows), indent=2))
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('category_directory', type=Path)
    prepare(parser.parse_args().category_directory.resolve())
