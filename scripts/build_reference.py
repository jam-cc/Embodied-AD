#!/usr/bin/env python3
"""Build a hull-initialized GS reference from calibrated normal captures."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from roboiad.dataset import read_dataset, image_for
from roboiad.hull import visual_hull, save_ply


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--template', required=True, choices=[f'template{t}' for t in range(4)])
    ap.add_argument('--models', default='models')
    ap.add_argument('--iters', type=int, default=30000)
    ap.add_argument('--sh-degree', type=int, default=3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--hull-only', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(2); torch.manual_seed(args.seed); np.random.seed(args.seed)
    category, frames = read_dataset(args.dataset)
    frames = [f for f in frames if f['template'] == args.template]
    if len(frames) < 3:
        raise ValueError('At least three calibrated views per template are required; capture broad coverage for useful models')
    destination = Path(args.models).resolve()/category/'templates'/args.template
    if (destination/'gs.pt').exists():
        raise ValueError('Output GS already exists; use a separate models directory to preserve it')
    destination.mkdir(parents=True, exist_ok=True)
    prepared = destination/'capture_images'; prepared.mkdir(exist_ok=True)
    cams = []; views = []
    for i, frame in enumerate(frames):
        image = image_for(frame)
        path = prepared/f'{i:03d}.png'; image.save(path)
        pose = frame['T_camera_reference']
        cams.append(dict(p=str(path), mask=frame['mask'], w2c=pose, K=frame['K']))
        views.append(dict(path=str(path), w2c=torch.tensor(pose, dtype=torch.float32), K=frame['K']))
    points, colors = visual_hull(cams)
    if len(points) > 30000:
        idx = np.random.RandomState(args.seed).choice(len(points), 30000, replace=False)
        points, colors = points[idx], colors[idx]
    cloud = destination/'hull_init.ply'; save_ply(str(cloud), points, colors)
    meta = dict(initialization='visual_hull', n_initial_points=len(points), n_views=len(frames),
                n1=64, n2=128, hit_frac=.92, min_visible_fraction=.8, seed=args.seed,
                sh_degree=args.sh_degree, sh_reg=.03, cap_max=35000, mcmc=True,
                iters=args.iters, status='hull_only' if args.hull_only else 'building')
    (destination/'initialization.json').write_text(json.dumps(meta, indent=2)+'\n')
    if not args.hull_only:
        if not torch.cuda.is_available():
            raise ValueError('CUDA is required for GS optimization; use --hull-only for CPU geometry checks')
        import roboiad.reconstruction as reconstruction
        reconstruction.load_views = lambda *unused: views
        reconstruction.build('', args.template, iters=args.iters, init_ply=str(cloud),
            out_root=str(destination.parent), white_bg=True, mcmc=True, cap_max=35000,
            sh_degree=args.sh_degree, sh_reg=.03)
        meta['status'] = 'complete'
        (destination/'initialization.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(destination)


if __name__ == '__main__':
    main()
