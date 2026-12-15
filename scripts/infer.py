#!/usr/bin/env python3
"""Run one calibrated frame; all case paths are relative to its JSON file."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
import torch
from roboiad.runtime import Inspector, full_image_map


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case', required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--cached-references', action='store_true')
    ap.add_argument('--out', default='outputs/inference')
    args = ap.parse_args()
    torch.set_num_threads(2)
    case_path = Path(args.case).resolve()
    case = json.loads(case_path.read_text())
    base = case_path.parent
    inspector = Inspector(case['category'], device=args.device)
    rgb = Image.open(base/case['rgb']).convert('RGB')
    mask = np.asarray(Image.open(base/case['mask']).convert('L'))
    result = inspector.inspect(rgb, mask, case['K'], case['T_camera_reference'],
                               base/'references' if args.cached_references else None)
    destination = Path(args.out)
    destination.mkdir(parents=True, exist_ok=True)
    canonical = result.pop('canonical_map')
    full = full_image_map(canonical, result['crop_box'], result['image_size'])
    np.save(destination/'canonical_map.npy', canonical)
    np.save(destination/'full_image_map.npy', full)
    (destination/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    # Preview is individually normalized; use the .npy data for quantitative work.
    scale = max(float(full.max()), 1e-8)
    Image.fromarray((np.clip(full/scale, 0, 1)*255).astype(np.uint8)).save(destination/'heatmap_preview.png')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
