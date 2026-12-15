#!/usr/bin/env python3
"""Check all fixtures; score parity is a wiring check, not accuracy evaluation."""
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
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--cached-references', action='store_true')
    ap.add_argument('--case', help='Optional single case path')
    ap.add_argument('--out', default='outputs/smoke_results.json')
    args = ap.parse_args()
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[1]
    paths = [Path(args.case).resolve()] if args.case else sorted((root/'examples').glob('*/*/case.json'))
    if not paths:
        raise SystemExit('No test cases found')
    rows = []
    inspector = None
    for path in paths:
        case = json.loads(path.read_text())
        if inspector is None or inspector.category != case['category']:
            if inspector is not None:
                del inspector
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            inspector = Inspector(case['category'], device=args.device)
        base = path.parent
        rgb = Image.open(base/case['rgb']).convert('RGB')
        mask = np.asarray(Image.open(base/case['mask']).convert('L'))
        result = inspector.inspect(rgb, mask, case['K'], case['T_camera_reference'],
                                   base/'references' if args.cached_references else None)
        full = full_image_map(result['canonical_map'], result['crop_box'], result['image_size'])
        assert np.isfinite(full).all() and full.shape == (rgb.height, rgb.width)
        expected_path = base/'expected.json'
        delta = None
        if expected_path.exists():
            expected = json.loads(expected_path.read_text())
            delta = abs(result['image_score']-expected['image_score'])
            if delta > .002:
                raise AssertionError(f'{path}: raw score differs by {delta}; inspect backend and preprocessing')
        row = dict(case=str(path.relative_to(root)), image_score=result['image_score'],
                   delta_from_expected=delta, finite=True, full_map_shape=list(full.shape))
        rows.append(row)
        print(json.dumps(row), flush=True)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(passed=len(rows), results=rows), indent=2)+'\n')


if __name__ == '__main__':
    main()
