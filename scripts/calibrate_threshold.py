#!/usr/bin/env python3
"""Estimate a raw-score threshold from held-out NORMAL target-domain scores."""
import argparse
import json
import numpy as np
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--normal-scores', required=True, help='JSON array of held-out normal raw image scores')
    ap.add_argument('--quantile', type=float, default=.99)
    ap.add_argument('--out', default='outputs/threshold.json')
    args = ap.parse_args()
    scores = np.asarray(json.loads(Path(args.normal_scores).read_text()), dtype=float)
    if scores.ndim != 1 or len(scores) < 2 or not np.isfinite(scores).all() or not 0 < args.quantile < 1:
        raise ValueError('Supply at least two finite normal scores and a quantile in (0,1)')
    result = dict(threshold=float(np.quantile(scores, args.quantile)), n_normal=len(scores),
                  quantile=args.quantile, level='image',
                  note='Empirical calibration; not a probability or guaranteed false-positive rate. Calibrate object-level scores separately.')
    output = Path(args.out); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
