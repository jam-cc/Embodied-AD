#!/usr/bin/env python3
"""Normal-only, known-pose detector adaptation for a new real category.

This is a target-domain development utility, not the historical benchmark trainer.
It precomputes frozen features on CPU, then trains the conditioned decoder.
"""
import argparse
import json
from pathlib import Path
import random
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from roboiad.model import RefCondDinomaly, _tf, feature_erase
from roboiad.runtime import Inspector
from roboiad.geometry import shared_crop
from roboiad.dataset import read_dataset, image_for
from roboiad.metrics import global_cosine_hm_percent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--models', default='models')
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--initial-checkpoint')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(2); torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    if not torch.cuda.is_available():
        raise ValueError('Detector adaptation requires CUDA')
    root = Path(__file__).resolve().parents[1]
    category, frames = read_dataset(args.dataset)
    if set(f['template'] for f in frames) != {f'template{t}' for t in range(4)}:
        raise ValueError('Capture four normal physical instances (template0 ... template3) for this training recipe')
    destination = Path(args.models).resolve()/category
    output = destination/'detector.pt'
    if output.exists():
        raise ValueError('Detector already exists; train into a separate models directory')
    model = RefCondDinomaly('cuda:0', root/'weights/dinov2_vitb14_reg4_pretrain.pth')
    if args.initial_checkpoint:
        weights = torch.load(args.initial_checkpoint, map_location='cpu', weights_only=True)
        for name in ['bottleneck', 'ref_proj', 'decoder']:
            getattr(model, name).load_state_dict(weights[name])
    renderer = Inspector.__new__(Inspector)
    renderer.directory = destination; renderer.device = torch.device('cuda:0'); renderer.templates = None
    cache = []
    model.eval()
    with torch.no_grad():
        for frame in frames:
            image = image_for(frame)
            refs = renderer.render_references(frame['K'], frame['T_camera_reference'], image.size)
            query, refs, _ = shared_crop(image, refs)
            current = int(frame['template'][-1])
            reference = refs[random.choice([t for t in range(4) if t != current])]
            query_en = [x.detach().cpu() for x in model.enc_layers(_tf(query)[None].cuda())]
            ref_en = [x.detach().cpu() for x in model.enc_layers(_tf(reference)[None].cuda())]
            cache.append((query_en, ref_en))
            print(f'Cached normal capture {len(cache)}/{len(frames)}', flush=True)
    model.train(); model.enc.eval()
    params = [p for module in [model.bottleneck, model.ref_proj, model.decoder] for p in module.parameters()]
    optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    for step in range(args.steps):
        query, ref = random.choice(cache)
        ref = None if random.random() < .2 else [x.cuda() for x in ref]
        corrupt = lambda en, side: feature_erase(en, model.nreg, side, p_erase=.9,
                           frac=random.uniform(.2, .5), bg_mode='border')
        en, de = model.decode([x.cuda() for x in query], ref_en=ref, corrupt=corrupt)
        loss = global_cosine_hm_percent(en, de, p=.9, factor=.1)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        if step % 100 == 0:
            print(f'{step}/{args.steps} loss={loss.item():.6f}', flush=True)
    torch.save({name:getattr(model,name).state_dict() for name in ['bottleneck','ref_proj','decoder']}, output)
    (destination/'provenance.json').write_text(json.dumps(dict(category=category, initialization='visual_hull',
        domain='user-supplied normal captures', steps=args.steps, seed=args.seed,
        n_normal_captures=len(cache), threshold='not calibrated'), indent=2)+'\n')
    print(output)


if __name__ == '__main__':
    main()
