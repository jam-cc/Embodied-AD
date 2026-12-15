"""Known-pose inference; no robot motion or image-based pose search is performed."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from .geometry import composite, validate_intrinsics, validate_pose, shared_crop, restore_crop_map
from .model import RefCondDinomaly, _tf, CROP
from .metrics import cal_anomaly_maps, get_gaussian_kernel

DEFAULT_ROOT = Path(__file__).resolve().parents[1]


def calibration_digest(K, pose, size):
    value = dict(K=np.asarray(K).tolist(), T_camera_reference=np.asarray(pose).tolist(), size=list(size))
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class Inspector:
    def __init__(self, category, root=DEFAULT_ROOT, device='cuda:0', checkpoint=None):
        self.root = Path(root).resolve()
        self.category = category
        self.device = torch.device(device)
        self.directory = self.root/'models'/category
        if not self.directory.is_dir():
            raise ValueError(f'No model bank for category {category!r}')
        self.model = RefCondDinomaly(self.device, self.root/'weights/dinov2_vitb14_reg4_pretrain.pth')
        state = torch.load(checkpoint or self.directory/'detector.pt', map_location='cpu', weights_only=True)
        for name in ['bottleneck', 'ref_proj', 'decoder']:
            getattr(self.model, name).load_state_dict(state[name], strict=True)
        self.model.eval()
        self.gauss = get_gaussian_kernel(5, 4).to(self.device)
        self.templates = None

    def _load_templates(self):
        if self.device.type != 'cuda':
            raise ValueError('Live GS rendering requires CUDA; CPU smoke tests use --cached-references')
        templates = []
        for t in range(4):
            directory = self.directory/'templates'/f'template{t}'
            meta = json.loads((directory/'initialization.json').read_text())
            if meta.get('initialization') != 'visual_hull':
                raise ValueError(f'Template {t} is not marked as hull initialized')
            state = torch.load(directory/'gs.pt', map_location=self.device, weights_only=True)
            templates.append(state)
        self.templates = templates

    @torch.no_grad()
    def render_references(self, K, T_camera_reference, size):
        from gsplat import rasterization
        K = validate_intrinsics(K)
        pose = validate_pose(T_camera_reference)
        if self.templates is None:
            self._load_templates()
        width, height = size
        k = torch.as_tensor(K, dtype=torch.float32, device=self.device)
        w2c = torch.as_tensor(pose, dtype=torch.float32, device=self.device)
        result = []
        for p in self.templates:
            degree = int(round(p['colors'].shape[1]**.5))-1
            rgb, _, _ = rasterization(p['means'], F.normalize(p['quats'], dim=-1), torch.exp(p['scales']),
                torch.sigmoid(p['opacities']), p['colors'], w2c[None], k[None], width, height,
                render_mode='RGB', packed=False, sh_degree=degree,
                backgrounds=torch.ones((1, 3), device=self.device))
            result.append(Image.fromarray((rgb[0].clamp(0, 1).cpu().numpy()*255).astype(np.uint8)))
        return result

    @torch.inference_mode()
    def inspect(self, rgb, foreground_mask, K, T_camera_reference, cached_references=None):
        K = validate_intrinsics(K)
        pose = validate_pose(T_camera_reference)
        query = composite(rgb, foreground_mask)
        start = time.perf_counter()
        if cached_references is None:
            references = self.render_references(K, pose, query.size)
        else:
            directory = Path(cached_references)
            meta = json.loads((directory/'calibration.json').read_text())
            if meta['digest'] != calibration_digest(K, pose, query.size) or meta['category'] != self.category:
                raise ValueError('Cached references do not match this image calibration/category')
            references = [Image.open(directory/f'template{t}.png').convert('RGB') for t in range(4)]
        query_crop, ref_crops, box = shared_crop(query, references)
        tensor = _tf(query_crop)[None].to(self.device)
        maps = []
        for reference in ref_crops:
            en, de, _ = self.model(tensor, ref_img=_tf(reference)[None].to(self.device), corrupt=None)
            maps.append(self.gauss(cal_anomaly_maps(en, de, CROP)[0])[0, 0].cpu().numpy())
        anomaly = np.minimum.reduce(maps)
        flat = anomaly.ravel()
        n = max(1, int(len(flat)*.01))
        score = float(np.partition(flat, len(flat)-n)[-n:].mean())
        return dict(category=self.category, image_score=score, score_type='raw_anomaly_score_not_probability',
                    crop_box=list(map(float, box)), canonical_map=anomaly,
                    image_size=list(query.size), latency_s=time.perf_counter()-start)


def full_image_map(canonical_map, crop_box, image_size):
    """Undo the 448 resize / 392 center crop and reference-union crop."""
    import cv2
    data = cv2.resize(np.pad(canonical_map, 28), (490, 490))
    return restore_crop_map(data, crop_box, image_size)


def object_score(image_scores):
    values = np.asarray(image_scores, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Supply at least one finite acquired-view score')
    n = min(3, len(values))
    return float(np.partition(values, len(values)-n)[-n:].mean())
