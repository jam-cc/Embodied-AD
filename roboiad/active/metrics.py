"""Evaluation only. Selection never uses mask visibility or the verified object score."""
from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def pixel_metrics(maps, masks, objects, scores, refinement):
    """One category, defective objects only, including frames with empty masks."""
    n = len(objects)
    if not (len(maps) == len(masks) == len(scores) == len(refinement) == n):
        raise ValueError("Unpaired localization results")
    groups = defaultdict(list)
    for i, key in enumerate(objects):
        groups[key].append(i)
    z = np.asarray(scores, dtype=float)
    selected = np.zeros(n, bool)
    for ids in groups.values():
        # Missing calibration ranks last. Break ties by acquisition order, as in Table S11.
        selected[ids[np.argmax(np.where(np.isfinite(z[ids]), z[ids], -np.inf))]] = True
    pred = np.asarray(maps, dtype=np.float32)
    gt = np.asarray(masks, dtype=bool)
    if n and (pred.shape != gt.shape or pred.ndim != 3 or not np.isfinite(pred).all()):
        raise ValueError("Expected finite N x H x W predictions matching the masks")
    visible = gt.any(axis=(1, 2)) if n else np.zeros(0, bool)
    diagnostic = visible & np.asarray(refinement, dtype=bool)

    def ap(use):
        if not np.any(use) or not gt[use].any():
            return None
        return float(average_precision_score(gt[use].ravel(), pred[use].ravel()))

    return dict(pix_ap_top1=ap(selected), pix_ap_pooled=ap(np.ones(n, bool)),
                pix_ap_refine_visible=ap(diagnostic), n_pixel_objects=len(groups),
                n_pixel_views=n, n_refineviews_gtvis=int(diagnostic.sum()),
                n_top1_visible=int((visible & selected).sum()),
                n_unranked_objects=sum(not np.isfinite(z[ids]).any() for ids in groups.values()))


def paper_pair(canonical, mask, box):
    """Historical shared-box protocol, downsample predictions and GT on the same field."""
    import cv2
    from PIL import Image
    from ..geometry import crop_rect

    if canonical.shape != (392, 392):
        raise ValueError("Expected a 392 x 392 shared-box prediction")
    gt = crop_rect(Image.fromarray(mask).convert("RGB"), *box, bg=(0, 0, 0))
    gt = gt.resize((448, 448), Image.Resampling.BILINEAR).crop((28, 28, 420, 420))
    return (cv2.resize(canonical, (56, 56)).astype(np.float16),
            cv2.resize(np.asarray(gt.convert("L")), (56, 56)) > 40)


class Localization:
    """Keep paired observations until all post-acquisition calibrations are available."""
    def __init__(self, space):
        self.space = space
        self.rows = []

    def add(self, object_id, view, pair):
        self.rows.append((object_id, view, pair))

    def finish(self, rank="z", archive=None):
        groups, pred, gt, scores, refine = [], [], [], [], []
        for obj, view, (p, g) in self.rows:
            groups.append(obj)
            scores.append(view.get(rank))
            refine.append(view.get("refine", False))
            pred.append(p)
            gt.append(g)
        if archive is not None:
            np.savez_compressed(archive, maps=pred, masks=gt, objects=groups, rank=rank,
                                scores=np.asarray(scores, dtype=float), refinement=refine,
                                space=self.space)
        return dict(pixel_space=self.space, pixel_rank=rank,
                    **pixel_metrics(pred, gt, groups, scores, refine))


def object_metrics(labels, scores):
    y, s = np.asarray(labels), np.asarray(scores, dtype=float)
    valid = np.isfinite(s)
    auc = float(roc_auc_score(y[valid], s[valid])) if len(np.unique(y[valid])) == 2 else None
    return dict(object_auroc=auc, n_scored=int(valid.sum()), n_unscored=int((~valid).sum()))


def macro(categories):
    """Never merge categories' score distributions. Disclose missing denominators."""
    if not categories or len({(r['pixel_space'], r['pixel_rank']) for r in categories}) != 1:
        raise ValueError("Need categories evaluated in the same pixel space and ranking")
    result = {"n_categories": len(categories), "n_empty": sum(r.get("n_empty", 0) for r in categories)}
    for key in ("object_auroc", "pix_ap_top1", "pix_ap_pooled", "pix_ap_refine_visible",
                "mean_views", "mean_attempts"):
        valid = [row[key] for row in categories if row.get(key) is not None]
        result[key] = float(np.mean(valid)) if valid else None
        result["n_" + key] = len(valid)
    costs = [row["mean_cost"] for row in categories if isinstance(row.get("mean_cost"), dict)]
    if costs:
        result["mean_cost"] = {k: float(np.mean([c[k] for c in costs])) for k in costs[0]}
        result["n_mean_cost"] = len(costs)
    else:
        result["mean_cost"] = None
        result["n_mean_cost"] = 0
    return result


class ReferenceCrop:
    """Evaluator-side projection of arbitrary full-frame maps into the shared reference box.

    Loads only the four category 3DGS templates (without duplicating the DINOv2/Dinomaly2
    detector weights) and aligns references to the achieved camera pose.
    """
    def __init__(self, category, model_root, device="cuda:0"):
        from pathlib import Path
        import torch
        import torch.nn.functional as F
        try:
            from gsplat import rasterization
        except ImportError as exc:
            raise RuntimeError("--shared-box requires gsplat and CUDA to render category 3DGS references") from exc
        dev = torch.device(device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("--shared-box requires a CUDA GPU to render category 3DGS references")
        self.device = dev
        self._F = F
        self._rasterization = rasterization
        directory = Path(model_root).resolve() / "models" / category / "templates"
        self.templates = [
            torch.load(directory / f"template{t}" / "gs.pt", map_location=dev, weights_only=True)
            for t in range(4)
        ]

    def _render_references(self, K, w2c, size):
        import torch
        from PIL import Image
        from ..geometry import validate_intrinsics, validate_pose
        K = validate_intrinsics(K)
        pose = validate_pose(w2c)
        width, height = size
        k = torch.as_tensor(K, dtype=torch.float32, device=self.device)
        w2c_t = torch.as_tensor(pose, dtype=torch.float32, device=self.device)
        out = []
        with torch.no_grad():
            for p in self.templates:
                degree = int(round(p["colors"].shape[1] ** 0.5)) - 1
                rgb, _, _ = self._rasterization(
                    p["means"], self._F.normalize(p["quats"], dim=-1), torch.exp(p["scales"]),
                    torch.sigmoid(p["opacities"]), p["colors"], w2c_t[None], k[None], width, height,
                    render_mode="RGB", packed=False, sh_degree=degree,
                    backgrounds=torch.ones((1, 3), device=self.device),
                )
                out.append(Image.fromarray((rgb[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)))
        return out

    def __call__(self, observation, heatmap, mask):
        from PIL import Image
        from ..geometry import shared_crop
        frame = Image.fromarray(observation.rgb)
        w2c = np.linalg.inv(observation.c2w @ np.diag([1., -1., -1., 1.]))
        refs = self._render_references(observation.K.copy(), w2c, frame.size)
        fill = float(np.min(heatmap))
        try:
            _, _, box = shared_crop(frame, refs)
        except ValueError:
            # Valid free-space/joint views may look away from the object so references project out of frame.
            return np.full((56, 56), fill, dtype=np.float16), np.zeros((56, 56), dtype=bool)
        x, y, side = box
        W, H = frame.size
        x0, y0, x1, y1 = int(x - side / 2), int(y - side / 2), int(x + side / 2), int(y + side / 2)
        field = Image.new("F", (int(side) + 2, int(side) + 2), fill)
        sx, sy, ex, ey = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if ex > sx and ey > sy:
            field.paste(Image.fromarray(np.asarray(heatmap, dtype=np.float32)).crop((sx, sy, ex, ey)),
                        (sx - x0, sy - y0))
        resized = field.resize((490, 490)).resize((448, 448), Image.Resampling.BILINEAR)
        return paper_pair(np.asarray(resized.crop((28, 28, 420, 420))), mask, box)
