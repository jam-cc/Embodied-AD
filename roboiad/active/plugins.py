"""Reference adapters. The RGB baseline tests the interface, not paper performance."""
import numpy as np

from .api import Action, Prediction


class Fixed:
    def reset(self, context):
        self.menu = iter(range(len(context.poses)))

    def act(self, history, remaining):
        return next((Action(i) for i in self.menu), None)


class Adaptive(Fixed):
    """Check the strongest successful observation once after coverage."""
    def reset(self, context):
        super().reset(context)
        self.context = context
        self.cover = None
        self.checked = False

    def act(self, history, remaining):
        if self.cover is None:
            self.cover = min(len(self.context.poses)-1, max(1, remaining.views-1))
        good = [s for s in history if s.prediction is not None]
        if len(good) < self.cover:
            return super().act(history, remaining)
        if self.checked:
            return None
        self.checked = True
        best = max(good, key=lambda s: s.prediction.score)
        frame = best.observation
        if self.context.mode == "recorded":
            unused = set(range(len(self.context.poses))) - {s.action.target for s in history}
            if not unused:
                return None
            return Action(min(sorted(unused), key=lambda i: np.linalg.norm(
                self.context.poses[i][:3, 3] - frame.c2w[:3, 3])), refine=True)
        pose = frame.c2w.copy()
        heat = best.prediction.heatmap
        sign = 1
        if heat is not None:
            _, x = np.unravel_index(heat.argmax(), heat.shape)
            sign = 1 if x >= frame.K[0, 2] else -1
        pose[:3, 3] += sign * 0.006 * pose[:3, 0]
        return Action(pose, refine=True)


class Contrast:
    def reset(self, context):
        pass

    def predict(self, observation):
        from scipy.ndimage import gaussian_filter
        gray = observation.rgb.astype(np.float32).mean(axis=2) / 255
        heat = np.abs(gray - gaussian_filter(gray, 4))
        return Prediction(float(np.percentile(heat, 99)), heat)


class InspectorDetector:
    def __init__(self, model_root):
        self.root = model_root
        self.model = None

    def reset(self, context):
        from ..runtime import Inspector
        if not context.silhouette:
            raise ValueError("Inspector requires online mode with --silhouette")
        if self.model is None or self.model.category != context.category:
            self.model = Inspector(context.category, root=self.root)

    def predict(self, observation):
        from ..runtime import full_image_map
        if observation.silhouette is None or not np.any(observation.silhouette > 0):
            return Prediction(0.0, np.zeros(observation.rgb.shape[:2], dtype=np.float32))
        transform = np.linalg.inv(observation.c2w @ np.diag([1., -1., -1., 1.]))
        try:
            out = self.model.inspect(observation.rgb, observation.silhouette, observation.K.copy(), transform)
        except ValueError:
            return Prediction(0.0, np.zeros(observation.rgb.shape[:2], dtype=np.float32))
        heat = full_image_map(out["canonical_map"], out["crop_box"], out["image_size"])
        return Prediction(out["image_score"], heat)


class Coverage:
    """Replay a normal-template coverage plan, then verify around the best view.

    Uses training coordinates. No access to per-instance jitter or test identities.
    """
    def __init__(self, path, rank):
        import json
        from pathlib import Path
        if not path:
            raise ValueError("Pass a training plan exported by free_explore.py via --plan")
        self.plan = json.loads(Path(path).read_text())
        self.rank = rank

    def reset(self, context):
        if context.category != self.plan["category"] or context.mode != "online":
            raise ValueError("Coverage plan requires the matching online category")
        self.coverage = iter(self.plan["poses"])
        self.side = 1
        self.offsets = iter(self.plan["offsets"])

    def act(self, history, remaining):
        from .poses import refine_pose
        pose = next(self.coverage, None)
        if pose is not None:
            return Action(np.array(pose))
        covered = [s for s in history if s.prediction and not s.action.refine]
        if not covered:
            return None
        if history[-1].action.refine and history[-1].prediction is not None:
            self.side -= 2
            self.offsets = iter(self.plan["offsets"])
        best = max(covered, key=lambda s: s.prediction.z if self.rank == "z" else s.prediction.score)
        while self.side >= -1:
            angle = next(self.offsets, None)
            if angle is not None:
                return Action(refine_pose(best.observation.requested[:3, 3],
                                          np.asarray(self.plan["center"]), self.side * angle), True)
            self.side -= 2
            self.offsets = iter(self.plan["offsets"])
        return None
