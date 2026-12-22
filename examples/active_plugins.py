"""Independent single-file plugins. No SAPIEN, weights or evaluator imports."""
import numpy as np
from roboiad.active import Action, Prediction


class TwoLook:
    def reset(self, context):
        self.online = context.mode == "online"
        self.menu = iter(range(len(context.poses)))

    def act(self, history, remaining):
        observed = [s for s in history if s.observation is not None]
        if len(observed) >= 2:
            return None
        if not observed or not self.online or history[-1].prediction is None:
            return next((Action(i) for i in self.menu), None)
        last = observed[-1]
        pose = last.observation.c2w.copy()
        heat = last.prediction.heatmap
        if heat is None:
            return None
        _, x = np.unravel_index(heat.argmax(), heat.shape)
        # Translate at most 6 mm along the camera's horizontal axis.
        pose[:3, 3] += (2*x/heat.shape[1]-1) * .006 * pose[:3, 0]
        return Action(pose, refine=True)


class Edges:
    def reset(self, context):
        pass

    def predict(self, observation):
        intensity = observation.rgb.mean(axis=2, dtype=np.float32) / 255
        dy, dx = np.gradient(intensity)
        heat = np.hypot(dx, dy)
        return Prediction(float(np.percentile(heat, 99)), heat)
