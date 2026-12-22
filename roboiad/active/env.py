"""One bounded episode. The evaluator owns the backend and the current label."""
from dataclasses import replace
from time import perf_counter

import numpy as np

from .api import Action, Budget, Observation, Prediction, Step
from ..geometry import validate_pose

COSTS = ("distance_m", "rotation_rad", "joint_rad", "time_s")


def frozen(x):
    # A read-only copy, independent even when the source is a simulator buffer.
    a = np.ascontiguousarray(x)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def consume(budget, cost):
    remaining = {}
    for k in COSTS:
        x, left = cost[k], getattr(budget, k)
        if not np.isfinite(x) or x < 0 or (left is not None and x > left):
            raise RuntimeError("Backend returned invalid motion cost: " + k)
        remaining[k] = None if left is None else left - x
    return replace(budget, views=budget.views - 1, **remaining)


def predict(detector, frame):
    p = detector.predict(frame)
    if not isinstance(p, Prediction) or not np.isfinite(float(p.score)):
        raise ValueError("Detector must return Prediction with a finite scalar score")
    if p.z is not None and not np.isfinite(float(p.z)):
        raise ValueError("Invalid calibrated score")
    heat = None
    if p.heatmap is not None:
        heat = np.asarray(p.heatmap, dtype=np.float32)
        if heat.shape != frame.rgb.shape[:2] or not np.isfinite(heat).all():
            raise ValueError("Predicted map must be finite and match RGB height and width")
    return Prediction(float(p.score), None if heat is None else frozen(heat),
                      None if p.z is None else float(p.z))


class ActiveEnv:
    """Trusted evaluator API. Never pass the environment itself to a plugin."""
    def __init__(self, backend, detector, budget=Budget()):
        self.backend = backend
        self.detector = detector
        self.budget = budget
        self.done = "not_reset"

    def reset(self, trial, seed=0):
        self.done = "not_reset"
        self.history, self.trace = [], []
        self.remaining = self.budget
        self.context = self.backend.reset(trial, seed)
        self.detector.reset(self.context)
        self.done = None
        self._check_limit()
        return self.context

    def _check_limit(self):
        if not self.remaining.views:
            self.done = "view_limit"
        elif not self.remaining.attempts:
            self.done = "attempt_limit"
        elif self.remaining.time_s is not None and self.remaining.time_s < self.backend.min_time:
            self.done = "time_limit"

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode ended or not reset")
        if action is None:
            self.backend.invalidate()
            self.done = "policy_stop"
            return None
        if not isinstance(action, Action) or type(action.refine) is not bool:
            raise TypeError("Expected Action or None")
        self.remaining = replace(self.remaining, attempts=self.remaining.attempts-1)
        self.backend.invalidate()
        target = action.target
        index = None
        try:
            if isinstance(target, (int, np.integer)) and not isinstance(target, bool):
                if not 0 <= target < len(self.context.poses):
                    raise ValueError("Invalid index")
                index = int(target)
                pose = self.context.poses[index]
            else:
                if self.context.mode == "online" and np.shape(target) == (7,):
                    pose = frozen(np.asarray(target, dtype=float))
                    if not np.isfinite(pose).all():
                        raise ValueError("Invalid joint position")
                else:
                    pose = frozen(validate_pose(target))
                action = replace(action, target=pose)
        except (ValueError, TypeError, OverflowError):
            pose = None
        start = perf_counter()
        if pose is None:
            frame, info = None, {"status": "invalid_action"}
        else:
            frame, info = self.backend.acquire(index, pose, self.remaining)
        record = dict(info, requested=info.get("requested", None if pose is None else pose.tolist()), index=index,
                      refine=action.refine, acquisition_s=perf_counter()-start)
        if pose is not None and pose.shape == (7,):
            record["requested_joints"] = pose.tolist()
            record["requested"] = info.get("requested")
        pred = None
        if frame is not None:
            self.remaining = consume(self.remaining, info["cost"])
            start = perf_counter()
            pred = predict(self.detector, frame)
            record.update(executed=frame.c2w.tolist(), s_raw=pred.score, z=pred.z,
                          inference_s=perf_counter()-start)
        step = Step(info["status"], frame, pred, self.remaining, action)
        self.trace.append(record)
        self.history.append(step)
        self._check_limit()
        return step


class Online:
    """Bridge to the checked SAPIEN renderer. All scene calls stay on this thread."""
    def __init__(self, cell, context, joint_step_rad=0.04):
        from sapien_motion import MotionLimits, angle
        self.cell, self.context = cell, context
        self.limits = MotionLimits(joint_step_rad=joint_step_rad)
        self._angle = angle
        self.min_time = self.limits.capture_s + self.limits.inference_s
        self.seen_poses = []
        self.seen_joints = []

    def reset(self, trial, seed):
        inst, defective = trial
        if defective:
            self.cell.load_instance(self.context.category, inst.rstrip("0123456789"), inst)
        else:
            self.cell.load_normal(self.context.category, inst)
        self.cell.reset_arm()
        self.seen_poses = []
        self.seen_joints = []
        self.invalidate()
        return replace(self.context, seed=seed,
                       initial_joints=frozen(self.cell.robot.get_qpos()[:7]),
                       joint_limits=frozen(self.cell.robot.get_qlimits()[:7]))

    def invalidate(self):
        self.truth = None
        self.cell.invalidate_observation()

    def _is_repeated(self, pose):
        if pose.shape == (7,):
            return any(float(np.max(np.abs(pose - prev))) < 1e-4 for prev in self.seen_joints)
        return any(float(np.linalg.norm(pose[:3, 3] - prev[:3, 3])) < 1e-4
                   and self._angle(pose, prev) < 1e-3 for prev in self.seen_poses)

    def acquire(self, index, pose, remaining):
        if self._is_repeated(pose):
            return None, {"status": "repeated_view"}
        limits = replace(self.limits, **{k: getattr(remaining, k) for k in COSTS})
        render = self.cell.render_joints if pose.shape == (7,) else self.cell.render_at
        rgb, ok, truth = render(pose, limits=limits, return_mask=True)
        receipt = self.cell.last_motion.copy()
        if not ok:
            return None, receipt
        self.truth = truth.copy()
        achieved = frozen(self.cell.last_pose)
        joints = frozen(receipt["q_end"][:7])
        self.seen_poses.append(achieved)
        self.seen_joints.append(joints)
        mask = frozen(self.cell.object_mask()) if self.context.silhouette else None
        receipt["pose_error"] = list(self.cell.last_pose_err)
        return Observation(frozen(rgb), self.context.K, achieved,
                           frozen(receipt["requested"]), mask, joints), receipt


class Recorded:
    """Discrete replay. Only open a selected frame. No physical path inferred."""
    min_time = 0.0

    def __init__(self, root, rows, context):
        self.root, self.context = root, context
        self.frames = {(r['instance'], r['view']): r for r in rows if r['asset_type'] != 'template'}

    def reset(self, trial, seed):
        self.trial = trial
        self.seen = set()
        self.invalidate()
        return replace(self.context, seed=seed)

    def invalidate(self):
        self.truth = None

    def acquire(self, index, pose, remaining):
        from pathlib import Path
        from PIL import Image
        if index is None or index in self.seen:
            return None, {"status": "menu_only" if index is None else "repeated_view"}
        self.seen.add(index)
        inst, defective = self.trial
        row = self.frames[inst, index]
        path = Path(row["file_path"] + ".png")
        rgb = np.asarray(Image.open(self.root/path).convert("RGB"))
        mask = self.root/"ground_truth"/Path(*path.parts[1:])
        self.truth = np.asarray(Image.open(mask).convert("L")) if defective else np.zeros(rgb.shape[:2], np.uint8)
        return (Observation(frozen(rgb), frozen(row["camera_K"]), frozen(row["transform_matrix"]), pose, None),
                dict(status="ok", path_checked=False, cost=dict.fromkeys(COSTS, 0.0)))
