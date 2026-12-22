"""CPU regression tests for episode accounting, plugin isolation and localization."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from roboiad.active import Action, ActiveEnv, Budget, Context, Observation, Prediction
from roboiad.active.benchmark import evaluate
from roboiad.active.cache import fingerprint, load_cache
from roboiad.active.env import COSTS, consume, frozen
from roboiad.active.metrics import Localization, macro, object_metrics, paper_pair, pixel_metrics
from roboiad.active.plugins import Fixed
from roboiad.readout import active_readout


class MemoryBackend:
    min_time = 0.4

    def reset(self, trial, seed):
        self.context = Context("sample", seed, frozen(np.eye(3)), (frozen(np.eye(4)),)*3,
                               "recorded", False)
        self.truth = None
        return self.context

    def invalidate(self):
        self.truth = None

    def acquire(self, index, pose, remaining):
        if index == 1:
            return None, {"status": "collision"}
        self.truth = np.full((16, 24), 255, np.uint8)
        frame = Observation(frozen(np.zeros((16, 24, 3), np.uint8)), self.context.K, pose, pose, None)
        return frame, {"status": "ok", "cost": dict.fromkeys(COSTS, 0.5)}


class ScoreOnly:
    def reset(self, context):
        self.calls = 0
        self.context = context

    def predict(self, observation):
        self.calls += 1
        self.frame = observation
        return Prediction(0.5)


class EpisodeTests(unittest.TestCase):
    def episode(self, budget):
        env = ActiveEnv(MemoryBackend(), ScoreOnly(), budget)
        env.reset(("SECRET", True))
        return env

    def test_failure_charges_attempt_not_motion_and_invalidates_gt(self):
        env = self.episode(Budget(2, 2, distance_m=1))
        env.step(Action(0))
        last = env.step(Action(1))
        self.assertEqual(last.status, "collision")
        self.assertIsNone(last.observation)
        self.assertIsNone(env.backend.truth)
        self.assertEqual(env.remaining, Budget(1, 0, distance_m=.5))
        self.assertEqual(env.detector.calls, 1)
        self.assertEqual(env.done, "attempt_limit")
        with self.assertRaises(RuntimeError):
            env.step(Action(0))

    def test_plugin_inputs_and_reset(self):
        env = self.episode(Budget(1, 2))
        result = env.step(Action(0))
        self.assertEqual(env.done, "view_limit")
        self.assertNotIn("SECRET", repr((result, env.detector.context)))
        self.assertEqual(set(vars(env.detector.frame)), {"rgb", "K", "c2w", "requested", "silhouette", "joints"})
        self.assertIsNone(env.detector.frame.silhouette)
        with self.assertRaises(ValueError):
            result.observation.rgb.setflags(write=True)
        env.reset(("other", False))
        self.assertFalse(env.history)
        self.assertEqual(env.detector.calls, 0)
        self.assertEqual(env.remaining.views, 1)
        self.assertIsNone(env.step(None))
        self.assertEqual(env.done, "policy_stop")
        self.assertEqual(env.remaining.attempts, 2)

    def test_invalid_requests_bounded(self):
        env = self.episode(Budget(3, 4))
        for pose in [-1, 3, np.eye(4)*np.nan, np.diag([-1, 1, 1, 1])]:
            self.assertEqual(env.step(Action(pose)).status, "invalid_action")
        self.assertEqual(env.done, "attempt_limit")
        self.assertEqual(env.remaining.views, 3)
        self.assertEqual(env.detector.calls, 0)
        json.dumps(env.trace, allow_nan=False)

    def test_motion_limits(self):
        for name in COSTS:
            with self.assertRaises(ValueError):
                Budget(**{name: np.nan})
            with self.assertRaises(RuntimeError):
                consume(Budget(**{name: 0.1}), dict.fromkeys(COSTS, 0.2))
        self.assertEqual(self.episode(Budget(time_s=0.1)).done, "time_limit")
        self.assertEqual(self.episode(Budget(0, 0)).done, "view_limit")

    def test_bad_predictions(self):
        for bad in [Prediction(np.nan), Prediction(1., np.zeros((2, 2))), Prediction(1., z=np.inf)]:
            env = self.episode(Budget())
            env.detector.predict = lambda obs: bad
            with self.assertRaises(ValueError):
                env.step(Action(0))

    def test_score_only_and_empty(self):
        for budget in (Budget(), Budget(0, 0)):
            with patch("roboiad.active.benchmark.load_category",
                       return_value=(MemoryBackend(), [("a", False), ("b", True)])):
                r = evaluate(".", Fixed(), ScoreOnly(), mode="recorded", budget=budget)
            self.assertIsNone(r["pix_ap_top1"])
            self.assertEqual(r["n_empty"], 0 if budget.views else 2)
            self.assertEqual(r["object_auroc"], 0.5 if budget.views else None)
            json.dumps(r, allow_nan=False)


class MetricTests(unittest.TestCase):
    def test_top1_keeps_hidden_and_ranks_before_median(self):
        # First object has a higher scoring invisible view, second has a real positive.
        p = np.asarray([[[.9]], [[.8]], [[.7]]])
        g = np.asarray([[[0]], [[1]], [[1]]])
        result = pixel_metrics(p, g, [0, 0, 1], [23, 8, 10], [False, True, False])
        self.assertAlmostEqual(result["pix_ap_top1"], .5)
        self.assertAlmostEqual(result["pix_ap_pooled"], (.5+2/3)/2)
        self.assertEqual(result["pix_ap_refine_visible"], 1)
        self.assertEqual(result["n_top1_visible"], 1)
        self.assertEqual(active_readout([{"pose": 0, "z": 23}, {"pose": 1, "z": 20},
                                        {"refine": True, "z": 8}, {"refine": True, "z": 10}]), (20, 23))

    def test_late_calibration_stable_ties_and_archive(self):
        loc = Localization("test")
        view = {}
        loc.add(0, view, (np.ones((1, 1)), np.zeros((1, 1))))
        loc.add(0, {"z": 1}, (np.ones((1, 1)), np.ones((1, 1))))
        self.assertEqual(loc.finish()["pix_ap_top1"], 1.)
        view["z"] = 1
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"maps.npz"
            self.assertIsNone(loc.finish(archive=path)["pix_ap_top1"])
            with np.load(path, allow_pickle=False) as z:
                self.assertEqual(z["scores"].tolist(), [1., 1.])

    def test_shared_box_geometry(self):
        gt = np.zeros((500, 500), np.uint8)
        gt[245:255, 245:255] = 255
        pred, mask = paper_pair(np.ones((392, 392), np.float32), gt, (250., 250., 490.))
        self.assertEqual(pred.shape, mask.shape)
        self.assertTrue(mask[27:29, 27:29].any())
        self.assertEqual(mask.shape, (56, 56))

    def test_denominators(self):
        self.assertEqual(object_metrics([1, 0], [0.9, None]),
                         dict(object_auroc=None, n_scored=1, n_unscored=1))
        r = dict(pixel_space="full", pixel_rank="z", object_auroc=None, pix_ap_top1=0.4,
                 pix_ap_pooled=None, pix_ap_refine_visible=None, mean_views=1, mean_attempts=2,
                 n_empty=1, mean_cost=dict(distance_m=1.0, rotation_rad=2.0, joint_rad=3.0, time_s=4.0))
        m = macro([r, dict(r, pix_ap_top1=None, mean_cost=dict(distance_m=3.0, rotation_rad=4.0, joint_rad=5.0, time_s=6.0))])
        self.assertEqual(m["n_pix_ap_top1"], 1)
        self.assertEqual(m["n_empty"], 2)
        self.assertEqual(m["n_mean_cost"], 2)
        self.assertAlmostEqual(m["mean_cost"]["time_s"], 5.0)
        with self.assertRaises(ValueError):
            macro([r, dict(r, pixel_space="crop")])

    def test_small_defect_preserved_in_full_frame_56(self):
        class TinyDefectBackend(MemoryBackend):
            def acquire(self, index, pose, remaining):
                self.truth = np.zeros((720, 960), np.uint8)
                self.truth[352:356, 472:476] = 255
                frame = Observation(frozen(np.zeros((720, 960, 3), np.uint8)), self.context.K, pose, pose, None)
                return frame, {"status": "ok", "cost": dict.fromkeys(COSTS, 0.0)}

        class MapDetector:
            def reset(self, context): pass
            def predict(self, obs):
                h = np.zeros((720, 960), np.float32)
                h[350:360, 470:480] = 1.0
                return Prediction(1.0, h)

        with patch("roboiad.active.benchmark.load_category",
                   return_value=(TinyDefectBackend(), [("a", False), ("b", True)])):
            r = evaluate(".", Fixed(), MapDetector(), mode="recorded", budget=Budget(1, 2))
        self.assertEqual(r["n_top1_visible"], 1)
        self.assertIsNotNone(r["pix_ap_top1"])
        self.assertGreater(r["pix_ap_top1"], 0.5)

    def test_verified_readout_requires_coverage_before_refinement(self):
        class RefineFirst:
            def reset(self, context): self.i = 0
            def act(self, history, remaining):
                if self.i >= 2: return None
                a = Action(self.i, refine=(self.i == 0))
                self.i += 1
                return a

        with patch("roboiad.active.benchmark.load_category",
                   return_value=(MemoryBackend(), [("a", True)])):
            with self.assertRaises(ValueError):
                evaluate(".", RefineFirst(), ScoreOnly(), mode="recorded",
                         budget=Budget(2, 4), readout="verified")

    def test_inspector_detector_handles_empty_silhouette(self):
        from roboiad.active.plugins import InspectorDetector
        det = InspectorDetector(".")
        obs = Observation(frozen(np.zeros((16, 24, 3), np.uint8)), frozen(np.eye(3)),
                          frozen(np.eye(4)), frozen(np.eye(4)), frozen(np.zeros((16, 24), np.uint8)))
        pred = det.predict(obs)
        self.assertEqual(pred.score, 0.0)
        self.assertEqual(pred.heatmap.shape, (16, 24))
        self.assertEqual(float(pred.heatmap.max()), 0.0)

    def test_cache_binding(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"model"
            path.write_bytes(b"abc")
            key = fingerprint({"camera": 1}, [path])
            cache = Path(d)/"cache"
            cache.write_text(json.dumps({"signature": key}))
            self.assertIsNotNone(load_cache(cache, key))
            self.assertIsNone(load_cache(cache, fingerprint({"camera": 2}, [path])))
            path.write_bytes(b"xyz")
            self.assertIsNone(load_cache(cache, fingerprint({"camera": 1}, [path])))
