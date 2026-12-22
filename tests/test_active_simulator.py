"""Opt-in integration tests. Requires the checked online renderer and extracted bag0."""
import json
import os
from pathlib import Path
import unittest

import numpy as np


@unittest.skipUnless(os.getenv("ROBOIAD_TEST_SIM"), "Set ROBOIAD_TEST_SIM=1 for live SAPIEN")
class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sapien_online import OnlineCell, motion
        cls.motion = motion
        cls.cell = OnlineCell(spp=2)
        root = Path(os.environ["ROBOIAD_DATA"]) / "bag0"
        rows = json.loads((root/"transforms_train.json").read_text())["frames"]
        cls.menu = [np.array(row["transform_matrix"]) for row in rows[:3]]

    def setUp(self):
        self.cell.load_instance("bag0", "bulge", "bulge0")
        self.cell.reset_arm()

    def test_each_budget_rejects_before_commit(self):
        for key in self.motion.COSTS:
            q = self.cell.robot.get_qpos().copy()
            limits = self.motion.MotionLimits(**{key: 1.e-5})
            self.assertEqual(self.cell.render_at(self.menu[0], limits=limits), (None, False))
            self.assertEqual(self.cell.last_motion["status"], "budget_"+key)
            np.testing.assert_array_equal(self.cell.robot.get_qpos(), q)

    def test_collision_branches_and_invalidated_labels(self):
        limits = self.motion.MotionLimits()
        for pose in self.menu[:2]:
            _, ok = self.cell.render_at(pose, limits=limits)
            self.assertTrue(ok)
        self.assertIn("collision", self.cell.last_motion["rejected_branches"])
        self.assertTrue(self.cell.last_mask.any())
        q = self.cell.robot.get_qpos().copy()
        target = np.eye(4)
        target[2, 3] = 4.
        result = self.cell.render_at(target, limits=limits, return_mask=True)
        self.assertEqual(result, (None, False, None))
        self.assertEqual(self.cell.last_motion["status"], "ik_failure")
        self.assertIsNone(self.cell.last_mask)
        self.assertIsNone(self.cell.last_pose)
        self.assertIsNone(self.cell.last_pose_err)
        with self.assertRaises(RuntimeError):
            self.cell.object_mask()
        np.testing.assert_array_equal(q, self.cell.robot.get_qpos())
        self.cell.render_at(self.menu[1], limits=limits)
        self.cell.load_normal("bag0", "positive3")
        self.assertIsNone(self.cell.last_mask)

    def test_joint_action(self):
        home = self.cell.robot.get_qpos()[:7].copy()
        q = home.copy()
        q[0] += .05
        limits = self.motion.MotionLimits()
        self.assertFalse(self.cell.render_joints(np.ones(7)*100, limits=limits)[1])
        self.assertFalse(self.cell.render_joints(q, limits=self.motion.MotionLimits(joint_rad=.01))[1])
        np.testing.assert_array_equal(self.cell.robot.get_qpos()[:7], home)
        self.assertTrue(self.cell.render_joints(q, limits=limits)[1])
        np.testing.assert_allclose(self.cell.robot.get_qpos()[:7], q)
        self.assertAlmostEqual(self.cell.last_motion["cost"]["joint_rad"], .05, places=5)

    def test_online_backend_rejects_repeated_view(self):
        from roboiad.active import Action, ActiveEnv, Budget, Context, Prediction
        from roboiad.active.env import Online, frozen

        class ConstantDet:
            def reset(self, context): pass
            def predict(self, obs): return Prediction(0.5)

        ctx = Context("bag0", 0, frozen(np.eye(3)), tuple(frozen(p) for p in self.menu), "online", False)
        env = ActiveEnv(Online(self.cell, ctx), ConstantDet(), Budget(views=3, attempts=4))
        env.reset(("bulge0", True), seed=0)
        s1 = env.step(Action(0))
        s2 = env.step(Action(0))
        self.assertEqual(s1.status, "ok")
        self.assertEqual(s2.status, "repeated_view")
        self.assertIsNone(s2.observation)
        self.assertEqual(env.remaining.views, 2)
        self.assertEqual(env.remaining.attempts, 2)
