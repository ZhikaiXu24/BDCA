"""G1 contact editing regressions, independent of music files."""

import unittest

import numpy as np

from g1_motion.groove import Settings
from g1_motion.ground import ground, kinematics, replant, set_legs, support
from g1_motion.pipeline import process
from g1_motion.robot import robot


class TestGround(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = robot()

    def setUp(self):
        self.q = np.tile(self.model.key("stand").qpos, (90, 1))
        self.q[:, 2] += 0.07

    def test_stance_depends_on_relative_height(self):
        feet = np.zeros((120, 2, 6))
        feet[20:42, 0, 2] = 0.11
        feet[45:70, 1, 2] = 0.09
        state = support(feet, 30)
        self.assertTrue(state.any(axis=1).all())
        np.testing.assert_array_equal(state[[0, 30, 60]], [[1, 1], [0, 1], [1, 0]])
        feet[:, :, 2] += np.linspace(0.1, 0.2, len(feet))[:, None]
        np.testing.assert_array_equal(support(feet, 30), state)

    def test_shuffling_inward_does_not_freeze_both_feet(self):
        feet = np.zeros((90, 2, 6))
        feet[:, :, 1] = (0.18 - 0.105 * np.clip((np.arange(90) - 36) / 13, 0, 1))[:, None] * [1, -1]
        state = support(feet, 30)
        self.assertTrue(state.any(axis=1).all())
        self.assertTrue((~state[30:60]).any(axis=0).all())
        self.assertTrue(state[:25].all() and state[65:].all())

    def test_long_pivot_changes_support_in_place(self):
        ref = np.zeros((90, 16))
        ref[:, 3] = np.linspace(0, -2 * np.pi, 90)
        yaw = ref[:, 3].copy()
        stance = np.tile([True, False], (90, 1))
        goal = np.zeros((90, 2, 6))
        goal[:, 1, 2] = 0.21
        spin = np.zeros(90)
        spin[10:80] = 1
        replant(ref, goal, stance, spin, 30)
        np.testing.assert_array_equal(yaw, ref[:, 3])
        self.assertTrue(stance.any(axis=1).all())
        self.assertEqual(int(stance.all(axis=1).sum()), 5)
        self.assertTrue(stance[[0, 11, 79, 89], 0].all())
        self.assertTrue((~stance[:, 0]).any())
        self.assertTrue((goal[10:80, :, 2].min(axis=1) == 0.0355).all())
        self.assertTrue((goal[:10, 1, 2] == 0.21).all())

    def test_small_stylistic_turn_never_replants(self):
        ref = np.zeros((90, 16))
        ref[:, 3] = np.linspace(0, 1.3, 90)
        stance = np.tile([False, True], (90, 1))
        before = stance.copy()
        replant(ref, np.zeros((90, 2, 6)), stance, np.ones(90), 30)
        np.testing.assert_array_equal(stance, before)

    def test_world_jacobian(self):
        q = self.q[:1]
        x = np.column_stack((q[:, :3], [0.27], q[:, 7:19]))
        x[:, 4:7] += [0.08, 0.09, -0.23]
        set_legs(q, x)
        ref, jac = kinematics(self.model, q)
        for i, step in enumerate(np.eye(x.shape[1]) * 1e-6):
            set_legs(q, x + step)
            feet, _ = kinematics(self.model, q)
            np.testing.assert_allclose((feet - ref) / 1e-6, jac[:, :, :, i], atol=2e-6)

    def test_grounding_keeps_body_accents(self):
        q = self.q
        beat = np.sin(np.arange(len(q)) * 0.22)
        q[:, 0] += 0.017 * beat
        q[:, 2] += 0.014 * beat
        q[:, 20] += 0.10 * beat
        q[:, 21] += 0.12 * np.roll(beat, 3)
        before = q.copy()
        out, stats = process(self.model, q, settings=Settings(expression="off"))
        self.assertEqual(stats["feet_original"]["frames_above_2cm"], len(q))
        self.assertEqual(stats["feet_edited"]["frames_above_2cm"], 0)
        feet, _ = kinematics(self.model, out)
        np.testing.assert_array_equal(q, before)
        np.testing.assert_array_equal(q[:, 19:22], out[:, 19:22])
        self.assertLess(np.max(np.abs(feet[:, :, 2] - 0.035)), 0.003)
        self.assertLess(np.max(np.abs(np.diff(feet[:, :, :2], axis=0))), 0.001)
        self.assertGreater(np.corrcoef(out[:, 2], beat)[0, 1], 0.93)
        self.assertGreater(np.ptp(out[:, 2]), 0.012)

    def test_jump_height_is_separate_from_swing_amplitude(self):
        t = np.arange(len(self.q)) - 45
        self.q[:, 2] += 0.1 * np.exp(-0.5 * (t / 4) ** 2)
        self.q[:, 22] += 0.48 * np.sin(t * 0.3)
        for policy in ("reduce", "preserve"):
            heights = []
            for level in ("off", "bold"):
                settings = Settings(jumping=policy, expression=level)
                q, _ = ground(self.model, self.q, 30, settings)
                feet, _ = kinematics(self.model, q)
                heights.append(feet[41:50, :, 2].min(1).max() - 0.0355)
            self.assertGreater(heights[0], 0.01)
            self.assertAlmostEqual(*heights, delta=0.005)

    def test_lift_is_not_pinned(self):
        q = self.q
        phase = np.sin(np.pi * np.clip((np.arange(len(q)) - 24) / 40, 0, 1)) ** 2
        q[:, 7] -= 0.45 * phase
        q[:, 10] += 0.90 * phase
        q[:, 11] -= 0.45 * phase
        original, _ = kinematics(self.model, q)
        out, _ = ground(self.model, q, 30, Settings(expression="off"))
        feet, _ = kinematics(self.model, out)
        self.assertAlmostEqual(
            feet[44, 0, 2] - feet[44, 1, 2], original[44, 0, 2] - original[44, 1, 2], delta=0.006
        )
        self.assertLess(abs(np.argmax(feet[:, 0, 2]) - 44), 3)
        self.assertLess(np.max(np.abs(feet[:, 1, 2] - 0.035)), 0.003)
