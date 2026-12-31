"""Regression tests for preservation and event-local edits on G1."""

import unittest

import numpy as np

from g1_motion.clearance import samples
from g1_motion.groove import Settings
from g1_motion.local import heading, repair
from g1_motion.robot import robot


def set_yaw(q, degrees):
    a = np.deg2rad(degrees) / 2
    q[:, 3] = np.cos(a)
    q[:, 6] = np.sin(a)


class TestLocal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = robot()

    def setUp(self):
        self.q = np.tile(self.model.key("stand").qpos, (120, 1))
        self.q[:, 2] += 0.04

    def test_moderate_groove_is_untouched_without_audio(self):
        q = self.q
        # Clear the hip buffer so this test isolates the timing and waist channels.
        q[:, [23, 30]] = [0.36, -0.36]
        s = np.sin(np.arange(len(q)) * 0.22)
        q[:, 0] += 0.04 * s
        q[:, 2] += 0.018 * s
        q[:, 20] += 0.10 * s
        q[:, 21] += 0.14 * np.roll(s, 3)
        set_yaw(q, 15 * s)
        before = q.copy()
        out = repair(self.model, q, 30, Settings(turning="limit"))
        np.testing.assert_array_equal(out, before)
        np.testing.assert_array_equal(q, before)

    def test_snap_and_counter_twist(self):
        q = self.q
        set_yaw(q[55:61], [28, 42, 36, -9, -42, -27])
        q[55:61, 19] = np.deg2rad([-12, -15, -17, -5, 3, 6])
        before = q.copy()
        out = repair(self.model, q, 30, Settings(turning="limit"))
        self.assertLess(abs(np.diff(np.rad2deg(2 * np.arctan2(out[:, 6], out[:, 3])))).max(), 4)
        self.assertLess(abs(out[:, 19]).max(), 0.09)
        np.testing.assert_array_equal(out[:30], before[:30])
        np.testing.assert_array_equal(out[90:], before[90:])

    def test_full_spin_has_no_wrap_or_lingering_offset(self):
        for sign in (-1, 1):
            q = self.q.copy()
            set_yaw(q[30:90], sign * np.linspace(0, 360, 60))
            q[:, 20] = np.linspace(-0.1, 0.1, len(q))
            before = q.copy()
            heading(q, 30)
            angle = np.rad2deg(2 * np.arctan2(q[:, 6], q[:, 3]))
            self.assertLess(abs(angle).max(), 45)
            self.assertLess(abs(np.diff(angle)).max(), 6)
            np.testing.assert_array_equal(q[95:], before[95:])
            np.testing.assert_array_equal(q[:, 20:], before[:, 20:])

    def test_fast_arm_does_not_rewrite_legs(self):
        q = self.q
        q[51:57, 22] -= [0.3, 0.6, 0.8, 0.8, 0.6, 0.3]
        out = repair(self.model, q, 30, Settings(turning="limit"))
        self.assertLess(abs(np.diff(out[:, 22])).max(), abs(np.diff(q[:, 22])).max())
        np.testing.assert_array_equal(q[:, :22], out[:, :22])
        np.testing.assert_array_equal(q[:, 29:], out[:, 29:])
        np.testing.assert_array_equal(q[70:], out[70:])

    def test_limit_overshoot_between_samples(self):
        q = self.q
        limit = self.model.jnt_range[6, 1]
        q[49:52, 12] = limit
        self.assertGreater(samples(q)[:, 12].max(), limit)
        out = repair(self.model, q, 30, Settings(turning="limit"))
        self.assertLessEqual(samples(out)[:, 12].max(), limit + 1e-8)
        np.testing.assert_array_equal(out[75:], q[75:])
