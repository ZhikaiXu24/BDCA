"""Checks for foot-preserving drift compensation and deliberate pivots."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from g1_motion.balance import (
    inclination,
    rebound,
    recover_waist,
    refit,
    torso,
    undertracked,
)
from g1_motion.groove import V5, prepare_spin
from g1_motion.ground import kinematics
from g1_motion.robot import robot


class TestBalance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = robot()
        cls.stand = np.tile(cls.model.key("stand").qpos, (120, 1))

    def test_spin_does_not_capture_a_small_accent(self):
        q = self.stand.copy()
        q[:, 3:7] = Rotation.from_euler("z", 0.35 * np.sin(np.arange(120) * 0.14)).as_quat(
            scalar_first=True
        )
        x = q.copy()
        self.assertFalse(prepare_spin(q, 30).any())
        np.testing.assert_array_equal(x, q)

    def test_turn_leaves_room_for_a_pivot(self):
        q = self.stand.copy()
        yaw = np.r_[np.zeros(20), np.linspace(0, 2 * np.pi, 80), np.full(20, 2 * np.pi)]
        q[:, 3:7] = Rotation.from_euler("z", yaw).as_quat(scalar_first=True)
        spin = prepare_spin(q, 30)
        self.assertGreater(spin[60], 0.9)
        extent = np.unwrap(2 * np.arctan2(q[:, 6], q[:, 3]))
        self.assertAlmostEqual(extent[-1] - extent[0], 2 * np.pi, places=4)

    def test_only_sustained_position_error_matters(self):
        ref = self.stand.copy()
        ref[:, 3:7] = Rotation.from_euler("z", np.pi / 2).as_quat(scalar_first=True)
        q = ref.copy()
        q[:, 0] += 2.0
        np.testing.assert_allclose(inclination(ref, q, 30, self.stand, 30), 0, atol=1e-10)
        q[:, 1] -= np.linspace(0, 1.5, len(q))
        a = inclination(ref, q, 30, self.stand, 30)
        self.assertLessEqual(abs(a).max(), 0.127)
        self.assertGreater(a[:, 0].min(), 0)
        np.testing.assert_allclose(a[:, 1], 0, atol=1e-10)

    def test_lean_preserves_the_ankles(self):
        q = self.stand[:36].copy()
        # The XML stand key starts with a 1.9 mm sole penetration.
        q[:, 2] += 0.0024
        before = kinematics(self.model, q)[0]
        edited = refit(self.model, q, np.tile([-0.125, 0.125], (len(q), 1)), 30)
        self.assertGreater(abs(edited[:, 0] - q[:, 0]).max(), 0.01)
        self.assertLess(abs(kinematics(self.model, edited)[0] - before).max(), 0.0015)

    def test_feedback_does_not_chase_reversed_or_already_large_accents(self):
        target = 0.11 * np.sin(np.arange(120) * 0.22)
        for actual in (target, -0.7 * target, 1.3 * target):
            np.testing.assert_array_equal(undertracked(target, actual, 30, 0.012), 0.0)
        change = undertracked(target, target * 0.42, 30, 0.012)
        self.assertGreater(np.max(np.abs(change)), 0.045)
        self.assertTrue(np.all(change * target >= 0))

    def test_no_new_pulse_when_tracking_is_good(self):
        q = self.stand.copy()
        q[:, 2] += 0.016 * np.sin(np.arange(len(q)) * 0.32)
        np.testing.assert_array_equal(rebound(q, q, 30, q, 30), 0.0)
        # A completely untracked accent has no evidence of phase. Restore less of it
        # than an in-phase dip, while keeping the old comparison path intact.
        baseline = rebound(q, self.stand, 30, q, 30, V5())
        self.assertLess(baseline.min(), -0.005)
        still = rebound(q, self.stand, 30, q, 30)
        partial = self.stand.copy()
        partial[:, 2] = 0.4 * q[:, 2] + 0.6 * self.stand[:, 2]
        missed = rebound(q, partial, 30, q, 30)
        self.assertLess(missed.min(), -0.005)
        self.assertLess(missed.min(), still.min())
        self.assertLess(still.min(), 0)
        self.assertGreaterEqual(missed.min(), -0.029)
        self.assertLessEqual(missed.max(), 0.012)
        np.testing.assert_allclose(rebound(self.stand, q, 30, self.stand, 30), 0.0, atol=1e-12)

    def test_whole_body_lean_is_not_a_missed_waist_gesture(self):
        x = self.stand.copy()
        x[:, 21] = 0.09 * np.sin(np.arange(len(x)) * 0.29)
        y = self.stand.copy()
        y[:, 3:7] = Rotation.from_euler("y", x[:, 21]).as_quat(scalar_first=True)
        np.testing.assert_allclose(torso(x), torso(y), atol=1e-10)
        ref = x.copy()
        recover_waist(self.model, x, 30, ref, y, 30)
        np.testing.assert_allclose(x[:, 19:22], ref[:, 19:22], atol=1e-10)
        recover_waist(self.model, x, 30, ref, self.stand, 30)
        self.assertGreater(np.ptp(x[:, 21]), np.ptp(ref[:, 21]))
        self.assertLessEqual(abs(x[:, 21] - ref[:, 21]).max(), 0.08201)
