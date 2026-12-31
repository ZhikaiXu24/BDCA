"""Control behaviour, including a complete turn and a spurious reversal."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from g1_motion.groove import Settings, free_heading, limit_slope, takeoff
from g1_motion.local import repair
from g1_motion.robot import robot


def pose(angle):
    q = np.zeros((len(angle), 36))
    q[:, 3:7] = Rotation.from_euler("z", angle, degrees=True).as_quat(scalar_first=True)
    return q


def degrees(q):
    return np.rad2deg(np.unwrap(2 * np.arctan2(q[:, 6], q[:, 3])))


class TestGroove(unittest.TestCase):
    def test_speed_cap_and_undisturbed_slow_gestures(self):
        ramp = np.r_[np.zeros(40), np.ones(40), np.zeros(40)]
        limited = limit_slope(ramp, 0.06)
        self.assertLessEqual(abs(np.diff(limited)).max(), 0.060001)
        self.assertEqual(limited[-1], 0.0)
        wave = 0.1 * np.sin(np.arange(99) * 0.12)
        np.testing.assert_allclose(limit_slope(wave, 0.06), wave, atol=1e-12)

    def test_preserve_turn_under_both_quaternion_conventions(self):
        for sign in (1, -1):
            x = pose(sign * np.r_[np.zeros(40), np.linspace(0, 360, 40), np.full(40, 360)])
            x[60:, 3:7] *= -1
            free_heading(x, 30, Settings())
            y = degrees(x)
            self.assertAlmostEqual(y[-1] - y[0], sign * 360)
            self.assertLessEqual(abs(np.diff(y)).max(), np.degrees(Settings().turn_rate / 30) + 0.1)

    def test_short_snap_is_not_a_turn(self):
        x = pose(np.r_[np.zeros(45), [20, 42, -3, -37, -23], np.zeros(45)])
        free_heading(x, 30, Settings())
        self.assertLess(abs(degrees(x)).max(), 6.0)

    def test_floor_bias_is_not_a_jump(self):
        floor = np.full(120, 0.11)
        z = 0.74 + 0.04 * np.cos(np.arange(120) * 0.25)
        np.testing.assert_array_equal(takeoff(floor, z, 30, "preserve"), 0.0)
        floor += 0.06 * np.exp(-(((np.arange(120) - 63) / 3) ** 2))
        peak = takeoff(floor, floor + 0.66, 30, "preserve")
        half = takeoff(floor, floor + 0.66, 30, "reduce")
        self.assertGreater(peak.max(), half.max())
        self.assertGreater(half.max(), 0.009)
        np.testing.assert_array_equal(takeoff(floor, floor + 0.66, 30, "remove"), 0.0)

    def test_turn_control_is_independent_of_kick(self):
        m = robot()
        x = np.tile(m.key("stand").qpos, (180, 1))
        x[:, 3:7] = pose(np.r_[np.zeros(30), np.linspace(0, 360, 120), np.full(30, 360)])[:, 3:7]
        keep = repair(m, x, 30, Settings(turning="preserve"))
        limit = repair(m, x, 30, Settings(turning="limit"))
        self.assertGreater(np.ptp(degrees(keep)), 359.0)
        self.assertLess(np.ptp(degrees(limit)), 91.0)
        self.assertEqual(Settings(high_kick="preserve").kick_blend, 0.0)
