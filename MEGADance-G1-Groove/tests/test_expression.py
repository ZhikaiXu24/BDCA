"""Regressions for support-aware accents on a fixed music clock."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile
from scipy.spatial.transform import Rotation

from g1_motion.expression import enhance, music_accents
from g1_motion.robot import robot


class TestExpression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = robot()

    def setUp(self):
        self.n = 180
        self.frames = np.arange(self.n)
        self.q = np.tile(self.model.key("stand").qpos, (self.n, 1))
        self.ref = np.column_stack((self.q[:, :3], np.zeros(self.n), self.q[:, 7:19]))
        self.goal = np.zeros((self.n, 2, 6))
        self.goal[:, :, 2] = 0.0355
        self.stance = np.ones((self.n, 2), bool)
        self.music = np.zeros(self.n)
        self.music[[36, 74, 112, 150]] = 1.35

    def edit(self, level="natural"):
        enhance(self.q, self.ref, self.goal, self.stance, 30, self.music, level)

    def test_sound_alone_does_not_move_a_hold(self):
        ref, original = self.ref.copy(), self.q.copy()
        self.edit("bold")
        self.assertTrue(self.stance.all())
        np.testing.assert_allclose(self.ref, ref, atol=1e-12)
        np.testing.assert_array_equal(self.q, original)

    def test_silent_break_with_a_gesture_does_not_create_a_step(self):
        self.music[:] = 0
        self.q[:, 22] -= np.tanh((self.frames - 90) / 5.4)
        self.edit("bold")
        self.assertTrue(self.stance.all())
        self.assertLess(self.goal[:, :, 2].max(), 0.04)

    def test_off_changes_nothing(self):
        self.q[:, 22] -= 0.48 * np.sin(self.frames * 0.24)
        ref, original = self.ref.copy(), self.q.copy()
        self.edit("off")
        self.assertTrue(self.stance.all())
        np.testing.assert_array_equal(self.q, original)
        np.testing.assert_array_equal(self.ref, ref)

    def test_single_support_only_when_weak(self):
        self.q[:, 22] -= 0.48 * np.sin(self.frames * 0.24)
        self.stance[55:102, 0] = False
        self.edit()
        self.assertTrue(self.stance.any(axis=1).all())
        self.assertTrue(self.stance[55:102, 1].all())
        self.assertTrue(self.stance[[0, -1]].all())
        self.assertGreater(self.goal[:, :, 2].max(), 0.15)
        self.assertLess(self.goal[55:102, :, 2].max(), 0.04)

    def test_bold_keeps_natural_step_times(self):
        self.q[:, 22] -= 0.46 * np.sin(self.frames * 0.25)
        self.edit()
        natural = self.stance.copy()
        height = self.goal[:, :, 2].max()
        self.setUp()
        self.q[:, 22] -= 0.46 * np.sin(self.frames * 0.25)
        self.edit("bold")
        np.testing.assert_array_equal(self.stance, natural)
        self.assertGreater(self.goal[:, :, 2].max(), height)

    def test_bold_opens_a_sweep_without_straightening_a_folded_arm(self):
        self.music[:] = 0
        self.q[:, [23, 30]] = [0.45, -0.45]
        self.q[:, [25, 32]] = 0.4
        self.q[:, [24, 31]] = [0.1, 0.60]  # Right forearm folded in.
        self.q[:, [22, 29]] -= 0.32 * np.sin(self.frames[:, None] * 0.21)
        initial = self.q.copy()
        self.edit()
        natural = self.q.copy()
        self.q = initial.copy()
        self.edit("bold")
        self.assertGreater((self.q[:, 23] - natural[:, 23]).max(), 0.06)
        self.assertLess((self.q[:, 30] - natural[:, 30]).min(), -0.06)
        self.assertGreater((self.q[:, 25] - natural[:, 25]).max(), 0.10)
        np.testing.assert_array_equal(self.q[:, 32], natural[:, 32])
        np.testing.assert_array_equal(self.q[:, :22], natural[:, :22])
        np.testing.assert_array_equal(self.q[[0, -1]], initial[[0, -1]])

    def test_bold_does_not_push_a_straight_elbow_further(self):
        self.q[:, 23] = 0.42
        self.q[:, 22] -= 0.22 * np.sin(self.frames * 0.22)
        initial = self.q.copy()
        self.edit("bold")
        np.testing.assert_allclose(self.q[:, 25], initial[:, 25], rtol=0, atol=1e-12)

    def test_bold_keeps_the_foot_path_during_high_kicks(self):
        self.q[:, 22] -= 0.12 * np.sin(self.frames * 0.22)
        self.stance[70:160, 0] = False
        self.goal[70:160, 0, 2] += 0.24
        self.music[:] = 0
        original = self.goal.copy()
        self.edit("bold")
        np.testing.assert_array_equal(self.goal, original)

    def test_wide_stance_does_not_request_a_farther_lateral_step(self):
        self.q[:, 22] -= 0.48 * np.sin(self.frames * 0.24)
        self.goal[:, :, 1] = [0.32, -0.32]
        self.edit()
        i, j = np.unravel_index(self.goal[:, :, 2].argmax(), (self.n, 2))
        self.assertGreater(self.goal[i, j, 2], 0.15)
        self.assertLess(abs(self.goal[i, j, 1]), 0.18)
        self.assertTrue(self.stance[i, 1 - j])

    def test_leg_phrase_can_activate_quiet_opposite_arm(self):
        self.q[:, 10] += 0.65 * np.exp(-0.5 * ((self.frames - 75) / 5) ** 2)
        before = self.q.copy()
        self.edit()
        self.assertLess(self.q[75, 29] - before[75, 29], -0.08)
        np.testing.assert_array_equal(self.q[:, 7:19], before[:, 7:19])
        np.testing.assert_array_equal(self.q[[0, -1]], before[[0, -1]])

    def test_high_kicks_get_less_opposing_swing_without_losing_lift(self):
        self.q[:, 10] += 0.65 * np.exp(-0.5 * ((self.frames - 75) / 5) ** 2)
        self.stance[63:88, 0] = False
        start = self.q.copy()
        self.edit()
        small_step = self.q[75, 29] - start[75, 29]
        self.q = start.copy()
        self.goal[67:84, 0, 2] = 0.31
        self.edit()
        self.assertAlmostEqual(self.goal[75, 0, 2], 0.31)
        kick = self.q[75, 29] - start[75, 29]
        self.assertLess(abs(kick), abs(small_step))
        self.assertLess(kick, 0)

    def test_fast_pivot_suppresses_new_steps(self):
        self.q[:, 3:7] = Rotation.from_euler("z", 0.10 * self.frames).as_quat(scalar_first=True)
        self.q[:, 22] -= 0.48 * np.sin(self.frames * 0.24)
        self.edit("bold")
        self.assertTrue(self.stance.all())

    def test_audio_maps_to_the_original_frame(self):
        sr = 24000
        samples = np.zeros(4 * sr, np.int16)
        samples[2 * sr : 2 * sr + 40] = 20000
        with TemporaryDirectory() as folder:
            wav = Path(folder) / "pulse.wav"
            wavfile.write(wav, sr, np.column_stack((samples, samples)))
            cue = music_accents(wav, 120, 30)
        self.assertEqual(len(cue), 120)
        self.assertGreater(cue[60], 0.5)
        self.assertLessEqual(abs(cue.argmax() - 60), 2)
        self.assertEqual(cue[:48].max(), 0)
        self.assertIsNone(music_accents(None, 120, 30))
