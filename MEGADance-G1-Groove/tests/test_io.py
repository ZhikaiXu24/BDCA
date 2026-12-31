"""Format and timing checks without songs, checkpoints or an OpenGL context."""

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from g1_motion.__main__ import read_joints, read_original
from g1_motion.bvh import write_bvh
from g1_motion.retarget import retarget
from g1_motion.robot import robot


class TestIO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = robot()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_trim_before_retargeting(self):
        path = self.root / "dance.npy"
        audio = self.root / "music.wav"
        np.save(path, np.zeros((64, 22, 3)))
        with wave.open(str(audio), "wb") as out:
            out.setparams((1, 2, 8000, 0, "NONE", ""))
            out.writeframes(bytes(2 * 8000 * 2))
        self.assertEqual(len(read_joints(path, audio, None)), 60)
        self.assertEqual(len(read_joints(path, audio, 1)), 30)
        with self.assertRaises(ValueError):
            read_joints(path, audio, 3)

    def test_raw_joint_order(self):
        model = self.model
        names = [model.joint(i).name for i in range(1, model.njnt)]
        poses = np.tile(model.key("stand").qpos, (30, 1))
        path = self.root / "motion.npz"
        np.savez(path, joint_names=names, qpos=poses, fps=30)
        np.testing.assert_array_equal(read_original(model, self.root), poses)
        np.savez(path, joint_names=names[::-1], qpos=poses, fps=30)
        with self.assertRaises(ValueError):
            read_original(model, self.root)

    def test_smpl_to_bvh(self):
        joints = np.zeros((30, 22, 3))
        joints[:, 0, 1] = 0.90
        for side, sign in enumerate([1, -1]):
            joints[:, 1 + side] = [sign * 0.1, 0.90, 0]
            joints[:, 4 + side] = [sign * 0.1, 0.50, 0.04]
            joints[:, 7 + side] = [sign * 0.1, 0.08, 0]
            joints[:, 10 + side] = [sign * 0.1, 0, 0.12]
            joints[:, 16 + side] = [sign * 0.20, 1.40, 0]
            joints[:, 18 + side] = [sign * 0.25, 1.10, 0]
            joints[:, 20 + side] = [sign * 0.25, 0.85, 0.12]
        q = retarget(self.model, joints)
        path = self.root / "motion.bvh"
        write_bvh(path, self.model, q, 30)
        hierarchy, data = path.read_text(encoding="ascii").split("MOTION\n")
        self.assertIn("ROOT pelvis", hierarchy)
        self.assertEqual(hierarchy.count("JOINT "), 29)
        lines = data.splitlines()
        self.assertEqual(lines[0], "Frames: 30")
        self.assertAlmostEqual(float(lines[1].split()[-1]), 1 / 30)
        frames = np.loadtxt(lines[2:])
        self.assertEqual(frames.shape, (30, 93))
        self.assertTrue(np.isfinite(frames).all())
        np.testing.assert_allclose(frames[:, 1], q[:, 2], atol=1e-7)
