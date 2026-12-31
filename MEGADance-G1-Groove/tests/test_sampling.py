"""Music clock and coordinate conversion shared by the two comparison branches."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from g1_motion.sampling import resample


class SamplingTests(unittest.TestCase):
    def test_preserve_time_and_joint_extrema(self):
        x = np.zeros((900, 36))
        x[:, 3] = 1
        x[:, 7] = np.sin(np.arange(900) * 0.14)
        y = resample(x, 30, 50)
        self.assertEqual(y.shape, (1500, 36))
        np.testing.assert_allclose(y[::5], x[::3], atol=1e-10)
        np.testing.assert_allclose(y[-1], x[-1])
        self.assertLessEqual(abs(y[:, 7]).max(), abs(x[:, 7]).max() + 1e-12)

    def test_short_arc_through_yaw_seam(self):
        x = np.zeros((30, 36))
        x[:, 3:7] = Rotation.from_euler("z", np.arange(165, 195), degrees=True).as_quat(
            scalar_first=True
        )
        x[15:, 3:7] *= -1
        y = resample(x, 30, 50)
        r = Rotation.from_quat(y[:, 3:7], scalar_first=True)
        steps = (r[:-1].inv() * r[1:]).as_rotvec()
        np.testing.assert_allclose(np.degrees(steps[:, 2]), np.r_[np.full(48, 0.6), 0.2], atol=1e-8)
