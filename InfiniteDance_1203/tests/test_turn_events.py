"""Behavioral regression tests for selective turn editing."""
import unittest
import numpy as np
from inference.turn_events import detect_turns, edit_turns, heading, rotate_plane


class TurnEventsTest(unittest.TestCase):
    def test_sway_is_not_a_turn(self):
        yaw = np.radians(40) * np.sin(np.linspace(0, 12*np.pi, 900))
        self.assertEqual(detect_turns(yaw, 30)[1], [])

    def test_default_detects_medium_turn_without_flagging_quarter_turn(self):
        large = np.radians(np.linspace(0, 135, 180))
        small = np.radians(np.linspace(0, 90, 180))
        self.assertEqual(len(detect_turns(large, 30)[1]), 1)
        self.assertEqual(detect_turns(small, 30)[1], [])

    def test_slow_full_circle_is_detected(self):
        yaw = np.linspace(0, 2*np.pi, 1800)
        self.assertEqual(len(detect_turns(yaw, 30)[1]), 1)

    def test_return_to_start_does_not_hide_turns(self):
        yaw = np.radians(np.r_[np.linspace(0, 360, 300), np.linspace(360, 0, 300)])
        self.assertEqual(len(detect_turns(yaw, 30)[1]), 2)

    def test_small_motion_is_unchanged(self):
        rng = np.random.default_rng(5)
        joints = rng.normal(0, .01, (90, 22, 3)).astype(np.float32)
        joints[:,1,0] = .12
        joints[:,2,0] = -.12
        out, _, report = edit_turns(joints, np.zeros((90,264)), 30)
        np.testing.assert_allclose(out, joints, atol=1e-7)
        self.assertEqual(report['events'], [])

    def test_turn_preserves_upper_body_local_motion(self):
        rng = np.random.default_rng(9)
        joints = rng.normal(0, .1, (300,22,3))
        joints[:,0] = [0,1,0]
        joints[:,1] = [.12,1,0]
        joints[:,2] = [-.12,1,0]
        yaw = np.linspace(0, 2*np.pi, 300)
        joints[:,:,[0,2]] = rotate_plane(joints[:,:,[0,2]], yaw[:,None])
        out, _, _ = edit_turns(joints, np.zeros((300,264)),30)
        def local(x):
            r=x-x[:,:1]
            r[:,:,[0,2]]=rotate_plane(r[:,:,[0,2]], -heading(x)[:,None])
            return r
        np.testing.assert_allclose(local(out)[:,12:],local(joints)[:,12:],atol=1e-6)
        self.assertEqual(detect_turns(heading(out),30)[1],[])


if __name__ == '__main__':
    unittest.main()
