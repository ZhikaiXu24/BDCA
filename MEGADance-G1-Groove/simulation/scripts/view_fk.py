"""NumPy replay of the G1 hinge tree for offline rendering. No dynamics here."""

import numpy as np
from scipy.spatial.transform import Rotation as R


def fk(state, tree):
    p = np.zeros((len(state), 30, 3))
    m = np.zeros((len(state), 30, 3, 3))
    p[:, 0] = state[:, :3]
    m[:, 0] = R.from_quat(state[:, 3:7], scalar_first=True).as_matrix()
    for i in range(1, 30):
        a = tree["parent"][i]
        p[:, i] = p[:, a] + m[:, a] @ tree["position"][i]
        hinge = R.from_rotvec(tree["axis"][i] * state[:, 6 + i, None]).as_matrix()
        m[:, i] = m[:, a] @ tree["matrix"][i] @ hinge
    return p, m
