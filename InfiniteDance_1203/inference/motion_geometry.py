"""Joint indices and vector normalization shared by the motion stages."""
import numpy as np


HIPS = (1, 2)
KNEES = (4, 5)
ANKLES = (7, 8)
TOES = (10, 11)
XZ = [0, 2]


def unit(vectors):
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(length, 1e-8)
