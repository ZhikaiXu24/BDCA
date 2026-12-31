"""Pack local derived visualization caches. Never redistribute third-party meshes separately."""

import fast_simplification as fs
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R
from view_fk import fk as replay

from g1adapt.model import fk, fkmodel


def build(tree_path, reduction=0.78):
    m = fkmodel()
    ids = m.jnt_bodyid
    assert m.njnt == 30 and not m.jnt_pos.any() and not m.qpos0[7:].any()
    order = {v: i for i, v in enumerate(ids)}
    tree = dict(
        position=m.body_pos[ids],
        matrix=R.from_quat(m.body_quat[ids], scalar_first=True).as_matrix(),
        axis=m.jnt_axis,
        parent=np.array([-1] + [order[m.body_parentid[j]] for j in ids[1:]]),
    )
    rows = []
    indices = []
    offset = 0
    for k in range(m.ngeom):
        if m.geom_type[k] != mj.mjtGeom.mjGEOM_MESH or m.geom_group[k] != 2:
            continue
        j = m.geom_dataid[k]
        start = int(m.mesh_vertadr[j])
        stop = start + int(m.mesh_vertnum[j])
        points = m.mesh_vert[start:stop].astype(float)
        first = int(m.mesh_faceadr[j])
        last = first + int(m.mesh_facenum[j])
        faces = m.mesh_face[first:last].astype(np.int32)
        if reduction > 0 and len(faces) > 1700 and m.mesh(j).name not in ("logo_link", "head_link"):
            points, faces = fs.simplify(
                points, faces, target_reduction=min(reduction, 1 - 1500 / len(faces))
            )
        points = m.geom_pos[k] + R.from_quat(m.geom_quat[k], scalar_first=True).apply(points)
        # Area-weighted normals on the visual mesh, with smoothing capped at creases.
        va, vb, vc = points[faces].transpose(1, 0, 2)
        face_n = np.cross(vb - va, vc - va)

        def unit(x):
            return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-12)

        norms = np.zeros_like(points)
        for col in range(3):
            np.add.at(norms, faces[:, col], face_n)
        norms = unit(norms)
        # Split vertices at large dihedral angles.
        fn = unit(face_n)
        ri, rj = np.where((fn[:, None] * norms[faces]).sum(2) < 0.65)
        faces = faces.astype(np.int32)
        faces[ri, rj] = np.arange(len(ri)) + len(points)
        # Generate a fresh split from the simplifier output retained in the face coordinates.
        points = np.vstack([points, np.stack((va, vb, vc), axis=1)[ri, rj]])
        norms = np.vstack([norms, fn[ri]])
        mat = 1.0 if m.mat(m.geom_matid[k]).name == "silver" else 0.0
        slot = order[m.geom_bodyid[k]]
        rows.append(
            np.column_stack(
                (points, norms, np.full((len(points),), mat), np.full((len(points),), slot))
            )
        )
        indices.append(faces + offset)
        offset += len(points)
    mesh = dict(vertices=np.vstack(rows).astype("f"), triangles=np.vstack(indices).astype(np.int32))
    np.savez_compressed(tree_path, **tree, **mesh)
    print("mesh", mesh["vertices"].shape, mesh["triangles"].shape, flush=True)
    return tree


def check(state, tree):
    q = state[:: max(1, len(state) // 80)]
    p, r = fk(q)
    a, b = replay(q, tree)
    c = R.from_quat(r.reshape(-1, 4), scalar_first=True).as_matrix().reshape(b.shape)
    delta = max(abs(a - p).max(), abs(c - b).max())
    if delta > 1e-6:
        raise ValueError(f"Skeleton mismatch {delta}")
    return delta
