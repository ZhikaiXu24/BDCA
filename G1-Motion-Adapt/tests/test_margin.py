import numpy as np
from g1adapt.margin import reserve_margin
from g1adapt.model import HOME, soles


def test_margin_preserves_distant_poses_and_heading():
    q = np.zeros((201, 36))
    q[:, 3] = 1
    q[:, 7:] = HOME
    q[:, 2] -= soles(q).min()
    q[:, 7 + 19] = 0.3
    c = np.ones_like(q[:, 7:])
    saved = q.copy()
    unchanged, g = reserve_margin(q, c, 0.02)
    assert np.array_equal(q, unchanged) and not g.any()
    c[100, 19] = -0.001
    new, g = reserve_margin(q, c, 0.02)
    assert g[100, 19] > 0.5 and new[100, 7 + 19] < q[100, 7 + 19]
    assert np.array_equal(saved, q)
    assert np.array_equal(new[:20], q[:20])
    assert np.array_equal(new[:, 3:7], q[:, 3:7])


def test_no_change_before_or_after_local_update(tmp_path):
    from g1adapt.model import export, read_motion
    from g1adapt.margin import export_local

    q = np.zeros((201, 36))
    q[:, 3] = 1.0
    q[:, 7:] = HOME
    q[:, 2] = 0.7654321 + np.sin(np.arange(len(q)) * 0.011) * 0.002
    q[:, 7 + 15] = np.sin(np.arange(len(q)) * 0.023) * 0.36
    old = tmp_path / "seed.npz"
    path = tmp_path / "new.npz"
    export(old, q)
    x = read_motion(old)
    x[100, 7 + 15] += 0.005
    export_local(old, path, x)
    with np.load(old) as a, np.load(path) as b:
        for k in a.files:
            assert np.array_equal(a[k][:99], b[k][:99])
            assert np.array_equal(a[k][102:], b[k][102:])
        assert np.array_equal(a["body_quat_w"][:, 0], b["body_quat_w"][:, 0])
        assert not np.array_equal(a["joint_pos"], b["joint_pos"])
