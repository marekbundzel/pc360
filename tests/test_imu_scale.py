import numpy as np

from pc360.imu_scale import fit_clip


def test_scale_recovered_from_vertical_bobbing():
    fps, scale = 30.0, 8.0                      # metres per model unit
    t_imu = np.arange(0, 120, 0.001)
    rng = np.random.default_rng(1)
    # vertical motion in metres: walking bob (~1.8 Hz) + slow terrain changes
    z = 0.03 * np.sin(2 * np.pi * 1.8 * t_imu) + 0.5 * np.sin(2 * np.pi * 0.05 * t_imu) \
        + 0.2 * np.sin(2 * np.pi * 0.31 * t_imu + 1)
    a_vert = np.gradient(np.gradient(z, t_imu), t_imu)
    acc = np.zeros((len(t_imu), 3))
    acc[:, 2] = 9.81 + a_vert + rng.normal(0, 0.05, len(t_imu))
    # kept frames at ~2 fps with jitter; model positions = metres / scale, up = +y image-up
    frames = {}
    for k in range(0, int(118 * fps), 15):
        k += int(rng.integers(0, 5))
        ti = k / fps
        zi = np.interp(ti, t_imu, z) / scale
        frames[k] = (np.array([ti * 0.05, zi, 0.0]), np.array([0.0, 1.0, 0.0]))
    r = fit_clip(frames, fps, 0, t_imu, acc)
    assert r is not None
    assert abs(r["scale_m_per_unit"] - scale) / scale < 0.03
    assert r["corr"] > 0.95


def test_rotation_to_z_maps_up_to_z():
    from pc360.level import rotation_to_z
    for up in ([0, -1, 0.2], [0.3, 0.1, -0.9], [0, 0, 1]):
        up = np.array(up, float) / np.linalg.norm(up)
        R = rotation_to_z(up)
        assert np.allclose(R @ up, [0, 0, 1], atol=1e-9)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)


def test_cg_solve_chain_with_loop_link():
    from pc360.imu_warp import cg_solve
    rng = np.random.default_rng(0)
    truth = np.cumsum(rng.normal(0, 1, (200, 3)), 0)
    truth -= truth[0]
    ei = np.r_[np.arange(199), 0]
    ej = np.r_[np.arange(1, 200), 199]
    d = truth[ej] - truth[ei]
    rhs = np.zeros((200, 3))
    np.add.at(rhs, ej, d)
    np.subtract.at(rhs, ei, d)
    x = cg_solve(200, ei, ej, np.ones(len(ei)), rhs, 0)
    assert np.allclose(x - x[0], truth, atol=1e-4)


def test_drop_detours_removes_misplaced_block():
    from pc360.imu_warp import drop_detours
    fr = {k: (np.array([k * 0.1, 0.0, 0.0]), None) for k in range(300)}
    for k in range(120, 126):                       # block thrown 50 units away
        fr[k] = (np.array([k * 0.1, 50.0, 0.0]), None)
    kept, dropped = drop_detours(fr, 0.1)
    assert dropped == list(range(120, 126))
    assert len(kept) == 294
