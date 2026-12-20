import numpy as np

from pc360.lidar_score import rows_for, voxel_first, warp


def test_voxel_first_one_per_cell():
    xyz = np.array([[0.01, 0, 0], [0.02, 0, 0], [0.11, 0, 0], [0.5, 0.5, 0.5]])
    assert voxel_first(xyz, 0.1).tolist() == [0, 2, 3]


def test_warp_matches_frame_formula_and_nearest_frame():
    fr = dict(keys={("a", 0): 0, ("a", 10): 1}, Cm=np.array([[10.0, 0, 0], [20.0, 0, 0]]), S=np.array([2.0, 3.0]),
              C=np.array([[1.0, 0, 0], [2.0, 0, 0]]), R=np.repeat(np.eye(3)[None], 2, 0),
              T=np.repeat(np.eye(4)[None], 2, 0), t=np.array([0.0, 1.0]))
    vid = np.array([0, 0, 1]); frame = np.array([2, 9, 0])
    rows = rows_for(fr, ["a", "b"], vid, frame)
    assert rows.tolist() == [0, 1, -1]
    P = warp(fr, np.array([[1.5, 0, 0], [2.0, 1, 0], [0, 0, 0]]), rows)
    assert np.allclose(P[0], [11.0, 0, 0]) and np.allclose(P[1], [20.0, 3, 0]) and np.isnan(P[2]).all()
