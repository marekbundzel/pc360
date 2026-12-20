import numpy as np

from pc360.calib_gyro import kabsch, unproject


def project(d, K, k):
    k1, k2, k3, p1, p2, xi = k
    n = d / np.linalg.norm(d, axis=-1, keepdims=True)
    x = n[:, 0] / (n[:, 2] + xi); y = n[:, 1] / (n[:, 2] + xi)
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + 2 * p2 * x * y + p1 * (r2 + 2 * y * y)
    return K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]


def test_unproject_inverts_insta360_model():
    K = np.array([[3101.18, 0, 1922.93], [0, 3102.21, 1913.04], [0, 0, 1]])
    k = [0.19213, 1.97912, -3.08222, -0.00137, -0.00387, 2.0]
    th = np.radians(np.linspace(0, 95, 20)); ph = np.linspace(0, 2 * np.pi, 20)
    d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
    u, v = project(d, K, k)
    back = unproject(u, v, K, k, iters=50)
    assert np.degrees(np.arccos(np.clip(np.sum(back * d, 1), -1, 1))).max() < 0.01


def test_kabsch_recovers_rotation():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(50, 3))
    a = np.radians(30); R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    assert np.allclose(kabsch(A, A @ R.T), R, atol=1e-9)
