import pc360  # noqa: F401  (sets MKL_THREADING_LAYER before numpy loads)
import numpy as np


def test_numpy_blas_matrix_product():
    a = np.random.default_rng(0).random((200, 200))
    assert np.isfinite((a @ a).sum())
    assert np.isfinite(np.corrcoef(a[:2])).all()
