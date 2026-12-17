import numpy as np

from pc360.insv_match import ncc


def test_ncc_finds_embedded_clip():
    rng = np.random.default_rng(1)
    long = np.cumsum(rng.normal(size=5000))
    short = long[1234:1234 + 800] * 0.7 + 5 + rng.normal(scale=0.05, size=800)  # gain/offset/noise
    c = ncc(np.diff(short), np.diff(long))
    assert int(np.argmax(c)) == 1234
    assert c.max() > 0.95 and np.sort(c)[-50] < 0.5
