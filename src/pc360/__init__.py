"""360 video to point cloud pipeline."""

import os

# NumPy in the pc360 env uses MKL. Its default Intel-OpenMP threading layer crashes on matrix
# products (Windows 0xc06d007f, delay-load procedure missing in libiomp5md.dll) since PyTorch was
# installed; the TBB layer works. Must be set before numpy is imported.
os.environ.setdefault("MKL_THREADING_LAYER", "TBB")

__version__ = "0.1.0"
