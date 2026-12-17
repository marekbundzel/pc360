"""Check a flythrough camera path for moments where the eye is outside the cave (inside rock, below the floor,
above the ceiling): rays are cast from the eye in many directions through an occupancy grid of the cloud. Inside a
passage nearly every ray hits a surface within --reach m; outside, the rays pointing away from the cave see nothing.

<env python> -m pc360.fly_check --work <ws> --cloud exports/metric_0/dense_joined.ply --path exports/<video>_path.npz
-> prints the bad time ranges (video seconds) and writes reports/<video>_check.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "TBB")
import numpy as np  # noqa: E402

from .model_io import read_ply  # noqa: E402


def fib_dirs(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


class Occupancy:
    def __init__(self, xyz: np.ndarray, vox: float = 0.2, min_pts: int = 2, dilate: int = 1):
        self.vox = vox
        self.lo = xyz.min(0) - 1
        ijk = np.floor((xyz - self.lo) / vox).astype(np.int32)
        self.shape = tuple(ijk.max(0) + 2)
        flat = np.ravel_multi_index(ijk.T, self.shape)
        u, c = np.unique(flat, return_counts=True)
        self.occ = np.zeros(int(np.prod(self.shape)), bool)
        self.occ[u[c >= min_pts]] = True
        if dilate:  # close small holes in the cloud so rays do not slip through
            g = self.occ.reshape(self.shape)
            for _ in range(dilate):
                o = g.copy()
                for ax in range(3):  # 3x3x3 box dilation, separable
                    sl = [slice(None)] * 3
                    a_, b_ = sl.copy(), sl.copy(); a_[ax] = slice(1, None); b_[ax] = slice(None, -1)
                    n = o.copy(); n[tuple(a_)] |= o[tuple(b_)]; n[tuple(b_)] |= o[tuple(a_)]; o = n
                g = o
            self.occ = g.ravel()

    def hits(self, p: np.ndarray, dirs: np.ndarray, reach: float, start: float = 0.15) -> np.ndarray:
        """-> distance to the first occupied voxel along each direction (inf if none within reach)"""
        steps = np.arange(start, reach, self.vox * 0.5)
        q = p[None, None, :] + dirs[:, None, :] * steps[None, :, None]          # dirs x steps x 3
        ijk = np.floor((q - self.lo) / self.vox).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < np.array(self.shape)), axis=2)
        flat = np.where(ok, np.ravel_multi_index(np.where(ok[..., None], ijk, 0).transpose(2, 0, 1), self.shape), 0)
        h = self.occ[flat] & ok
        first = np.where(h.any(1), h.argmax(1), -1)
        return np.where(first >= 0, steps[np.maximum(first, 0)], np.inf)


def enclosure(occ: Occupancy, P: np.ndarray, reach: float = 25.0, n_dirs: int = 96):
    """-> fraction of all directions that hit a surface, of the downward cone (z < -0.6) and of the upward cone"""
    D = fib_dirs(n_dirs)
    dn_m, up_m = D[:, 2] < -0.6, D[:, 2] > 0.6
    fr, dn, up = [], [], []
    for p in P:
        h = np.isfinite(occ.hits(p, D, reach))
        fr.append(h.mean()); dn.append(h[dn_m].mean()); up.append(h[up_m].mean())
    return np.array(fr), np.array(dn), np.array(up)


def bad_ranges(t: np.ndarray, bad: np.ndarray, gap: float = 0.6):
    out = []
    for i in np.flatnonzero(bad):
        if out and t[i] - out[-1][1] <= gap:
            out[-1][1] = t[i]
        else:
            out.append([t[i], t[i]])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--cloud", required=True)
    ap.add_argument("--path", required=True)
    ap.add_argument("--every", type=float, default=0.25, help="s between checked frames")
    ap.add_argument("--min-enclosed", type=float, default=0.85)
    ap.add_argument("--min-cone", type=float, default=0.75, help="min hit fraction of the up and down cones")
    a = ap.parse_args(argv)
    xyz, _ = read_ply(a.work / a.cloud)
    occ = Occupancy(xyz)
    d = np.load(a.work / a.path)
    t, eye, ov = d["t"], d["eye"], d["overview"]
    sel = np.flatnonzero(ov <= 0)[:: max(1, int(round(a.every * 30)))]
    fr, dn, up = enclosure(occ, eye[sel])
    bad = (fr < a.min_enclosed) | (dn < a.min_cone) | (up < a.min_cone)
    rng = bad_ranges(t[sel], bad)
    print(f"checked {len(sel)} frames: {bad.sum()} outside ({100 * bad.mean():.1f}%), enclosure median "
          f"{np.median(fr):.2f}, min {fr.min():.2f}")
    for r0, r1 in rng:
        m = (t[sel] >= r0) & (t[sel] <= r1)
        why = f"floor {dn[m].min():.2f} ceiling {up[m].min():.2f}"
        print(f"  {int(r0 // 60)}:{r0 % 60:04.1f} - {int(r1 // 60)}:{r1 % 60:04.1f}  enclosure min {fr[m].min():.2f} {why}")
    out = a.work / "reports" / (Path(a.path).stem.replace("_path", "") + "_check.json")
    out.write_text(json.dumps(dict(ranges=rng, t=t[sel].tolist(), enclosure=fr.tolist(), floor=dn.tolist(), ceiling=up.tolist()), indent=0))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
