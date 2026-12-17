"""Hidden-line wireframe renderer (PyTorch, GPU): white triangle edges on black, no surfaces drawn.

Depth pass: every triangle is sampled in barycentric steps of <= 1 px (adaptive to its size on screen)
and written into a float z-buffer. Line pass: every edge is sampled at <= 0.5 px, samples behind the
z-buffer are dropped, the rest are splatted bilinearly (sub-pixel, so lines glide instead of jumping
between pixels) with weight = sample spacing, so a line has the same brightness however it is sampled.
Render at a multiple of the output size and average down for anti-aliasing (see flythrough --ss).
"""

from __future__ import annotations

import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class WireRenderer:
    def __init__(self, vertices, triangles, w, h):
        self.V = torch.tensor(np.asarray(vertices), dtype=torch.float32, device=DEV)
        self.F = torch.tensor(np.asarray(triangles), dtype=torch.int64, device=DEV)
        F = self.F
        self.E = torch.cat([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]).sort(1).values.unique(dim=0)
        self.w, self.h = w, h
        self._bary = {}

    def _bary_grid(self, n):
        if n not in self._bary:
            a = torch.arange(n + 1, device=DEV, dtype=torch.float32)
            I, J = torch.meshgrid(a, a, indexing="ij")
            ok = I + J <= n
            b1, b2 = I[ok] / n, J[ok] / n
            self._bary[n] = (1 - b1 - b2, b1, b2)
        return self._bary[n]

    def render(self, eye, R, fov_deg, fog=22.0, max_z=80.0, near=0.1, tri_mask=None, gain=1.4):
        """-> (h, w) float32 tensor of line intensity, 0..1."""
        w, h = self.w, self.h
        f = 0.5 * w / np.tan(np.radians(fov_deg) / 2)
        Rt = torch.tensor(np.asarray(R), dtype=torch.float32, device=DEV)
        e = torch.tensor(np.asarray(eye), dtype=torch.float32, device=DEV)

        def proj(P):
            q = (P - e) @ Rt.T
            z = q[..., 2]
            zc = z.clamp_min(near)
            return f * q[..., 0] / zc + w / 2, f * q[..., 1] / zc + h / 2, z

        F = self.F if tri_mask is None else self.F[tri_mask]
        E = self.E if tri_mask is None else self._edges(F)
        # depth pass
        zbuf = torch.full((h * w,), float("inf"), device=DEV)
        tv = self.V[F]
        u, v, z = proj(tv)
        inview = ((z > near).any(1) & (z < max_z).all(1)
                  & ((u > -w) & (u < 2 * w) & (v > -h) & (v < 2 * h)).any(1))
        ext = torch.maximum(u.max(1).values - u.min(1).values, v.max(1).values - v.min(1).values)
        ext = torch.where((z > near).all(1), ext, torch.full_like(ext, 1e9))
        nsub = torch.clamp(torch.ceil(ext), 1, 1024)
        bins = 2 ** torch.ceil(torch.log2(nsub)).long()
        for n in bins[inview].unique().tolist():
            t3 = tv[inview & (bins == n)]
            b0, b1, b2 = self._bary_grid(n)
            step = max(1, 4_000_000 // len(b0))
            for c0 in range(0, len(t3), step):
                tt = t3[c0:c0 + step]
                P = (b0[None, :, None] * tt[:, None, 0] + b1[None, :, None] * tt[:, None, 1]
                     + b2[None, :, None] * tt[:, None, 2]).reshape(-1, 3)
                pu, pv, pz = proj(P)
                m = (pz > near) & (pu >= -2) & (pu < w + 2) & (pv >= -2) & (pv < h + 2)
                pu, pv, pz = pu[m], pv[m], pz[m]
                xi, yi = pu.floor().long(), pv.floor().long()
                for dy in (0, 1):
                    for dx in (0, 1):
                        x, y = xi + dx, yi + dy
                        ib = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                        zbuf.scatter_reduce_(0, y[ib] * w + x[ib], pz[ib], "amin")
        # line pass
        img = torch.zeros(h * w, device=DEV)
        ev = self.V[E]
        u, v, z = proj(ev)
        inview = ((z > near).any(1) & (z < max_z).all(1)
                  & ((u > -w) & (u < 2 * w) & (v > -h) & (v < 2 * h)).any(1))
        ln = torch.hypot(u[:, 1] - u[:, 0], v[:, 1] - v[:, 0])
        ln = torch.where((z > near).all(1), ln, torch.full_like(ln, 1e9))
        bins = 2 ** torch.ceil(torch.log2(torch.clamp(torch.ceil(ln / 0.5), 2, 8192))).long()
        for n in bins[inview].unique().tolist():
            e2 = ev[inview & (bins == n)]
            tq = torch.linspace(0, 1, n + 1, device=DEV)
            step = max(1, 8_000_000 // (n + 1))
            for c0 in range(0, len(e2), step):
                ee = e2[c0:c0 + step]
                P = (ee[:, None, 0] * (1 - tq[None, :, None]) + ee[:, None, 1] * tq[None, :, None]).reshape(-1, 3)
                pu, pv, pz = proj(P)
                du = torch.hypot(torch.diff(pu.view(-1, n + 1), dim=1), torch.diff(pv.view(-1, n + 1), dim=1))
                spc = torch.cat([du, du[:, -1:]], 1).reshape(-1).clamp(max=1.0)
                m = (pz > near) & (pu >= 0) & (pu < w - 1) & (pv >= 0) & (pv < h - 1)
                pu, pv, pz, spc = pu[m], pv[m], pz[m], spc[m]
                zb = zbuf[pv.round().long().clamp(0, h - 1) * w + pu.round().long().clamp(0, w - 1)]
                vis = pz <= zb * 1.02 + 0.03
                pu, pv, pz, spc = pu[vis], pv[vis], pz[vis], spc[vis]
                x0, y0 = pu.floor().long(), pv.floor().long()
                fx, fy = pu - x0, pv - y0
                wgt = spc * (torch.exp(-pz / fog) if fog > 0 else 1.0)
                for dx, dy, ww in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                                   (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
                    img.index_add_(0, (y0 + dy) * w + x0 + dx, wgt * ww)
        return (img.reshape(h, w) * gain).clamp(0, 1)

    @staticmethod
    def _edges(F):
        return torch.cat([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]).sort(1).values.unique(dim=0)
