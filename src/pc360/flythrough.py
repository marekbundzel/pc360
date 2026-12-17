"""Demo video of a metric point cloud: a full orbit around the map (ceiling cut away), descent into the
start of a route, a slow ride along the camera trail, then either a seamless look-around or a halt.

Route: --vid <video_id> follows one clip's trail; --route full follows the shortest path through the
whole trail network (all clips; frames of different clips within --same-place m are linked, plus
--link vidA=vidB bridges from the end of A to the start of B) from the start of --start-vid to the
point farthest along the network. Loops and side trips drop out on their own.

Points are splatted with a z-buffer on the GPU through PyTorch (optional dependency; CPU works too,
slowly). Frames are piped to FFmpeg (external executable) as raw RGB.

Usage (two halves joined by join_halves):
    python -m pc360.flythrough --work data/work/<ws> --cloud exports/metric_0/joined.ply
        --frames exports/metric_0/west_frames.npz
        --frames exports/metric_0/east_frames.npz:reports/join_joined.json
        --vid <video_id> --end look --out exports/demo.mp4
    ... --route full --start-vid <video_id> --link <vidA>=<vidB> --end hold
--frames NPZ[:JOIN_JSON] takes imu_warp's <g>_frames.npz, moved by join_halves' transform if given.
--preview 0,9,20 writes still frames at those seconds (reports/fly_<s>.jpg) instead of the video.
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "TBB")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from .fly_check import Occupancy  # noqa: E402
from .model_io import read_ply  # noqa: E402
from .split_export import write_ply  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def look_rot(eye, target, up=(0, 0, 1)):
    """World -> camera rotation (rows: right, down, forward)."""
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6:
        r = np.cross(f, (0, 1, 0))
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.stack([r, d, f])


class Splatter:
    def __init__(self, xyz, rgb, w, h):
        self.p = torch.tensor(xyz, dtype=torch.float32, device=DEV)
        self.c = torch.tensor(rgb, dtype=torch.float32, device=DEV) / 255.0
        self.w, self.h = w, h

    def render(self, eye, R, fov_deg, mask=None, world_size=0.05, max_r=4, fog=0.0, bg=0.0):
        w, h = self.w, self.h
        f = 0.5 * w / np.tan(np.radians(fov_deg) / 2)
        Rt = torch.tensor(R, dtype=torch.float32, device=DEV)
        e = torch.tensor(eye, dtype=torch.float32, device=DEV)
        p, c = (self.p, self.c) if mask is None else (self.p[mask], self.c[mask])
        q = (p - e) @ Rt.T
        z = q[:, 2]
        keep = z > 0.15
        q, z, c = q[keep], z[keep], c[keep]
        u = f * q[:, 0] / z + w / 2
        v = f * q[:, 1] / z + h / 2
        rad = torch.clamp(f * world_size / z, 0.6, max_r)
        ok = (u > -max_r) & (u < w + max_r) & (v > -max_r) & (v < h + max_r)
        u, v, z, c, rad = u[ok], v[ok], z[ok], c[ok], rad[ok]
        ids = torch.arange(len(z), device=DEV, dtype=torch.int64)
        zq = torch.clamp(z * 1000, 0, 2**30).to(torch.int64)  # mm depth
        key = (zq << 32) | ids
        buf = torch.full((h * w,), torch.iinfo(torch.int64).max, dtype=torch.int64, device=DEV)
        ui, vi = u.round().to(torch.int64), v.round().to(torch.int64)
        # points grouped by footprint radius: each group only visits the offsets it covers
        rbin = torch.floor(rad).to(torch.int64)
        for rb in rbin.unique().tolist():
            g = rbin == rb
            gu, gv, gk, gr = ui[g], vi[g], key[g], rad[g]
            for dy in range(-rb, rb + 1):
                for dx in range(-rb, rb + 1):
                    d = (dx * dx + dy * dy) ** 0.5
                    if d > rb + 1:
                        continue
                    m = gr >= d if d > 0 else torch.ones_like(gr, dtype=torch.bool)
                    x, y = gu[m] + dx, gv[m] + dy
                    inb = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                    buf.scatter_reduce_(0, (y[inb] * w + x[inb]), gk[m][inb], "amin")
        hit = buf != torch.iinfo(torch.int64).max
        img = torch.full((h * w, 3), bg, device=DEV)
        idx = buf[hit] & 0xFFFFFFFF
        col = c[idx]
        if fog > 0:
            col = col * torch.exp(-z[idx] / fog)[:, None]
        img[hit] = col
        return (img.reshape(h, w, 3).clamp(0, 1) * 255).byte().cpu().numpy()


def smooth_trail(x, sigma_m=2.0, step=0.05):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    S = np.arange(0, s[-1], step)
    xs = np.stack([np.interp(S, s, x[:, k]) for k in range(3)], 1)
    k = int(sigma_m / step * 3)
    g = np.exp(-0.5 * (np.arange(-k, k + 1) * step / sigma_m) ** 2)
    g /= g.sum()
    pad = np.pad(xs, ((k, k), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, j], g, "valid") for j in range(3)], 1), S, xs


def shortcut(P, radius=2.0, window_m=80.0, occ=None):
    """Remove out-and-back spurs: where the route comes back within radius of an earlier point
    after a detour, skip the detour (only if the two points see each other: no skipping through a wall)."""
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    out, i, n = [0], 0, len(P)
    while i < n - 1:
        j_hi = np.searchsorted(arc, arc[i] + window_m)
        cand = np.arange(i + 1, min(j_hi, n))
        far = cand[(np.linalg.norm(P[cand] - P[i], axis=1) < radius) & (arc[cand] - arc[i] > 3 * radius)]
        if occ is not None:
            far = np.array([j for j in far if los_frac(occ, P[i], P[j], 0.0) >= 1.0], int)
        i = int(far.max()) if len(far) else i + 1
        out.append(i)
    return P[out]


def chest_heights(path, xyz, every=0.5, cell=0.5, reach=1, chest=1.3, headroom=0.5):
    """Eye height ~ chest level: floor (low percentile of the points under the trail) + chest,
    kept below the ceiling. -> z per path sample."""
    key = lambda c: c[..., 0] * 1_000_003 + c[..., 1]
    cols = np.floor(xyz[:, :2] / cell).astype(np.int64)
    k = key(cols)
    o = np.argsort(k); ks, zs = k[o], xyz[o, 2]
    idx = np.arange(0, len(path), max(1, int(every / 0.05)))
    z = np.full(len(idx), np.nan)
    for n, i in enumerate(idx):
        c = np.floor(path[i, :2] / cell).astype(np.int64)
        zz = []
        for dx in range(-reach, reach + 1):
            for dy in range(-reach, reach + 1):
                kk = key(c + [dx, dy])
                a, b = np.searchsorted(ks, kk), np.searchsorted(ks, kk, "right")
                zz.append(zs[a:b])
        zz = np.concatenate(zz)
        pz = path[i, 2]
        below = zz[(zz < pz - 0.2) & (zz > pz - 6)]
        above = zz[(zz > pz + 0.2) & (zz < pz + 8)]
        if len(below) < 20:
            continue
        e = np.percentile(below, 20) + chest
        if len(above) >= 20:
            e = min(e, np.percentile(above, 10) - headroom)
        z[n] = e
    ok = np.isfinite(z)
    zf = np.interp(np.arange(len(path)), idx[ok], z[ok]) if ok.any() else path[:, 2].copy()
    sig = int(3.0 / 0.05) * 3
    g = np.exp(-0.5 * (np.arange(-sig, sig + 1) / (sig / 3)) ** 2); g /= g.sum()
    return np.convolve(np.pad(zf, sig, mode="edge"), g, "valid"), float(ok.mean())


def los_frac(occ, a, b, margin=0.35):
    """Share of the way from a (known open space) towards b that is free of surfaces, keeping margin m
    before the first one. 1 = b is in plain view of a."""
    v = b - a
    L = float(np.linalg.norm(v))
    if L < 0.1:
        return 1.0
    h = occ.hits(a, (v / L)[None], L, start=0.1)[0]
    return 1.0 if not np.isfinite(h) else max(0.0, h - margin) / L


def keep_in_view(path, anchor, occ, every=0.25, win=1.5, sigma=1.0, iters=4):
    """Pull the eye back towards the operator's own camera position (anchor, open space by definition)
    wherever a surface lies between them: the eye then never ends up behind a wall or under the floor.
    Pull factors are min-filtered over +-win m and smoothed over sigma m, repeated until all is in view."""
    step = max(1, int(every / 0.05))
    idx = np.arange(0, len(path), step)
    out = path.copy()
    for it in range(iters):
        lam = np.array([los_frac(occ, anchor[i], out[i]) for i in idx])
        nbad = int((lam < 1).sum())
        print(f"  line of sight pass {it + 1}: {nbad}/{len(idx)} samples hidden from the operator position", flush=True)
        if nbad == 0:
            break
        w = int(win / every)
        lm = np.array([lam[max(0, j - w):j + w + 1].min() for j in range(len(lam))])
        s_ = sigma / every; r = int(3 * s_)
        g = np.exp(-0.5 * (np.arange(-r, r + 1) / s_) ** 2); g /= g.sum()
        lm = np.minimum(lm, np.convolve(np.pad(lm, r, mode="edge"), g, "valid"))
        f = np.interp(np.arange(len(path)), idx, lm)
        out = anchor + f[:, None] * (out - anchor)
    return out


def lead_in_dir(occ, p0, back, want=6.0):
    """Direction for the straight lead-in that ends at the route start p0: the one closest to `back`
    (reverse of the start heading) with a free view of at least `want` m; else the most open one nearby."""
    best = None
    for dyaw in np.radians([0, 10, -10, 20, -20, 30, -30, 45, -45, 60, -60, 90, -90]):
        for el in np.radians([0, 10, 20, 35, 50, 70]):
            yaw = np.arctan2(back[1], back[0]) + dyaw
            d = np.array([np.cos(yaw) * np.cos(el), np.sin(yaw) * np.cos(el), np.sin(el)])
            h = occ.hits(p0, d[None], want + 1.0, start=0.1)[0]
            free = want + 1.0 if not np.isfinite(h) else h
            if free >= want + 0.5:
                return d, want
            if best is None or free > best[1]:
                best = (d, free)
    return best[0], max(1.0, best[1] - 0.5)


def clear_path(path, zc, xyz, every=0.5, z_lo=-1.6, z_hi=0.3, side=0.5, want=0.9, k=5, sigma=1.5, occ=None, anchor=None):
    """Move the eye where there is room: per `every` m pick the offset (z_lo..z_hi m from the operator's
    own camera height, +-side m sideways) farthest from the cloud (k-th neighbour, so stray points do
    not count), preferring chest height (zc) whenever the clearance there is >= want. Offsets are
    smoothed over sigma m. -> new path, clearance per sample (m) and sample indices."""
    import open3d as o3d  # optional dependency (MIT), only needed here
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz)).voxel_down_sample(0.05)
    kd = o3d.geometry.KDTreeFlann(pc)

    def clr(p):
        return np.sqrt(kd.search_knn_vector_3d(p, k)[2][-1])
    step = max(1, int(every / 0.05))
    idx = np.arange(0, len(path), step)
    tang = np.gradient(path, axis=0); tang[:, 2] = 0
    sd = np.cross(tang, [0, 0, 1]); sd /= np.maximum(np.linalg.norm(sd, axis=1, keepdims=True), 1e-9)
    oz_c = np.arange(z_lo, z_hi + 1e-6, 0.1)
    ol_c = np.arange(-side, side + 1e-6, 0.1)
    dz, dl = np.zeros(len(idx)), np.zeros(len(idx))
    for n, i in enumerate(idx):
        best = -1e9
        base = path[i].copy(); base[2] = zc[i]
        seen = (lambda p: True) if occ is None else (lambda p: los_frac(occ, anchor[i], p, 0.3) >= 1.0)
        if clr(base) >= want and seen(base):  # chest height is clear (and not behind a surface): keep it
            dz[n] = zc[i] - path[i, 2]
            continue
        for oz in oz_c:
            for ol in ol_c:
                p = path[i] + [0, 0, oz] + ol * sd[i]
                if not seen(p):
                    continue
                sc = min(clr(p), want) - 0.05 * abs(path[i, 2] + oz - zc[i]) - 0.05 * abs(ol)
                if sc > best:
                    best, dz[n], dl[n] = sc, oz, ol
    s = sigma / every
    r = int(3 * s)
    g = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2); g /= g.sum()
    dz = np.convolve(np.pad(dz, r, mode="edge"), g, "valid")
    dl = np.convolve(np.pad(dl, r, mode="edge"), g, "valid")
    k_ = np.arange(len(path))
    out = path + np.interp(k_, idx, dz)[:, None] * [0, 0, 1] + np.interp(k_, idx, dl)[:, None] * sd
    c = np.array([clr(out[i]) for i in idx])
    return out, c, idx


def smooth_angle(a, sigma_n):
    k = int(sigma_n * 3)
    g = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma_n) ** 2); g /= g.sum()
    return np.convolve(np.pad(a, k, mode="edge"), g, "valid")


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)




def load_frames(ws: Path, specs: list[str]):
    """-> {vid: (n,3) metric centres in frame order}"""
    out = {}
    for spec in specs:
        npz, _, js = spec.partition(":")
        d = np.load(ws / npz)
        X = d["xyz"].astype(np.float64)
        if js:
            T = np.array(json.loads((ws / js).read_text())["transform_move_to_base"])
            X = X @ T[:3, :3].T + T[:3, 3]
        for v in np.unique(d["vid"]):
            m = d["vid"] == v
            out[str(v)] = X[m][np.argsort(d["frame"][m])]
    return out


def route_full(trails: dict, start_vid: str, links: list[str], same_place=1.0, max_step=3.0):
    """Shortest path through the trail network from the start of start_vid to the farthest node."""
    names = sorted(trails)
    P = np.vstack([trails[v] for v in names])
    off = np.cumsum([0] + [len(trails[v]) for v in names])
    first = {v: off[i] for i, v in enumerate(names)}
    last = {v: off[i + 1] - 1 for i, v in enumerate(names)}
    clip = np.repeat(np.arange(len(names)), np.diff(off))
    adj = [[] for _ in range(len(P))]

    def add(i, j):
        w = float(np.linalg.norm(P[i] - P[j]))
        adj[i].append((j, w)); adj[j].append((i, w))
    for i in range(len(P) - 1):
        if clip[i] == clip[i + 1] and np.linalg.norm(P[i + 1] - P[i]) < max_step:
            add(i, i + 1)
    for i0 in range(0, len(P), 2000):
        D = np.linalg.norm(P[i0:i0 + 2000, None] - P[None], axis=2)
        for a_, b_ in zip(*np.nonzero(D < same_place)):
            i = i0 + a_
            if clip[i] != clip[b_] and i < b_:
                add(i, b_)
    for ln in links:
        va, vb = ln.split("=")
        add(last[va], first[vb])
    src = first[start_vid]
    dist = np.full(len(P), np.inf); prev = np.full(len(P), -1); dist[src] = 0
    h = [(0.0, src)]
    while h:
        dd, i = heapq.heappop(h)
        if dd > dist[i]:
            continue
        for j, w in adj[i]:
            if dd + w < dist[j]:
                dist[j] = dd + w; prev[j] = i; heapq.heappush(h, (dd + w, j))
    for ci, v in enumerate(names):
        dv = dist[clip == ci]
        if np.isfinite(dv).any():
            k = int(np.nanargmax(np.where(np.isfinite(dv), dv, -1)))
            print(f"  farthest in {v}: {dv[k]:.0f} m at frame #{k}/{len(dv)}", flush=True)
    end = int(np.argmax(np.where(np.isfinite(dist), dist, -1)))
    path = [end]
    while path[-1] != src:
        path.append(prev[path[-1]])
    path = path[::-1]
    seq = []
    for i in path:
        if not seq or seq[-1][0] != names[clip[i]]:
            seq.append([names[clip[i]], 0])
        seq[-1][1] += 1
    print("route:", " -> ".join(f"{v} ({n})" for v, n in seq), flush=True)
    print(f"route ends in {names[clip[end]]} frame #{end - off[clip[end]]}/{off[clip[end] + 1] - off[clip[end]]}, "
          f"network distance {dist[end]:.0f} m", flush=True)
    return P[path]


def speed_profile(L, v, acc_t, dec_t, fps):
    """-> s(t) samples at fps: accelerate over acc_t, cruise at v, decelerate over dec_t; covers L."""
    # smoothstep ramps: distance covered in a ramp of time T at peak v is v*T/2
    cruise = max(0.0, (L - v * (acc_t + dec_t) / 2) / v)
    tot = acc_t + cruise + dec_t
    t = np.arange(0, tot + 1 / fps, 1 / fps)
    vel = v * np.minimum(ease(t / acc_t), ease((tot - t) / dec_t))
    s = np.r_[0, np.cumsum((vel[1:] + vel[:-1]) / 2 / fps)]
    return s * (L / s[-1]), tot


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--cloud", required=True)
    ap.add_argument("--frames", required=True, action="append")
    ap.add_argument("--vid", help="ride along this clip's trail")
    ap.add_argument("--route", choices=["clip", "full"], default="clip")
    ap.add_argument("--start-vid")
    ap.add_argument("--link", action="append", default=[], help="vidA=vidB: bridge end of A to start of B")
    ap.add_argument("--same-place", type=float, default=1.0)
    ap.add_argument("--end", choices=["look", "hold"], default="look")
    ap.add_argument("--speed", type=float, default=2.55, help="ride speed, m/s")
    ap.add_argument("--turn", type=float, default=8.0, help="hold mode: duration of the final 180 deg turn, s")
    ap.add_argument("--orbit", type=float, default=16, help="orbit duration, s")
    ap.add_argument("--descent", type=float, default=6)
    ap.add_argument("--look", type=float, default=14, help="look-around duration, s")
    ap.add_argument("--hold", type=float, default=5)
    ap.add_argument("--fade", type=float, default=None, help="fade to black at the end, s (default 2 look / 1.5 hold; 0 = hard cut)")
    ap.add_argument("--trail", default=None, help="all-trail PLY for the overview ceiling cut (default <cloud>_trail.ply)")
    ap.add_argument("--out", default="exports/demo.mp4")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--ceiling", type=float, default=1.2, help="overview: drop points this far above the nearest trail point")
    ap.add_argument("--noise-voxel", type=float, default=0.3, help="m; voxels with fewer points are dropped")
    ap.add_argument("--noise-min", type=int, default=4)
    ap.add_argument("--preview", default=None)
    ap.add_argument("--ss", type=int, default=1, help="supersampling: render at ss x size, average down")
    ap.add_argument("--fog", type=float, default=14.0, help="inside: brightness halves every ~0.7*fog m")
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--preset", default="slow", help="x264 preset (medium keeps up with 4K)")
    ap.add_argument("--no-clear", action="store_true", help="keep chest height, skip the clearance search")
    ap.add_argument("--smooth", type=float, default=0.0,
                    help="final smoothing of the eye path, sigma in m (0 = off); smoother flight, may graze walls")
    ap.add_argument("--gaze-smooth", type=float, default=4.0, help="smoothing of the view heading along the route, sigma in m")
    ap.add_argument("--style", choices=["points", "wire"], default="points")
    ap.add_argument("--mesh", help="wire style: mesh PLY (pc360.wire_mesh)")
    ap.add_argument("--overview-mesh", help="wire style: coarse mesh for the overview (default <mesh>_overview.ply)")
    ap.add_argument("--wire-gain", type=float, default=1.4)
    a = ap.parse_args(argv)
    W, H = map(int, a.size.split("x"))
    ws = a.work
    xyz, rgb = read_ply(ws / a.cloud)
    T, _ = read_ply(ws / (a.trail or a.cloud.replace(".ply", "_trail.ply")))
    Tt = torch.tensor(T, dtype=torch.float32, device=DEV)
    nn = np.concatenate([torch.cdist(torch.tensor(xyz[i:i + 200000], dtype=torch.float32, device=DEV), Tt)
                         .argmin(1).cpu().numpy() for i in range(0, len(xyz), 200000)])
    low = xyz[:, 2] < T[nn, 2] + a.ceiling
    # drop isolated points (sparse-model noise reads as stars inside the cave)
    vox = np.floor(xyz / a.noise_voxel).astype(np.int64)
    _, inv, cnt = np.unique(vox, axis=0, return_inverse=True, return_counts=True)
    keep = cnt[inv.ravel()] >= a.noise_min
    print(f"noise filter: kept {keep.sum()}/{len(xyz)} points", flush=True)
    xyz, rgb, low = xyz[keep], rgb[keep], low[keep]
    rgb = np.clip(rgb.astype(np.float32) * 1.2 + 8, 0, 255).astype(np.uint8)
    SS = max(1, a.ss)
    if a.style == "points":
        sp = Splatter(xyz, rgb, W * SS, H * SS)
        low_t = torch.tensor(low, device=DEV)
    else:
        import open3d as o3d
        from .render_wire import WireRenderer
        mp = ws / a.mesh
        m_in = o3d.io.read_triangle_mesh(str(mp))
        m_ov = o3d.io.read_triangle_mesh(str(ws / a.overview_mesh) if a.overview_mesh
                                         else str(mp.with_name(mp.stem + "_overview.ply")))
        wr_in = WireRenderer(m_in.vertices, m_in.triangles, W * SS, H * SS)
        wr_ov = WireRenderer(m_ov.vertices, m_ov.triangles, W * SS, H * SS)
        Vo, Fo = np.asarray(m_ov.vertices), np.asarray(m_ov.triangles)
        cen = Vo[Fo].mean(1)
        nno = torch.cdist(torch.tensor(cen, dtype=torch.float32, device=DEV), Tt).argmin(1).cpu().numpy()
        ov_mask = torch.tensor(cen[:, 2] < T[nno, 2] + a.ceiling, device=DEV)
        print(f"wire: {len(m_in.triangles)} triangles inside, {len(Fo)} overview "
              f"({int(ov_mask.sum())} below the ceiling cut)", flush=True)

    trails = load_frames(ws, a.frames)
    if a.route == "full":
        raw = route_full(trails, a.start_vid or a.vid, a.link, a.same_place)
    else:
        raw = trails[a.vid]
    occ = Occupancy(xyz, vox=0.2, min_pts=2, dilate=1)  # surfaces, for line-of-sight tests
    raw = shortcut(raw, occ=occ)
    path, S, anchor = smooth_trail(raw, sigma_m=3.0)
    zc, cov = chest_heights(path, xyz)
    print(f"chest height: floor found under {100 * cov:.0f}% of the route; mean lift {np.mean(zc - path[:, 2]):+.2f} m",
          flush=True)
    if a.no_clear:
        path[:, 2] = zc
    else:
        path, clr, cidx = clear_path(path, zc, xyz, occ=occ, anchor=anchor)
        print("clearance along route: min %.2f m, p5 %.2f, median %.2f; mean eye vs chest height %+.2f m"
              % (clr.min(), *np.percentile(clr, [5, 50]), np.mean(path[:, 2] - zc)), flush=True)
        for j in np.argsort(clr)[:8]:
            if clr[j] < 0.3:
                print(f"  tight: {cidx[j] * 0.05:.0f} m along the route, {clr[j]:.2f} m to the nearest surface", flush=True)
    path = keep_in_view(path, anchor, occ)
    if a.smooth > 0:
        path = smooth_trail(path, sigma_m=a.smooth)[0]
    path = smooth_trail(path, sigma_m=0.05)[0]  # uniform 0.05 m steps along the final path
    L = (len(path) - 1) * 0.05
    t_end = (path[-1] - path[-int(4 / 0.05)]); t_end /= np.linalg.norm(t_end)
    t_start = (path[int(4 / 0.05)] - path[0]); t_start /= np.linalg.norm(t_start)
    d_in, LEAD = lead_in_dir(occ, path[0], -t_start)
    print(f"lead-in: {LEAD:.1f} m, {np.degrees(np.arccos(np.clip(d_in @ -t_start, -1, 1))):.0f} deg off the reverse start heading",
          flush=True)

    def at(s):
        """path point at arc length s, extended straight beyond both ends"""
        if s < 0:
            return path[0] - d_in * s
        if s > L:
            return path[-1] + t_end * (s - L)
        x = min(s / 0.05, len(path) - 1.0)
        i = min(int(x), len(path) - 2)
        return path[i] + (x - i) * (path[i + 1] - path[i])  # interpolated: no 0.05 m stepping

    # gaze: heading = mean direction 2..10 m ahead, smoothed along the route; gentle pitch
    st = int(1 / 0.05)
    gd = np.zeros((len(path), 3))
    for m in range(2, 11):
        j = np.minimum(np.arange(len(path)) + m * st, len(path) - 1)
        d = path[j] - path
        n = np.linalg.norm(d, axis=1, keepdims=True)
        gd += np.where(n > 1e-6, d / np.maximum(n, 1e-6), 0)
    gd[-st * 2:] = gd[-st * 2 - 1]
    yaw_s = smooth_angle(np.unwrap(np.arctan2(gd[:, 1], gd[:, 0])), a.gaze_smooth / 0.05)
    pit_s = smooth_angle(np.clip(np.arctan2(gd[:, 2], np.linalg.norm(gd[:, :2], axis=1)), -0.35, 0.35), a.gaze_smooth / 0.05)
    s_ride, t_ride = speed_profile(L + LEAD, a.speed, 3.0, 8.0, a.fps)
    s_ride -= LEAD
    tA = a.orbit
    tB = tA + a.descent
    tC = tB + t_ride
    fade = a.fade if a.fade is not None else (2.0 if a.end == "look" else 1.5)
    t_turn0 = tC - 1.5  # hold mode: 180 deg turn that starts as the ride comes to rest
    total = tC + a.look if a.end == "look" else t_turn0 + a.turn + a.hold + fade
    print(f"ride {L:.0f} m, {t_ride:.1f} s; video {total:.1f} s", flush=True)

    # overview orbit: fixed target, constant distance that fits the map from every side
    lo, hi = np.percentile(xyz, 0.5, 0), np.percentile(xyz, 99.5, 0)
    ctr = (lo + hi) / 2
    inbox = np.all((xyz >= lo) & (xyz <= hi), axis=1)
    sample = xyz[inbox][:: max(1, inbox.sum() // 20000)]
    pitch, fov_o = np.radians(48), 50.0
    fpx = 0.5 * W / np.tan(np.radians(fov_o) / 2)
    head0 = np.arctan2(t_start[1], t_start[0])
    yaw_end = head0 + np.pi  # orbit ends behind the route start, looking along it

    def odir(yaw):
        return np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])

    def need(yaw, dist):
        e = ctr + dist * odir(yaw)
        q = (sample - e) @ look_rot(e, ctr).T
        q = q[q[:, 2] > 1]
        u, v = fpx * q[:, 0] / q[:, 2], fpx * q[:, 1] / q[:, 2]
        return max(2 * np.abs(u).max() / W, 2 * np.abs(v).max() / H)
    dist_o = np.max(hi[:2] - lo[:2])
    for _ in range(8):
        dist_o *= max(need(y, dist_o) for y in np.linspace(0, 2 * np.pi, 24, endpoint=False)) / 0.98

    def overview(t):
        yaw = yaw_end - 2 * np.pi * (1 - ease(t / tA) if t < tA else 0)
        return ctr + dist_o * odir(yaw), ctr.copy()

    eye_in = at(-LEAD)

    def ride_gaze(s):
        x = float(np.clip(s / 0.05, 0, len(path) - 1))
        i = min(int(x), len(path) - 2); w = x - i
        yaw_i, pit_i = (1 - w) * yaw_s[i] + w * yaw_s[i + 1], (1 - w) * pit_s[i] + w * pit_s[i + 1]
        return 6.0 * np.array([np.cos(yaw_i) * np.cos(pit_i), np.sin(yaw_i) * np.cos(pit_i), np.sin(pit_i)])

    def camera(t):
        """-> eye, target, fov, overview blend (1 = ceiling cut)"""
        if t < tA:
            e, g = overview(t)
            return e, g, fov_o, 1.0
        if t < tB:
            u = ease((t - tA) / a.descent)
            e0, g0 = overview(tA)
            e = (1 - u) * e0 + u * eye_in
            e[2] += np.sin(u * np.pi) * 5
            g = (1 - u) * g0 + u * (eye_in + ride_gaze(-LEAD))
            return e, g, fov_o + u * (80 - fov_o), 1 - ease((u - 0.5) * 2)
        i = min(int(round((t - tB) * a.fps)), len(s_ride) - 1)  # round: int() of 0.9999 repeated frames
        s = s_ride[i]
        e = at(s)
        gz = ride_gaze(s)
        if a.end == "look":
            # yaw turn that starts while still slowing down: angular speed ramps from 0, ends at 360 deg
            t0 = tC - 3.0
            u = np.clip((t - t0) / (tC + a.look - 2.5 - t0), 0, 1)
            ang = 2 * np.pi * ease(u)
            c, sn = np.cos(ang), np.sin(ang)
            gz = np.array([c * gz[0] - sn * gz[1], sn * gz[0] + c * gz[1], gz[2]])
            gz[2] += 0.12 * np.linalg.norm(gz[:2]) * np.sin(u * np.pi)
        else:
            u = np.clip((t - t_turn0) / a.turn, 0, 1)
            ang = np.pi * ease(u)
            c, sn = np.cos(ang), np.sin(ang)
            gz = np.array([c * gz[0] - sn * gz[1], sn * gz[0] + c * gz[1], gz[2] * (1 - u)])
        return e, e + gz, 80.0, 0.0

    def draw(e, R, fv, over):
        if a.style == "points":
            if over:
                return sp.render(e, R, fv, mask=low_t, world_size=0.15, max_r=2 * SS, fog=0).astype(np.float32)
            return sp.render(e, R, fv, world_size=0.08, max_r=5 * SS, fog=a.fog).astype(np.float32)
        if over:
            g = wr_ov.render(e, R, fv, fog=0, max_z=1e4, tri_mask=ov_mask, gain=a.wire_gain)
        else:
            g = wr_in.render(e, R, fv, fog=a.fog, max_z=120, gain=a.wire_gain)
        return np.repeat((g * 255).cpu().numpy()[:, :, None], 3, axis=2)

    def frame(t):
        e, g, fv, blend = camera(t)
        R = look_rot(e, g)
        if blend >= 1:
            img = draw(e, R, fv, True)
        elif blend <= 0:
            img = draw(e, R, fv, False)
        else:
            img = blend * draw(e, R, fv, True) + (1 - blend) * draw(e, R, fv, False)
        if SS > 1:
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        f = 1 - ease((t - (total - fade)) / fade) if fade > 0 else 1.0
        return np.clip(img * min(f, 1.0), 0, 255).astype(np.uint8)

    # the camera path, for checks in CloudCompare and for re-rendering the same flight
    n = int(round(total * a.fps))
    cams = [camera(i / a.fps) for i in range(n)]
    stem = Path(a.out).stem
    np.savez(ws / "exports" / f"{stem}_path.npz", t=np.arange(n) / a.fps, eye=np.array([c[0] for c in cams]),
             target=np.array([c[1] for c in cams]), fov=np.array([c[2] for c in cams]),
             overview=np.array([c[3] for c in cams]), route=path)
    write_ply(ws / "exports" / f"{stem}_path.ply", path[::4], np.tile([255, 60, 0], (len(path[::4]), 1)))

    if a.preview:
        for s in map(float, a.preview.split(",")):
            out = ws / "reports" / f"fly_{s:g}.jpg"
            cv2.imwrite(str(out), cv2.cvtColor(frame(s), cv2.COLOR_RGB2BGR))
            print(out)
        return 0
    out = ws / a.out
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-crf", str(a.crf),
                           "-preset", a.preset, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                          stdin=subprocess.PIPE)
    t0 = time.time()
    for i in range(n):
        ff.stdin.write(frame(i / a.fps).tobytes())
        if i % 300 == 0:
            el = time.time() - t0
            print(f"frame {i}/{n}  {el / 60:.0f} min" + (f", ~{el / i * (n - i) / 60:.0f} min left" if i else ""),
                  flush=True)
    ff.stdin.close()
    ff.wait()
    print(out)
    return ff.returncode


if __name__ == "__main__":
    raise SystemExit(main())
