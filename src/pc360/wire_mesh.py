"""Triangle mesh of a (dense) metric cloud for wireframe videos (Open3D, MIT).

The cloud is cut into XY tiles (with a margin). Per tile: voxel thinning, outlier removal, normals
oriented toward the nearest camera-trail point (the cave interior), screened Poisson, trimming of
invented surface (low Poisson density, far from any measured point, long edges), crop to the tile core.
The tiles are joined and simplified by vertex clustering on one global grid (even ~--edge triangles,
seamless across tiles); long edges and small islands are dropped. A second, coarse mesh
(--overview-edge) is written for the overview orbit.

Hole filling (--fill-dist D, for wireframe videos only): Poisson's interpolated surface is kept up to D m from the
nearest measured point instead of being trimmed, except within --clear m of the trail / a camera path (--clear-path,
flythrough's <video>_path.npz) and inside --open cylinders "x,y,zmin,r" (e.g. an entrance shaft open to the sky).

Usage (two halves joined by join_halves):
    python -m pc360.wire_mesh --work data/work/<ws> --cloud exports/metric_0/dense_joined.ply
        --frames exports/metric_0/west_frames.npz
        --frames exports/metric_0/east_frames.npz:reports/join_joined.json
        --out exports/metric_0/wire.ply      (+ wire_overview.ply)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "TBB")

import numpy as np  # noqa: E402
import open3d as o3d  # noqa: E402

from .flythrough import load_frames  # noqa: E402


def max_edge(V, F):
    return np.linalg.norm(V[F] - V[F[:, [1, 2, 0]]], axis=2).max(1)


def mesh_tile(P, trail_kd, trail, cell, voxel, fill=None):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc = pc.voxel_down_sample(voxel)
    pc, _ = pc.remove_statistical_outlier(20, 2.0)
    if len(pc.points) < 1000:
        return None
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=5 * voxel, max_nn=40))
    X, N = np.asarray(pc.points), np.asarray(pc.normals)
    _, idx = trail_kd.query(X)
    flip = np.sum((trail[idx] - X) * N, 1) < 0
    N[flip] *= -1
    pc.normals = o3d.utility.Vector3dVector(N)
    ext = float(np.max(X.max(0) - X.min(0)))
    depth = int(np.clip(np.ceil(np.log2(ext / cell)), 6, 12))
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth, linear_fit=True)
    dens = np.asarray(dens)
    V = np.asarray(mesh.vertices)
    kd = o3d.geometry.KDTreeFlann(pc)
    dist = np.array([np.sqrt(kd.search_knn_vector_3d(v, 1)[2][0]) for v in V])
    measured = dist <= 3 * voxel + 0.03
    if fill is None:
        mesh.remove_vertices_by_mask((dens < np.quantile(dens, 0.04)) | ~measured)
    else:
        bad = (dist > fill["dist"]) | (~measured & (fill["near"](V) < fill["clear"]))
        for x, y, z0, r in fill["open"]:
            bad |= ~measured & (np.hypot(V[:, 0] - x, V[:, 1] - y) < r) & (V[:, 2] > z0)
        mesh.remove_vertices_by_mask(bad)
    F = np.asarray(mesh.triangles)
    mesh.remove_triangles_by_mask(max_edge(np.asarray(mesh.vertices), F) > 8 * cell)
    mesh.remove_unreferenced_vertices()
    return mesh, depth


class TrailKD:
    """Nearest trail point (trail is small: brute force in blocks)."""

    def __init__(self, T):
        self.T = T

    def query(self, X, block=20000):
        idx = np.empty(len(X), np.int64)
        Tt = self.T
        tt = (Tt ** 2).sum(1)
        for i in range(0, len(X), block):
            x = X[i:i + block]
            d = (x ** 2).sum(1)[:, None] - 2 * x @ Tt.T + tt[None]
            idx[i:i + block] = d.argmin(1)
        return None, idx


def simplify(mesh, edge, max_e, min_island):
    s = mesh.simplify_vertex_clustering(edge, o3d.geometry.SimplificationContraction.Average)
    s.remove_degenerate_triangles(); s.remove_duplicated_triangles(); s.remove_non_manifold_edges()
    s.remove_unreferenced_vertices()
    s.remove_triangles_by_mask(max_edge(np.asarray(s.vertices), np.asarray(s.triangles)) > max_e)
    s.remove_unreferenced_vertices()
    cl, cnt, _ = s.cluster_connected_triangles()
    cl, cnt = np.asarray(cl), np.asarray(cnt)
    s.remove_triangles_by_mask(cnt[cl] < min_island)
    s.remove_unreferenced_vertices()
    return s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--cloud", required=True)
    ap.add_argument("--frames", required=True, action="append")
    ap.add_argument("--tile", type=float, default=40.0, help="tile size, m")
    ap.add_argument("--margin", type=float, default=3.0)
    ap.add_argument("--voxel", type=float, default=0.03, help="thinning before Poisson, m")
    ap.add_argument("--cell", type=float, default=0.045, help="target Poisson cell, m")
    ap.add_argument("--edge", type=float, default=0.35, help="wireframe triangle size, m")
    ap.add_argument("--overview-edge", type=float, default=1.5)
    ap.add_argument("--fill-dist", type=float, default=0, help="keep interpolated surface up to this far from data, m")
    ap.add_argument("--clear", type=float, default=0.8, help="fill: no interpolated surface this close to trail/path, m")
    ap.add_argument("--clear-path", action="append", default=[], help="fill: flythrough <video>_path.npz (eye)")
    ap.add_argument("--open", action="append", default=[], help='fill: keep open "x,y,zmin,r" (vertical cylinder)')
    ap.add_argument("--out", default="exports/metric_0/wire.ply")
    a = ap.parse_args(argv)
    ws = a.work
    t0 = time.time()
    pc = o3d.io.read_point_cloud(str(ws / a.cloud))
    X = np.asarray(pc.points)
    print(f"cloud {len(X)} points", flush=True)
    trail = np.vstack(list(load_frames(ws, a.frames).values()))
    _, keep = np.unique(np.floor(trail / 0.5).astype(np.int64), axis=0, return_index=True)
    trail = trail[np.sort(keep)]  # ~0.5 m spacing is plenty for orienting normals
    tkd = TrailKD(trail)
    fill = None
    if a.fill_dist > 0:
        keep_clear = [trail] + [np.load(ws / q)["eye"] for q in a.clear_path]
        C = np.vstack(keep_clear)
        _, k2 = np.unique(np.floor(C / 0.2).astype(np.int64), axis=0, return_index=True)
        ckd = o3d.geometry.KDTreeFlann(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(C[np.sort(k2)])))
        near = lambda V: np.array([np.sqrt(ckd.search_knn_vector_3d(v, 1)[2][0]) for v in V])  # noqa: E731
        fill = {"dist": a.fill_dist, "clear": a.clear, "near": near,
                "open": [tuple(map(float, o.split(","))) for o in a.open]}
    lo, hi = X[:, :2].min(0), X[:, :2].max(0)
    nx, ny = np.ceil((hi - lo) / a.tile).astype(int)
    parts, rep = [], []
    for i in range(nx):
        for j in range(ny):
            c0 = lo + np.array([i, j]) * a.tile
            c1 = c0 + a.tile
            m = np.all((X[:, :2] >= c0 - a.margin) & (X[:, :2] < c1 + a.margin), axis=1)
            if m.sum() < 5000:
                continue
            r = mesh_tile(X[m], tkd, trail, a.cell, a.voxel, fill)
            if r is None:
                continue
            mesh, depth = r
            V, F = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
            cen = V[F].mean(1)[:, :2]
            core = np.all((cen >= c0) & (cen < c1), axis=1)
            mesh.remove_triangles_by_mask(~core)
            mesh.remove_unreferenced_vertices()
            parts.append(mesh)
            rep.append({"tile": [i, j], "points": int(m.sum()), "depth": depth, "triangles": len(mesh.triangles)})
            print(f"tile {i},{j}: {m.sum()} pts, depth {depth}, {len(mesh.triangles)} tris  "
                  f"[{time.time() - t0:.0f} s]", flush=True)
    full = parts[0]
    for p in parts[1:]:
        full += p
    full.merge_close_vertices(1e-4)
    print(f"joined: {len(full.triangles)} tris, area {full.get_surface_area():.0f} m2", flush=True)
    out = ws / a.out
    wire = simplify(full, a.edge, 3 * a.edge, 50)
    o3d.io.write_triangle_mesh(str(out), wire)
    ov = simplify(full, a.overview_edge, 3 * a.overview_edge, 20)
    o3d.io.write_triangle_mesh(str(out.with_name(out.stem + "_overview.ply")), ov)
    el = max_edge(np.asarray(wire.vertices), np.asarray(wire.triangles))
    summary = {"cloud": a.cloud, "tiles": rep, "triangles": len(wire.triangles),
               "overview_triangles": len(ov.triangles), "edge_p50": float(np.median(el)),
               "area_m2": float(full.get_surface_area()), "seconds": round(time.time() - t0)}
    (ws / "reports" / (out.stem + "_mesh.json")).write_text(json.dumps(summary, indent=1))
    print(f"wrote {out} ({len(wire.triangles)} tris, median edge {np.median(el):.2f} m) and overview "
          f"({len(ov.triangles)} tris) in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
