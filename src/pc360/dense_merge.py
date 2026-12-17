"""Merge the dense chunks of pc360.dense into one levelled, metric (and joined) point cloud.

Every fused point is moved with the frame of the first image that saw it (fused.ply.vis), exactly
like pc360.imu_warp moves sparse points:  p' = Cm[f] + S[f] * (R @ p - model_xyz[f]),  then by the
join_halves transform if its group was moved. Each chunk is thinned to --chunk-voxel, the union to
--voxel, then Open3D statistical outlier removal.

Usage (two halves joined by join_halves):
    python -m pc360.dense_merge --work data/work/<ws>
        --frames exports/metric_0/west_frames.npz
        --frames exports/metric_0/east_frames.npz:reports/join_joined.json
        [--voxel 0.02] [--out exports/metric_0/dense_joined.ply]
(piece_warp frames carry a per-frame rotation "rot", used instead of the group's "level"):
    python -m pc360.dense_merge --work data/work/<ws> --frames exports/metric_0/pieces_frames.npz
        --out exports/metric_0/dense_pieces.ply
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "TBB")

import numpy as np  # noqa: E402
import open3d as o3d  # noqa: E402

from .model_io import read_ply  # noqa: E402


def read_vis_first(path: Path, n_pts: int, max_try: int = 4) -> np.ndarray:
    """-> (n, max_try) image indices from fused.ply.vis (-1 = none), first entries of each point."""
    a = np.fromfile(path, dtype="<u4")
    n = int(a[0]) | (int(a[1]) << 32)
    assert n == n_pts, (n, n_pts)
    out = np.full((n, max_try), -1, np.int64)
    pos = 2
    al = a.tolist()  # python ints: the walk is sequential (each count precedes its list)
    for i in range(n):
        k = al[pos]
        m = min(k, max_try)
        out[i, :m] = al[pos + 1:pos + 1 + m]
        pos += 1 + k
    return out


def load_frames(ws: Path, specs: list[str]):
    """-> key (vid, frame) -> row; arrays Cm, S, C (levelled model), R per row; T (4x4) per row."""
    keys, Cm, S, C, R, T = {}, [], [], [], [], []
    for spec in specs:
        npz, _, js = spec.partition(":")
        d = np.load(ws / npz)
        tr = np.array(json.loads((ws / js).read_text())["transform_move_to_base"]) if js else np.eye(4)
        rot = d["rot"] if "rot" in d.files else np.repeat(d["level"][None], len(d["vid"]), 0)  # piece_warp: per frame
        for v, f, cm, s, c, r in zip(d["vid"], d["frame"], d["xyz"], d["scale"], d["model_xyz"], rot):
            keys[(str(v), int(f))] = len(Cm)
            Cm.append(cm); S.append(s); C.append(c); R.append(r); T.append(tr)
    return keys, np.array(Cm), np.array(S), np.array(C), np.array(R), np.array(T)


def to_pcd(xyz, rgb):
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(xyz)
    p.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255)
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--frames", required=True, action="append")
    ap.add_argument("--chunk-voxel", type=float, default=0.01)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--nb", type=int, default=20)
    ap.add_argument("--std", type=float, default=2.0)
    ap.add_argument("--out", default="exports/metric_0/dense_joined.ply")
    a = ap.parse_args(argv)
    ws = a.work
    keys, Cm, S, C, R, T = load_frames(ws, a.frames)
    parts, rep = [], []
    for d in sorted((ws / "dense").glob("chunk_*")):
        if not (d / "done").exists():
            continue
        t0 = time.time()
        xyz, rgb = read_ply(d / "fused.ply")
        names = (d / "names.txt").read_text(encoding="utf-8").split("\n")
        row_of_img = np.array([keys.get((n.split("/")[0], int(re.search(r"frame_(\d+)", n).group(1))), -1)
                               for n in names])
        vis = read_vis_first(d / "fused.ply.vis", len(xyz))
        rows = np.where(vis >= 0, row_of_img[np.maximum(vis, 0)], -1)
        f = np.full(len(xyz), -1)
        for j in range(rows.shape[1]):
            f = np.where(f < 0, rows[:, j], f)
        ok = f >= 0
        xyz, rgb, f = xyz[ok], rgb[ok], f[ok]
        p = np.einsum("nij,nj->ni", R[f], xyz)
        p = Cm[f] + S[f, None] * (p - C[f])
        p = np.einsum("nij,nj->ni", T[f, :3, :3], p) + T[f, :3, 3]
        pc = to_pcd(p, rgb).voxel_down_sample(a.chunk_voxel)
        parts.append(pc)
        rep.append({"chunk": d.name, "fused": int(len(ok)), "unplaced": int((~ok).sum()), "kept": len(pc.points),
                    "s": round(time.time() - t0, 1)})
        print(f"[dense_merge] {d.name}: {len(ok)} pts, {int((~ok).sum())} without frame, {len(pc.points)} after "
              f"{a.chunk_voxel} m voxel ({rep[-1]['s']} s)", flush=True)
    if not parts:
        raise SystemExit("no finished chunks")
    allp = parts[0]
    for pc in parts[1:]:
        allp += pc
    n0 = len(allp.points)
    allp = allp.voxel_down_sample(a.voxel)
    n1 = len(allp.points)
    allp, _ = allp.remove_statistical_outlier(a.nb, a.std)
    out = ws / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(out), allp, write_ascii=False)
    ext = (np.asarray(allp.points).max(0) - np.asarray(allp.points).min(0)).round(1).tolist()
    summary = {"chunks": rep, "points_union": n0, "after_voxel": n1, "final": len(allp.points),
               "voxel_m": a.voxel, "extent_m": ext, "out": str(out)}
    (ws / "reports" / "dense_merge.json").write_text(json.dumps(summary, indent=1))
    print(f"[dense_merge] {n0} -> {n1} ({a.voxel} m voxel) -> {len(allp.points)} after outlier removal; "
          f"extent {ext} m -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
