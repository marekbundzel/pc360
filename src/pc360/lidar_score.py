"""Score trajectory variants against a lidar point cloud (cloud-to-cloud distances).

Two steps.

1. prepare: read the dense chunks of pc360.dense ONCE and keep every fused point in model coordinates
   with the frame that first saw it (like dense_merge), thinned to --voxel:
       python -m pc360.lidar_score prepare --work <ws> [--voxel 0.004 (model units)]  -> dense/model_points.npz

2. score: warp those points with each variant's per-frame transform (exactly dense_merge's
   p' = Cm[f] + S[f] (R[f] p - C[f]), then the join transform), register each cloud to the lidar and
   measure the distance of every point to the nearest lidar point.
       python -m pc360.lidar_score score --work <ws> --lidar <lidar.ply>
           --ref "ref=<npz>[:<join json>][+<npz>...]" --variant "win30=..." ...
           [--init-georef exports/georef/<name>.json | --init <4x4 json> | (none: FPFH + RANSAC)]
           [--out reports/lidar/<name>]

   Registration: the reference is registered by point-to-plane ICP at 0.5 / 0.2 / 0.1 m from the
   initial transform; each variant starts from the reference result and is registered the same way
   (rigid, "scale 1") and once more with a similarity (point-to-point ICP with scaling, "best scale"),
   so a variant is not penalised for one global scale error twice.
   Metrics (cloud -> lidar, our points at --eval-voxel): the capped mean (distances capped at --cover, so
   misplaced parts count fully and a variant cannot score well by fitting only part of the cave), and
   median, mean, p90, p95, share within
   0.1 / 0.25 / 0.5 / 1 m, all and for points within --cover m of the lidar (parts the scanner did not
   see would otherwise count as errors); per 20 m of route (each point belongs to its frame; route
   distance = cumulative reference trail per clip); completeness (lidar points near the reference
   trail that have one of our points within 0.25 m). Writes <out>.json, .md, _segments.csv and a top
   view of the reference error <out>_ref_top.jpg.

The lidar must be a PLY in metres (any frame; large UTM offsets are fine). Thin a big scan first, e.g. with
PDAL: readers.las -> filters.voxelcenternearestneighbor(cell=0.02) -> writers.ply.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "TBB")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import open3d as o3d  # noqa: E402

from .dense_merge import read_vis_first  # noqa: E402
from .model_io import read_ply  # noqa: E402

REG = o3d.pipelines.registration


# ---------------------------------------------------------------------------------------------- prepare
def voxel_first(xyz: np.ndarray, voxel: float) -> np.ndarray:
    """Indices of one point per voxel (the first)."""
    q = np.floor(xyz / voxel).astype(np.int64)
    q -= q.min(0)
    key = (q[:, 0] * 1_000_003 + q[:, 1]) * 1_000_033 + q[:, 2]
    _, idx = np.unique(key, return_index=True)
    return np.sort(idx)


def prepare(a) -> int:
    ws = a.work
    vids: dict[str, int] = {}
    P, V, F = [], [], []
    for d in sorted((ws / "dense").glob("chunk_*")):
        if not (d / "done").exists():
            continue
        t0 = time.time()
        xyz, _ = read_ply(d / "fused.ply")
        names = (d / "names.txt").read_text(encoding="utf-8").split("\n")
        img_vid = np.array([vids.setdefault(n.split("/")[0], len(vids)) if n else -1 for n in names])
        img_frame = np.array([int(re.search(r"frame_(\d+)", n).group(1)) if n else -1 for n in names])
        vis = read_vis_first(d / "fused.ply.vis", len(xyz))
        first = vis[:, 0]
        ok = first >= 0
        xyz, first = xyz[ok], first[ok]
        keep = voxel_first(xyz, a.voxel)
        P.append(xyz[keep].astype(np.float32)); V.append(img_vid[first[keep]].astype(np.int16))
        F.append(img_frame[first[keep]].astype(np.int32))
        print(f"[lidar_score] {d.name}: {len(ok)} -> {len(keep)} pts ({time.time() - t0:.0f} s)", flush=True)
    out = ws / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, xyz=np.concatenate(P), vid=np.concatenate(V), frame=np.concatenate(F),
             vid_names=np.array(sorted(vids, key=vids.get)), voxel=a.voxel)
    print(f"[lidar_score] {sum(len(p) for p in P)} points -> {out}", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------- warping
def load_frames(ws: Path, spec: str):
    """'<npz>[:<join>]+...' -> dict with per-frame arrays and a (vid, frame) -> row lookup."""
    keys, Cm, S, C, R, T, t = {}, [], [], [], [], [], []
    for part in spec.split("+"):
        npz, _, js = part.partition(":")
        d = np.load(ws / npz)
        tr = np.array(json.loads((ws / js).read_text())["transform_move_to_base"]) if js else np.eye(4)
        rot = d["rot"] if "rot" in d.files else np.repeat(d["level"][None], len(d["vid"]), 0)
        for v, f, cm, s, c, r, tt in zip(d["vid"], d["frame"], d["xyz"], d["scale"], d["model_xyz"], rot, d["t"]):
            keys[(str(v), int(f))] = len(Cm)
            Cm.append(cm); S.append(s); C.append(c); R.append(r); T.append(tr); t.append(tt)
    return dict(keys=keys, Cm=np.array(Cm), S=np.array(S), C=np.array(C), R=np.array(R), T=np.array(T), t=np.array(t))


def rows_for(fr: dict, vid_names, vid: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """Row of each point's frame; a frame missing in this variant -> nearest frame of the same clip."""
    rows = np.full(len(vid), -1)
    by_vid: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for (v, f), r in fr["keys"].items():
        by_vid.setdefault(v, ([], []))
        by_vid[v][0].append(f); by_vid[v][1].append(r)
    for vi, name in enumerate(vid_names):
        if name not in by_vid:
            continue
        fs, rs = np.array(by_vid[name][0]), np.array(by_vid[name][1])
        o = np.argsort(fs); fs, rs = fs[o], rs[o]
        sel = np.flatnonzero(vid == vi)
        j = np.clip(np.searchsorted(fs, frame[sel]), 1, len(fs) - 1)
        j -= (frame[sel] - fs[j - 1]) < (fs[j] - frame[sel])
        rows[sel] = rs[j]
    return rows


def warp(fr: dict, xyz: np.ndarray, rows: np.ndarray) -> np.ndarray:
    ok = rows >= 0
    f = rows[ok]
    p = np.einsum("nij,nj->ni", fr["R"][f], xyz[ok].astype(np.float64))
    p = fr["Cm"][f] + fr["S"][f, None] * (p - fr["C"][f])
    p = np.einsum("nij,nj->ni", fr["T"][f, :3, :3], p) + fr["T"][f, :3, 3]
    out = np.full((len(xyz), 3), np.nan)
    out[ok] = p
    return out


def route_distance(fr: dict) -> np.ndarray:
    """Cumulative trail length (m) per row, restarting for each clip (jumps over 10x median ignored)."""
    keys = sorted(fr["keys"])
    rows = np.array([fr["keys"][k] for k in keys])
    X = np.einsum("nij,nj->ni", fr["T"][rows, :3, :3], fr["Cm"][rows]) + fr["T"][rows, :3, 3]
    step = np.r_[0, np.linalg.norm(np.diff(X, axis=0), axis=1)]
    new = np.r_[True, [a[0] != b[0] for a, b in zip(keys[:-1], keys[1:])]]
    med = np.median(step[~new])
    step[new | (step > 10 * med)] = 0
    cum = np.zeros(len(rows))
    for i in range(1, len(rows)):
        cum[i] = 0 if new[i] else cum[i - 1] + step[i]
    out = np.zeros(len(fr["Cm"]))
    out[rows] = cum
    return out


# ---------------------------------------------------------------------------------------------- registration
def pcd(xyz: np.ndarray) -> o3d.geometry.PointCloud:
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(xyz[np.isfinite(xyz).all(1)])
    return p


def fpfh(p: o3d.geometry.PointCloud, v: float):
    d = p.voxel_down_sample(v)
    d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2 * v, max_nn=30))
    f = REG.compute_fpfh_feature(d, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * v, max_nn=100))
    return d, f


def global_init(src: o3d.geometry.PointCloud, dst: o3d.geometry.PointCloud, v: float = 0.5) -> np.ndarray:
    s, fs = fpfh(src, v)
    d, fd = fpfh(dst, v)
    r = REG.registration_ransac_based_on_feature_matching(
        s, d, fs, fd, True, 1.5 * v, REG.TransformationEstimationPointToPoint(False), 3,
        [REG.CorrespondenceCheckerBasedOnEdgeLength(0.9), REG.CorrespondenceCheckerBasedOnDistance(1.5 * v)],
        REG.RANSACConvergenceCriteria(400000, 0.999))
    print(f"[lidar_score] global init: fitness {r.fitness:.3f}, rmse {r.inlier_rmse:.3f}", flush=True)
    return r.transformation


def icp(src, dst_by_voxel: dict, T0: np.ndarray, scaling: bool = False,
        schedule=((0.5, 2.0), (0.2, 0.6), (0.1, 0.25))) -> tuple[np.ndarray, dict]:
    T = T0.copy()
    info = {}
    for v, maxd in schedule:
        s = src.voxel_down_sample(v)
        d = dst_by_voxel[v]
        if scaling:
            est = REG.TransformationEstimationPointToPoint(with_scaling=True)
        else:
            est = REG.TransformationEstimationPointToPlane(REG.TukeyLoss(k=maxd / 2))
        r = REG.registration_icp(s, d, maxd, T, est, REG.ICPConvergenceCriteria(max_iteration=60))
        T = r.transformation
        info[f"{v}"] = {"fitness": round(r.fitness, 4), "rmse": round(r.inlier_rmse, 4)}
    return T, info


def stats(dist: np.ndarray, cover: float) -> dict:
    d = dist[np.isfinite(dist)]
    out = {}
    for name, x in (("all", d), (f"within_{cover:g}m", d[d < cover])):
        if not len(x):
            continue
        out[name] = {"n": int(len(x)), "median": round(float(np.median(x)), 4), "mean": round(float(x.mean()), 4),
                     "p90": round(float(np.percentile(x, 90)), 4), "p95": round(float(np.percentile(x, 95)), 4)}
        for t in (0.1, 0.25, 0.5, 1.0):
            out[name][f"le_{t:g}"] = round(float((x <= t).mean()), 4)
    out["share_within_cover"] = round(float((d < cover).mean()), 4)
    out["capped_mean"] = round(float(np.minimum(d, cover).mean()), 4)  # main score: misses count as `cover`
    return out


def top_view(path: Path, xyz: np.ndarray, dist: np.ndarray, title: str, px: float = 0.1, vmax: float = 0.5):
    ok = np.isfinite(dist) & np.isfinite(xyz).all(1)
    xy, d = xyz[ok, :2], dist[ok]
    lo = xy.min(0)
    ij = ((xy - lo) / px).astype(int)
    W, H = ij.max(0) + 1
    img = np.full((H, W), np.nan, np.float32)
    o = np.argsort(d)  # worst on top
    img[H - 1 - ij[o, 1], ij[o, 0]] = d[o]
    m = np.isfinite(img)
    col = cv2.applyColorMap((np.clip(np.nan_to_num(img) / vmax, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    col[~m] = 255
    scale = min(1.0, 3000 / max(W, H))
    if scale < 1:
        col = cv2.resize(col, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
    cv2.putText(col, f"{title}  (colour 0..{vmax:g} m, {px:g} m/px)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.imwrite(str(path), col, [cv2.IMWRITE_JPEG_QUALITY, 90])


def score(a) -> int:
    ws = a.work
    mp = np.load(ws / a.model_points)
    xyz_m, vid, frame, vnames = mp["xyz"], mp["vid"].astype(np.int64), mp["frame"].astype(np.int64), [str(v) for v in mp["vid_names"]]
    t0 = time.time()
    lid = o3d.io.read_point_cloud(str(a.lidar))
    L = np.asarray(lid.points)
    shift = np.round(L.mean(0), 0)  # keep the numbers small (UTM)
    lid.points = o3d.utility.Vector3dVector(L - shift)
    lid = lid.voxel_down_sample(a.lidar_voxel)
    print(f"[lidar_score] lidar {len(L)} pts -> {len(lid.points)} at {a.lidar_voxel} m, shift {shift.tolist()} "
          f"({time.time() - t0:.0f} s)", flush=True)
    dst = {}
    for v in (0.5, 0.2, 0.1):
        d = lid.voxel_down_sample(v)
        d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3 * v, max_nn=30))
        dst[v] = d
    lid_tree_pts = lid

    rname, rspec = a.ref.split("=", 1)
    specs = [(rname, rspec)] + [tuple(v.split("=", 1)) for v in a.variant]
    ref = load_frames(ws, rspec)
    rref = rows_for(ref, vnames, vid, frame)
    route = route_distance(ref)
    seg_of_point = np.where(rref >= 0, (route[np.maximum(rref, 0)] // a.segment).astype(int), -1)
    clip_of_point = vid
    res = {"lidar": str(a.lidar), "shift": shift.tolist(), "model_points": str(a.model_points), "variants": {}}
    out = ws / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    seg_rows = {}
    T_ref = None
    for name, spec in specs:
        t1 = time.time()
        fr = ref if name == rname else load_frames(ws, spec)
        rows = rref if name == rname else rows_for(fr, vnames, vid, frame)
        P = warp(fr, xyz_m, rows)
        src = pcd(P)
        if T_ref is None:
            if a.init_georef:
                g = json.loads((ws / a.init_georef).read_text())
                T0 = np.array(g["transform_model_to_map"], float)
                T0[:3, 3] -= shift
            elif a.init:
                T0 = np.array(json.loads(Path(a.init).read_text())["matrix"], float)
                T0[:3, 3] -= shift
            else:
                T0 = global_init(src, dst[0.5])
        else:
            T0 = T_ref
        T, info = icp(src, dst, T0)
        if name == rname:
            T_ref = T
        Ts, info_s = icp(src, dst, T, scaling=True, schedule=((0.2, 0.6), (0.1, 0.25)))
        sc = float(np.cbrt(np.linalg.det(Ts[:3, :3])))
        r = {"icp": info, "transform_to_lidar": (T + np.r_[np.c_[np.zeros((3, 3)), shift], [[0, 0, 0, 0]]]).tolist(),
             "scale_factor": round(sc, 4), "icp_scaled": info_s}
        for tag, TT in (("scale_1", T), ("best_scale", Ts)):
            Q = pcd(P).transform(TT)
            keep = voxel_first(np.asarray(Q.points), a.eval_voxel)
            Qe = Q.select_by_index(keep.tolist())
            dist = np.asarray(Qe.compute_point_cloud_distance(lid_tree_pts))
            r[tag] = stats(dist, a.cover)
            if tag == "scale_1":
                okP = np.flatnonzero(np.isfinite(P).all(1))[keep]
                seg = {}
                key = clip_of_point[okP] * 100000 + seg_of_point[okP]
                for k in np.unique(key):
                    if k % 100000 == 99999 or seg_of_point[okP][key == k][0] < 0:
                        continue
                    dd = dist[key == k]
                    dd = dd[dd < a.cover]
                    if len(dd) >= 200:
                        seg[(vnames[k // 100000], int(k % 100000))] = float(np.median(dd))
                seg_rows[name] = seg
                if name == rname:
                    top_view(out.parent / f"{out.name}_ref_top.jpg", np.asarray(Qe.points), dist,
                             f"{name}: distance to lidar")
                    # completeness: lidar points within 5 m of our cloud's frames that have our point within 0.25 m
                    trail = pcd(np.einsum("nij,nj->ni", fr["T"][:, :3, :3], fr["Cm"]) + fr["T"][:, :3, 3]).transform(T)
                    dl = np.asarray(lid.compute_point_cloud_distance(trail))
                    near = lid.select_by_index(np.flatnonzero(dl < 5).tolist())
                    dc = np.asarray(near.compute_point_cloud_distance(Qe))
                    r["completeness"] = {"lidar_pts_within_5m_of_trail": int(len(dc)),
                                         "le_0.1": round(float((dc <= 0.1).mean()), 4),
                                         "le_0.25": round(float((dc <= 0.25).mean()), 4),
                                         "le_0.5": round(float((dc <= 0.5).mean()), 4)}
        r["seconds"] = round(time.time() - t1, 1)
        res["variants"][name] = r
        c1 = r["scale_1"].get(f"within_{a.cover:g}m", {})
        cb = r["best_scale"].get(f"within_{a.cover:g}m", {})
        print(f"[lidar_score] {name:16s} s=1: capped mean {r['scale_1']['capped_mean']:.3f} median "
              f"{c1.get('median', np.nan):.3f} p90 {c1.get('p90', np.nan):.3f} (cover "
              f"{r['scale_1']['share_within_cover'] * 100:.0f}%) | best s {sc:.4f}: capped mean "
              f"{r['best_scale']['capped_mean']:.3f} median {cb.get('median', np.nan):.3f} (cover "
              f"{r['best_scale']['share_within_cover'] * 100:.0f}%)  ({r['seconds']} s)", flush=True)
    (out.with_suffix(".json")).write_text(json.dumps(res, indent=1))
    cv = f"within_{a.cover:g}m"
    md = [f"| variant | capped mean @1 (m) | median @1 | p90 @1 | <= 0.25 m @1 | within {a.cover:g} m @1 | best scale |"
          f" capped mean @best | median @best | within {a.cover:g} m @best |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in res["variants"].items():
        c1, cb = r["scale_1"].get(cv, {}), r["best_scale"].get(cv, {})
        md.append(f"| {name} | {r['scale_1']['capped_mean']:.3f} | {c1.get('median', float('nan')):.3f} | "
                  f"{c1.get('p90', float('nan')):.3f} | {c1.get('le_0.25', float('nan')) * 100:.0f}% | "
                  f"{r['scale_1']['share_within_cover'] * 100:.0f}% | {r['scale_factor']:.4f} | "
                  f"{r['best_scale']['capped_mean']:.3f} | {cb.get('median', float('nan')):.3f} | "
                  f"{r['best_scale']['share_within_cover'] * 100:.0f}% |")
    (out.with_suffix(".md")).write_text("\n".join(md) + "\n", encoding="utf-8")
    allk = sorted(set().union(*[set(s) for s in seg_rows.values()]))
    with open(f"{out}_segments.csv", "w", encoding="utf-8") as f:
        f.write("clip,route_from_m," + ",".join(seg_rows) + "\n")
        for k in allk:
            f.write(f"{k[0]},{k[1] * a.segment:g}," + ",".join(
                f"{seg_rows[n][k]:.3f}" if k in seg_rows[n] else "" for n in seg_rows) + "\n")
    print(f"[lidar_score] -> {out}.json/.md/_segments.csv", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--voxel", type=float, default=0.004,
                   help="in MODEL units (our caves: 1 unit ~ 2-20 m; 0.004 ~ 1-8 cm)")
    p.add_argument("--out", default="dense/model_points.npz")
    s = sub.add_parser("score")
    s.add_argument("--work", type=Path, required=True)
    s.add_argument("--lidar", type=Path, required=True)
    s.add_argument("--model-points", default="dense/model_points.npz")
    s.add_argument("--ref", required=True)
    s.add_argument("--variant", action="append", default=[])
    s.add_argument("--init-georef", help="georef json: transform_model_to_map as the initial transform")
    s.add_argument("--init", help="json with a 4x4 'matrix' (model -> lidar)")
    s.add_argument("--lidar-voxel", type=float, default=0.03)
    s.add_argument("--eval-voxel", type=float, default=0.1)
    s.add_argument("--cover", type=float, default=1.0, help="points farther than this count as not seen by the lidar")
    s.add_argument("--segment", type=float, default=20.0)
    s.add_argument("--out", default="reports/lidar/scores")
    a = ap.parse_args(argv)
    return prepare(a) if a.cmd == "prepare" else score(a)


if __name__ == "__main__":
    raise SystemExit(main())
