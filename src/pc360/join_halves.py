"""Join two separately levelled + scaled groups (pc360.imu_warp) through a small bridging model.

When the big mapper cannot link two halves of a cave (e.g. a passage nobody filmed), a small
COLMAP model of only the bridging frames - the end of clip A (in the base group) and the start of
clip B (in the moved group) - fixes their relative pose. Its image names are
<prefix>_t<seconds>_v<view>.jpg (one equirect frame at <seconds> of the clip, several views).

1. Bridge frame centres = mean of their view centres.
2. Their metric positions in each group come from imu_warp's <group>_frames.npz (interpolated
   over clip time).
3. Similarity bridge->base from clip A frames, bridge->moved from clip B frames; combined into
   moved->base. Both groups are already levelled and metric, so only the heading (rotation about Z)
   and the shift are applied; the leftover tilt and scale ratio are reported as a check.

Usage:
    python -m pc360.join_halves --work data/work/<ws> --bridge data/work/cave/mgap/sp3/0
        --base west --move east --a a="<clip A>.mp4" --b b="<clip B>.mp4" [--model 0] [--out joined]
Output: exports/metric_<m>/<out>.ply, <out>_trail.ply, reports/join_<out>.json, reports/<out>_top.jpg
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

import cv2
import numpy as np

from .level import read_ply
from .preprocess import video_id_from_path
from .split_export import write_ply


def bridge_frames(images_bin: Path) -> dict[tuple[str, float], np.ndarray]:
    """{(prefix, seconds): centre} from a model whose images are <prefix>_t<sec>_v<k>.jpg."""
    out: dict[tuple[str, float], list] = {}
    with open(images_bin, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            _iid, qw, qx, qy, qz, tx, ty, tz, _cid = struct.unpack("<I7dI", f.read(64))
            name = bytearray()
            while (c := f.read(1)) != b"\0":
                name += c
            (npt,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * npt, 1)
            m = re.match(r"(.+)_t([\d.]+)_v\d+", Path(name.decode()).stem)
            if not m:
                continue
            w, x, y, z = qw, qx, qy, qz
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
            out.setdefault((m.group(1), float(m.group(2))), []).append(-R.T @ np.array([tx, ty, tz]))
    return {k: np.mean(v, 0) for k, v in out.items()}


def umeyama(src: np.ndarray, dst: np.ndarray):
    """s, R, t with dst ~ s R src + t (least squares)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, D, Vt = np.linalg.svd(b.T @ a / len(src))
    E = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ E @ Vt
    s = float((D * np.diag(E)).sum() / (a ** 2).sum(1).mean())
    return s, R, md - s * R @ ms


def metric_at(npz, vid: str, fps: float, seconds: np.ndarray, max_gap=2.0):
    """Metric centre of clip `vid` at mp4 times `seconds` (linear between kept frames); NaN if no frame near."""
    sel = npz["vid"] == vid
    tt = npz["frame"][sel] / fps
    o = np.argsort(tt)
    tt, xyz = tt[o], npz["xyz"][sel][o]
    out = np.stack([np.interp(seconds, tt, xyz[:, i]) for i in range(3)], 1)
    near = np.min(np.abs(seconds[:, None] - tt[None]), 1) <= max_gap if len(tt) else np.zeros(len(seconds), bool)
    out[~near] = np.nan
    return out


def top_view(path: Path, clouds, trails, size=1600):
    allp = np.vstack([c for c, _ in clouds])
    lo, hi = np.percentile(allp[:, :2], 0.5, 0), np.percentile(allp[:, :2], 99.5, 0)
    sc = (size - 40) / max(hi - lo)
    W, H = int((hi[0] - lo[0]) * sc) + 40, int((hi[1] - lo[1]) * sc) + 70
    img = np.full((H, W, 3), 255, np.uint8)
    tf = lambda p: np.c_[20 + (p[:, 0] - lo[0]) * sc, H - 20 - (p[:, 1] - lo[1]) * sc].astype(int)  # noqa: E731
    for pts, col in clouds:
        q = tf(pts)
        k = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
        cnt = np.zeros((H, W)); np.add.at(cnt, (q[k, 1], q[k, 0]), 1)
        a = np.clip(cnt / 8, 0, 0.8)[..., None]
        img = (img * (1 - a) + np.array(col) * a).astype(np.uint8)
    for tr, col in trails:
        cv2.polylines(img, [tf(tr).reshape(-1, 1, 2)], False, col, 2)
    bar = 10 ** np.floor(np.log10((hi - lo).max() / 4))
    cv2.line(img, (20, 30), (20 + int(bar * sc), 30), (0, 0, 0), 3)
    cv2.putText(img, f"{bar:g} m", (25 + int(bar * sc), 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--model", default="0")
    ap.add_argument("--bridge", type=Path, required=True, help="bridging COLMAP model folder")
    ap.add_argument("--base", required=True, help="imu_warp group that stays put")
    ap.add_argument("--move", required=True, help="imu_warp group that is moved onto the base")
    ap.add_argument("--a", required=True, help="prefix=clip.mp4 of the bridge frames in the base group")
    ap.add_argument("--b", required=True, help="prefix=clip.mp4 of the bridge frames in the moved group")
    ap.add_argument("--out", default="joined")
    a = ap.parse_args(argv)
    mdir = a.work / "exports" / f"metric_{a.model}"
    br = bridge_frames(a.bridge / "images.bin")

    def side(spec, group):
        pre, clip = spec.split("=", 1)
        vid = video_id_from_path(Path(clip))
        fps = json.loads((a.work / "manifests" / f"{vid}.json").read_text(encoding="utf-8"))["info"]["fps"]
        ks = sorted(k for k in br if k[0] == pre)
        secs = np.array([k[1] for k in ks])
        npz = np.load(mdir / f"{group}_frames.npz")
        m = metric_at(npz, vid, fps, secs)
        ok = ~np.isnan(m[:, 0])
        return np.array([br[k] for k in ks])[ok], m[ok], secs[ok]

    gA, mA, sA = side(a.a, a.base)
    gB, mB, sB = side(a.b, a.move)
    if len(gA) < 3 or len(gB) < 3:
        print(f"too few bridge frames with metric positions: A {len(gA)}, B {len(gB)}")
        return 1
    s1, R1, t1 = umeyama(gA, mA)   # bridge -> base
    s2, R2, t2 = umeyama(gB, mB)   # bridge -> moved
    rA = np.linalg.norm(s1 * gA @ R1.T + t1 - mA, axis=1)
    rB = np.linalg.norm(s2 * gB @ R2.T + t2 - mB, axis=1)
    # moved -> base: x_base = s1 R1 (R2^T (x - t2) / s2) + t1
    Rf = R1 @ R2.T
    tilt = float(np.degrees(np.arccos(np.clip(Rf[2, 2], -1, 1))))
    yaw = np.arctan2(Rf[1, 0] - Rf[0, 1], Rf[0, 0] + Rf[1, 1])
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    target = s1 * gB @ R1.T + t1            # clip B bridge frames placed by the base side
    t = target.mean(0) - mB.mean(0) @ Rz.T
    resid_B = np.linalg.norm(mB @ Rz.T + t - target, axis=1)
    gap = float(np.min(np.linalg.norm(mA[:, None] - target[None], axis=2)))

    T0, _ = read_ply(mdir / f"{a.base}_trail.ply")
    T1, _ = read_ply(mdir / f"{a.move}_trail.ply")
    T1 = T1 @ Rz.T + t
    has_pts = (mdir / f"{a.base}.ply").exists() and (mdir / f"{a.move}.ply").exists()
    if has_pts:   # imu_warp --no-points runs (ablations) have trails only
        P0, c0 = read_ply(mdir / f"{a.base}.ply")
        P1, c1 = read_ply(mdir / f"{a.move}.ply")
        P1 = P1 @ Rz.T + t
        write_ply(mdir / f"{a.out}.ply", np.vstack([P0, P1]), np.vstack([c0, c1]))
    else:
        P0, P1 = T0, T1
    write_ply(mdir / f"{a.out}_trail.ply", np.vstack([T0, T1]),
              np.vstack([np.tile([[230, 40, 40]], (len(T0), 1)), np.tile([[40, 90, 230]], (len(T1), 1))]).astype(np.uint8))
    allT = np.vstack([T0, T1])
    rep = {"base": a.base, "move": a.move, "bridge": str(a.bridge),
           "bridge_frames": {"a": len(gA), "b": len(gB)},
           "bridge_scale_m_per_unit": {"base_side": s1, "move_side": s2, "ratio": s1 / s2},
           "bridge_fit_resid_m": {"a_median": float(np.median(rA)), "b_median": float(np.median(rB))},
           "heading_deg": float(np.degrees(yaw)), "leftover_tilt_deg": tilt,
           "b_placement_resid_m_median": float(np.median(resid_B)),
           "gap_between_clip_ends_m": gap,
           "transform_move_to_base": np.r_[np.c_[Rz, t], [[0, 0, 0, 1]]].tolist(),
           "extent_m": [float(x) for x in np.ptp(allT, 0)]}
    (a.work / "reports" / f"join_{a.out}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    top_view(a.work / "reports" / f"{a.out}_top.jpg", [(P0, (40, 40, 200)), (P1, (200, 90, 40))],
             [(T0, (0, 0, 140)), (T1, (140, 40, 0))])
    print(json.dumps({k: v for k, v in rep.items() if k != "transform_move_to_base"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
