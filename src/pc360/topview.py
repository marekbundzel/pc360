"""Metric top view of a cloud for marking known points (georeferencing).

<env python> -m pc360.topview --work data/work/<ws> --cloud exports/metric_0/dense_joined.ply
    --frames exports/metric_0/west_frames.npz --frames exports/metric_0/east_frames.npz:reports/join_joined.json
    [--res 0.05] [--grid 10] --out reports/top_dense.jpg

Writes the image plus <out>.json with the pixel <-> model mapping:
    X = x0 + (col + 0.5) * res,  Y = y1 - (row + 0.5) * res   (model metres, Z up; the model's +Y is image up,
    which is NOT north: the model has no absolute orientation until georeferenced).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .flythrough import load_frames


def read_cloud(path: Path):
    import open3d as o3d
    pc = o3d.io.read_point_cloud(str(path))
    xyz = np.asarray(pc.points)
    rgb = (np.asarray(pc.colors) * 255).astype(np.float32) if pc.has_colors() else np.full((len(xyz), 3), 200, np.float32)
    return xyz, rgb


def render(xyz, rgb, res, pad):
    x0, y0 = xyz[:, 0].min() - pad, xyz[:, 1].min() - pad
    x1, y1 = xyz[:, 0].max() + pad, xyz[:, 1].max() + pad
    W, H = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
    col = ((xyz[:, 0] - x0) / res).astype(np.int64)
    row = ((y1 - xyz[:, 1]) / res).astype(np.int64)
    k = row * W + col
    cnt = np.bincount(k, minlength=W * H).astype(np.float32)
    img = np.zeros((H * W, 3), np.float32)
    for c in range(3):
        img[:, c] = np.bincount(k, rgb[:, c], minlength=W * H)
    m = cnt > 0
    img[m] /= cnt[m, None]
    # brightness from point density (walls and floors show), colour from the points
    d = np.sqrt(cnt)
    d = np.clip(d / max(np.percentile(d[m], 95), 1e-6), 0, 1)
    img *= (0.35 + 0.65 * d)[:, None]
    img = img.reshape(H, W, 3)[:, :, ::-1]  # BGR
    return np.clip(img, 0, 255).astype(np.uint8), dict(x0=float(x0), y1=float(y1), res=res, width=W, height=H)


def to_px(X, Y, g):
    return (X - g["x0"]) / g["res"], (g["y1"] - Y) / g["res"]


def draw_grid(img, g, step):
    H, W = img.shape[:2]
    x1 = g["x0"] + W * g["res"]
    y0 = g["y1"] - H * g["res"]
    s = max(1, int(round(W / 3000)))
    for X in np.arange(np.ceil(g["x0"] / step) * step, x1, step):
        c = int(round(to_px(X, 0, g)[0]))
        major = abs(X / (5 * step) - round(X / (5 * step))) < 1e-6
        cv2.line(img, (c, 0), (c, H - 1), (90, 90, 90) if major else (50, 50, 50), s * (2 if major else 1))
        cv2.putText(img, f"{X:.0f}", (c + 4 * s, 22 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (200, 200, 120), s, cv2.LINE_AA)
        cv2.putText(img, f"{X:.0f}", (c + 4 * s, H - 8 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (200, 200, 120), s, cv2.LINE_AA)
    for Y in np.arange(np.ceil(y0 / step) * step, g["y1"], step):
        r = int(round(to_px(0, Y, g)[1]))
        major = abs(Y / (5 * step) - round(Y / (5 * step))) < 1e-6
        cv2.line(img, (0, r), (W - 1, r), (90, 90, 90) if major else (50, 50, 50), s * (2 if major else 1))
        cv2.putText(img, f"{Y:.0f}", (6 * s, r - 6 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (200, 200, 120), s, cv2.LINE_AA)
        cv2.putText(img, f"{Y:.0f}", (W - 70 * s, r - 6 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (200, 200, 120), s, cv2.LINE_AA)
    return s


PALETTE = [(80, 160, 255), (80, 220, 120), (255, 160, 60), (220, 90, 220), (60, 220, 230), (120, 120, 255),
           (255, 220, 80), (160, 255, 160), (255, 120, 160), (200, 200, 255)]


def draw_trails(img, g, trails, s, by_name=False):
    names = sorted(trails) if by_name else sorted(trails, key=lambda v: trails[v][0][0])
    legend = []
    for i, v in enumerate(names):
        c = PALETTE[i % len(PALETTE)]
        px = np.stack(to_px(trails[v][:, 0], trails[v][:, 1], g), 1)
        cv2.polylines(img, [np.round(px).astype(np.int32)], False, c, s, cv2.LINE_AA)
        mid = px[len(px) // 2]
        cv2.circle(img, tuple(np.round(px[0]).astype(int)), 4 * s, c, -1, cv2.LINE_AA)
        lab = v.split("_")[0] if by_name else str(i + 1)
        for col, th in (((0, 0, 0), 4 * s), (c, s + 1)):
            cv2.putText(img, lab, (int(mid[0]) + 6 * s, int(mid[1]) - 6 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, col, th,
                        cv2.LINE_AA)
        legend.append((lab, v, c))
    return legend


def add_panel(img, legend, s, g, step):
    H, W = img.shape[:2]
    lh = 30 * s
    panel = np.full((lh * (len(legend) + 4), W, 3), 20, np.uint8)
    t = (f"Top view, model metres (Z up). Grid {step:g} m, bold every {5 * step:g} m. Image up is model +Y, NOT north. "
         f"1 px = {g['res'] * 100:g} cm. Dots = clip start, lines = camera trails.")
    cv2.putText(panel, t, (10 * s, lh), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, (230, 230, 230), s, cv2.LINE_AA)
    # scale bar 20 m
    L = int(20 / g["res"])
    cv2.line(panel, (10 * s, int(lh * 2)), (10 * s + L, int(lh * 2)), (255, 255, 255), 3 * s)
    cv2.putText(panel, "20 m", (20 * s + L, int(lh * 2.2)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, (255, 255, 255), s,
                cv2.LINE_AA)
    for i, (lab, v, c) in enumerate(legend):
        cv2.putText(panel, f"{lab}: {v}", (10 * s, int(lh * (i + 3.5))), cv2.FONT_HERSHEY_SIMPLEX, 0.65 * s, c, s,
                    cv2.LINE_AA)
    return np.vstack([img, panel])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--cloud", required=True)
    ap.add_argument("--frames", action="append", default=[])
    ap.add_argument("--res", type=float, default=0.05)
    ap.add_argument("--grid", type=float, default=10)
    ap.add_argument("--pad", type=float, default=5)
    ap.add_argument("--out", default="reports/top_dense.jpg")
    ap.add_argument("--crop", type=float, default=None,
                    help="keep only points within this many metres of the trails' bounding box (drops far outliers)")
    ap.add_argument("--by-name", action="store_true", help="order trails by clip name, label = name prefix")
    a = ap.parse_args()
    xyz, rgb = read_cloud(a.work / a.cloud)
    trails = load_frames(a.work, a.frames) if a.frames else {}
    if a.crop is not None and trails:
        T = np.concatenate([t[:, :2] for t in trails.values()])
        lo, hi = T.min(0) - a.crop, T.max(0) + a.crop
        keep = np.all((xyz[:, :2] >= lo) & (xyz[:, :2] <= hi), 1)
        xyz, rgb = xyz[keep], rgb[keep]
    img, g = render(xyz, rgb, a.res, a.pad)
    s = draw_grid(img, g, a.grid)
    legend = draw_trails(img, g, trails, s, a.by_name) if trails else []
    img = add_panel(img, legend, s, g, a.grid)
    out = a.work / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    g.update(cloud=a.cloud, clips={lab: v for lab, v, _ in legend},
             formula="X = x0 + (col + 0.5) * res, Y = y1 - (row + 0.5) * res (model metres)")
    out.with_suffix(".json").write_text(json.dumps(g, indent=1))
    print(f"wrote {out} ({img.shape[1]}x{img.shape[0]}) and {out.with_suffix('.json').name}")


if __name__ == "__main__":
    main()
