"""Minimal readers for COLMAP binary models and PLY point clouds, plus a top-down map preview."""

from __future__ import annotations

import struct
from pathlib import Path

import cv2
import numpy as np


def qvec_to_rot(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_images_bin(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """image name -> (camera centre in world, R world_from_cam). Skips the 2D point lists."""
    out = {}
    with open(path, "rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            f.read(4)  # image id
            q = struct.unpack("<4d", f.read(32))
            t = np.array(struct.unpack("<3d", f.read(24)))
            f.read(4)  # camera id
            name = bytearray()
            while (c := f.read(1)) != b"\0":
                name += c
            np2, = struct.unpack("<Q", f.read(8))
            f.seek(24 * np2, 1)
            r = qvec_to_rot(q)
            out[name.decode("utf-8")] = (-r.T @ t, r.T)
    return out


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Binary little-endian PLY (as written by COLMAP) -> xyz (N,3) float64, rgb (N,3) uint8."""
    types = {"float": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4", "float32": "<f4",
             "float64": "<f8", "short": "<i2", "ushort": "<u2", "uint": "<u4", "char": "i1"}
    with open(path, "rb") as f:
        props, n = [], 0
        while (line := f.readline().decode("ascii").strip()) != "end_header":
            p = line.split()
            if p[0] == "format" and p[1] != "binary_little_endian":
                raise ValueError("only binary_little_endian PLY supported")
            if p[0] == "element" and p[1] == "vertex":
                n = int(p[2])
            elif p[0] == "property":
                props.append((p[2], types[p[1]]))
        data = np.frombuffer(f.read(), dtype=np.dtype(props), count=n)
    xyz = np.stack([data["x"], data["y"], data["z"]], 1).astype(np.float64)
    if "red" in data.dtype.names:
        rgb = np.stack([data["red"], data["green"], data["blue"]], 1).astype(np.uint8)
    else:
        rgb = np.full((n, 3), 128, np.uint8)
    return xyz, rgb


PALETTE = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75),
           (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207), (0, 0, 0), (255, 215, 0)]


def map_preview(model_dir: Path, ply: Path, out: Path, size: int = 1600) -> dict[str, int]:
    """Top-down map: grey points + one coloured camera path per video. Returns images per video."""
    imgs = read_images_bin(model_dir / "images.bin")
    per_video: dict[str, list] = {}
    for name, (c, r) in imgs.items():
        vid, cam = name.split("/")[:2]
        if cam == "cam0":
            per_video.setdefault(vid, []).append((name, c, r))
    counts: dict[str, int] = {}
    for name in imgs:
        v = name.split("/")[0]
        counts[v] = counts.get(v, 0) + 1
    if not per_video:
        return counts
    # up = average camera "up" (-y) of the level reference views
    up = -np.mean([r[:, 1] for v in per_video.values() for _, _, r in v], 0)
    up /= np.linalg.norm(up)
    a = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    xyz, _ = read_ply(ply)
    allc = np.array([c for v in per_video.values() for _, c, _ in v])
    if len(xyz):
        med = np.median(xyz, 0)
        d = np.linalg.norm(xyz - med, axis=1)
        xyz = xyz[d < np.percentile(d, 98)]
    pts2 = np.c_[xyz @ a, xyz @ b] if len(xyz) else np.zeros((0, 2))
    cam2 = np.c_[allc @ a, allc @ b]
    both = np.vstack([pts2, cam2])
    lo, hi = both.min(0), both.max(0)
    s = (size - 80) / max((hi - lo).max(), 1e-9)
    w, h = int((hi - lo)[0] * s) + 80, int((hi - lo)[1] * s) + 80
    img = np.full((h, w, 3), 255, np.uint8)
    if len(pts2):
        q = ((pts2 - lo) * s + 40).astype(int)
        img[q[:, 1], q[:, 0]] = (150, 150, 150)
    for k, (vid, items) in enumerate(sorted(per_video.items())):
        items.sort(key=lambda x: x[0])
        p = ((np.array([c for _, c, _ in items]) @ np.stack([a, b], 1) - lo) * s + 40).astype(int)
        col = PALETTE[k % len(PALETTE)][::-1]
        cv2.polylines(img, [p.reshape(-1, 1, 2)], False, col, 2)
        cv2.circle(img, tuple(int(v) for v in p[0]), 5, col, -1)
        cv2.putText(img, f"{vid[:60]} ({counts.get(vid, 0)} img)", (10, 22 + 20 * k),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", img)[1].tofile(str(out))
    return counts
