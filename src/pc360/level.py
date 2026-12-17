"""Level a sparse model (or groups of it) so that gravity points along -Z.

Insta360 Studio exports are horizon-levelled, so each frame's image-up vector (-R[1] of cam0)
is the gravity up direction. The mean over a group's frames gives that group's up; the cloud is
rotated about its centroid so up -> +Z. Heading is kept as close to the original as possible.

Usage:
    python -m pc360.level --work data/work/<ws> --model 0 --group west=vid,vid --group east=vid,...
Reads exports/split_<model>/<group>.ply (from pc360.split_export), writes <group>_level.ply and
<group>_level.txt (4x4 matrix, CloudCompare "Apply transformation" format).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .imu_scale import read_frames
from .split_export import write_ply


def rotation_to_z(up: np.ndarray) -> np.ndarray:
    """Smallest rotation that maps unit vector up onto +Z."""
    up = up / np.linalg.norm(up)
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(up, z), float(up @ z)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def group_up(frames: dict, vids: list[str]):
    ups = np.array([u for v in vids for _, u in frames.get(v, {}).values() if u is not None])
    m = ups.mean(0)
    m /= np.linalg.norm(m)
    tilt = np.degrees(np.arccos(np.clip(ups @ m, -1, 1)))
    return m, len(ups), float(np.median(tilt)), float(np.percentile(tilt, 95))


def read_ply(path: Path):
    with open(path, "rb") as f:
        n = 0
        while (line := f.readline().decode().strip()) != "end_header":
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
        rec = np.frombuffer(f.read(), [("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                       ("red", "u1"), ("green", "u1"), ("blue", "u1")], count=n)
    return np.stack([rec["x"], rec["y"], rec["z"]], 1).astype(float), \
        np.stack([rec["red"], rec["green"], rec["blue"]], 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--model", default="0")
    ap.add_argument("--group", action="append", required=True, help="name=video_id,video_id,...")
    a = ap.parse_args(argv)
    frames = read_frames(a.work / "sparse" / a.model / "images.bin")
    d = a.work / "exports" / f"split_{a.model}"
    for g in a.group:
        name, vids = g.split("=", 1)
        up, n, med, p95 = group_up(frames, [v for v in vids.split(",") if v])
        R = rotation_to_z(up)
        xyz, rgb = read_ply(d / f"{name}.ply")
        c = np.median(xyz, 0)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = -R @ c
        write_ply(d / f"{name}_level.ply", xyz @ R.T + T[:3, 3], rgb)
        np.savetxt(d / f"{name}_level.txt", T, fmt="%.9f")
        tilt = np.degrees(np.arccos(np.clip(up[2], -1, 1)))
        print(f"{name}: {n} frames, frame-up spread median {med:.2f} deg (95% {p95:.2f}); "
              f"rotated {tilt:.1f} deg -> {name}_level.ply")
    return 0


if __name__ == "__main__":
    sys.exit(main())
