"""Export a sparse model as separate point clouds per group of clips, plus camera trails per clip.

Each 3D point goes to the group whose images observe it most often. Use this when groups are
only weakly linked in the model (for example two cave halves that were never filmed together),
so they can be reviewed and aligned by hand in CloudCompare.

    python -m pc360.split_export --work data/work/<ws> --model 0 \
        --group west=vid_a,vid_b --group east=vid_c,vid_d [--min-track 2]

Output: exports/split_<model>/<group>.ply and exports/split_<model>/trails/<video_id>.ply
(one vertex per kept frame, coloured per clip, in frame order).
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

PALETTE = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
           (140, 86, 75), (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207), (0, 0, 0)]


def _quat_to_r(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def read_images(path: Path) -> dict[int, tuple[str, np.ndarray]]:
    """image_id -> (name, camera centre). Skips the 2D point lists."""
    out = {}
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            iid, qw, qx, qy, qz, tx, ty, tz, _cid = struct.unpack("<I7dI", f.read(64))
            name = bytearray()
            while (c := f.read(1)) != b"\0":
                name += c
            (npt,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * npt, 1)
            centre = -_quat_to_r(qw, qx, qy, qz).T @ np.array([tx, ty, tz])
            out[iid] = (name.decode(), centre)
    return out


def read_points(path: Path, image_group: np.ndarray, n_groups: int, min_track: int):
    """Return xyz (N,3), rgb (N,3), group (N,) for points with track length >= min_track."""
    buf = Path(path).read_bytes()
    (n,) = struct.unpack_from("<Q", buf, 0)
    off = 8
    xyz = np.empty((n, 3)); rgb = np.empty((n, 3), np.uint8); grp = np.empty(n, np.int16)
    keep = np.zeros(n, bool)
    head = struct.Struct("<Q3d3BdQ")
    for i in range(n):
        _pid, x, y, z, r, g, b, _err, tl = head.unpack_from(buf, off)
        off += head.size
        ids = np.frombuffer(buf, np.uint32, 2 * tl, off)[0::2]
        off += 8 * tl
        if tl < min_track:
            continue
        counts = np.bincount(image_group[ids], minlength=n_groups + 1)[:n_groups]
        if counts.max() == 0:
            continue
        xyz[i] = (x, y, z); rgb[i] = (r, g, b); grp[i] = counts.argmax(); keep[i] = True
    return xyz[keep], rgb[keep], grp[keep]


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = np.empty(len(xyz), [("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                              ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec["x"], rec["y"], rec["z"] = xyz.T.astype(np.float32)
    rec["red"], rec["green"], rec["blue"] = rgb.T
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(xyz)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(rec.tobytes())


def split_export(work: Path, model: str, groups: dict[str, list[str]], min_track: int = 2) -> dict:
    sparse = work / "sparse" / model
    out = work / "exports" / f"split_{model}"
    images = read_images(sparse / "images.bin")
    vid_group = {v: gi for gi, vids in enumerate(groups.values()) for v in vids}
    n_groups = len(groups)
    image_group = np.full(max(images) + 1, n_groups, np.int64)  # n_groups = "no group"
    trails: dict[str, dict[int, np.ndarray]] = {}
    for iid, (name, c) in images.items():
        vid, _cam, frame = name.split("/")
        image_group[iid] = vid_group.get(vid, n_groups)
        trails.setdefault(vid, {}).setdefault(int(frame[6:12]), c)  # first view of the frame
    xyz, rgb, grp = read_points(sparse / "points3D.bin", image_group, n_groups, min_track)
    report = {"groups": {}, "trails": {}}
    for gi, name in enumerate(groups):
        sel = grp == gi
        write_ply(out / f"{name}.ply", xyz[sel], rgb[sel])
        report["groups"][name] = int(sel.sum())
    for k, vid in enumerate(sorted(trails)):
        frames = sorted(trails[vid])
        pts = np.array([trails[vid][f] for f in frames])
        col = np.tile(np.array(PALETTE[k % len(PALETTE)], np.uint8), (len(pts), 1))
        write_ply(out / "trails" / f"{vid}.ply", pts, col)
        report["trails"][vid] = len(pts)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--model", default="0")
    ap.add_argument("--group", action="append", required=True, help="name=video_id,video_id,...")
    ap.add_argument("--min-track", type=int, default=2)
    a = ap.parse_args()
    groups = {}
    for g in a.group:
        name, vids = g.split("=", 1)
        groups[name] = [v for v in vids.split(",") if v]
    rep = split_export(a.work, a.model, groups, a.min_track)
    for k, v in rep["groups"].items():
        print(f"{k}: {v} points")
    for k, v in rep["trails"].items():
        print(f"trail {k}: {v} frames")


if __name__ == "__main__":
    main()
