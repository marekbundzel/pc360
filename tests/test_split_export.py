import struct

import numpy as np

from pc360.split_export import split_export


def _images_bin(path, names):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(names)))
        for iid, (name, t) in enumerate(names, start=1):
            f.write(struct.pack("<I7dI", iid, 1, 0, 0, 0, *t, 1))
            f.write(name.encode() + b"\0")
            f.write(struct.pack("<Q", 1) + b"\0" * 24)


def _points_bin(path, points):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(points)))
        for pid, (xyz, track) in enumerate(points, start=1):
            f.write(struct.pack("<Q3d3BdQ", pid, *xyz, 10, 20, 30, 0.5, len(track)))
            for iid in track:
                f.write(struct.pack("<II", iid, 0))


def _vertex_count(path):
    head = path.read_bytes().split(b"end_header\n")[0].decode()
    return int(head.split("element vertex ")[1].split()[0])


def test_split_export(tmp_path):
    sp = tmp_path / "sparse" / "0"
    sp.mkdir(parents=True)
    _images_bin(sp / "images.bin", [
        ("a/cam0/frame_000001.jpg", (0, 0, 0)),
        ("a/cam1/frame_000001.jpg", (0, 0, 0)),
        ("a/cam0/frame_000005.jpg", (-1, 0, 0)),
        ("b/cam0/frame_000002.jpg", (0, 0, -5)),
    ])
    _points_bin(sp / "points3D.bin", [
        ((0, 0, 1), [1, 2, 3]),     # west only
        ((0, 0, 2), [1, 2, 4]),     # mostly west
        ((0, 0, 3), [4, 4]),        # east
        ((0, 0, 4), [3]),           # track too short
    ])
    rep = split_export(tmp_path, "0", {"west": ["a"], "east": ["b"]}, min_track=2)
    assert rep["groups"] == {"west": 2, "east": 1}
    assert rep["trails"] == {"a": 2, "b": 1}
    out = tmp_path / "exports" / "split_0"
    assert _vertex_count(out / "west.ply") == 2
    assert _vertex_count(out / "trails" / "a.ply") == 2
    data = (out / "trails" / "b.ply").read_bytes().split(b"end_header\n")[1]
    assert np.allclose(np.frombuffer(data[:12], "<f4"), (0, 0, 5))
