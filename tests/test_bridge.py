import json
import os
import subprocess
import sys
from pathlib import Path

from pc360.bridge import RING_DIRS
from pc360.piece_warp import BRIDGE_DIRS


SRC = str(Path(__file__).resolve().parents[1] / "src")


def run(*args):
    env = dict(os.environ, PYTHONPATH=SRC, MKL_THREADING_LAYER="TBB")
    subprocess.run([sys.executable, "-m", "pc360.bridge", *args], check=True, capture_output=True, env=env)


def make_clip(path: Path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=800x400:d=3:r=10",
                    "-pix_fmt", "yuv420p", str(path)], check=True)


def test_ring_layout_matches_piece_warp():
    assert [tuple(d) for d in RING_DIRS] == [tuple(d) for d in BRIDGE_DIRS]


def test_ring_views_and_pairs(tmp_path):
    clip = tmp_path / "c.mp4"; make_clip(clip); gap = tmp_path / "gap"
    run("views", "--gap", str(gap), "--side", "a", "--clip", str(clip), "--t0", "0", "--t1", "1")
    run("views", "--gap", str(gap), "--side", "b", "--clip", str(clip), "--t0", "1", "--t1", "2")
    run("prep", "--gap", str(gap), "--no-person-mask")
    names = sorted(p.name for p in (gap / "views").iterdir())
    assert len(names) == 4 * 49 and "a_t000_v00.jpg" in names and "b_t002_v48.jpg" in names
    pairs = (gap / "pairs.txt").read_text().split("\n")
    assert "a_t000_v00.jpg b_t001_v00.jpg" in pairs          # same ring across sides
    assert "a_t000_v00.jpg b_t001_v20.jpg" not in pairs      # different rings across sides
    assert len(list((gap / "cmask").iterdir())) == len(names)


def test_aimed_views_write_dirs(tmp_path):
    clip = tmp_path / "c.mp4"; make_clip(clip); gap = tmp_path / "gap"
    run("views", "--gap", str(gap), "--side", "a", "--clip", str(clip), "--t0", "0", "--t1", "0.5", "--step", "0.5",
        "--aim", "0,10;20,10", "--fov", "75", "--size", "200")
    run("views", "--gap", str(gap), "--side", "b", "--clip", str(clip), "--t0", "1", "--t1", "1",
        "--aim", "90,0", "--fov", "45", "--size", "200")
    spec = json.loads((gap / "dirs.json").read_text())
    assert spec["a"] == [0, 2] and spec["b"] == [2, 3] and spec["tdiv"] == 10 and spec["fov"] == {"a": 75, "b": 45}
    names = sorted(p.name for p in (gap / "raw").iterdir())
    assert names == ["a_t0000_v00.jpg", "a_t0000_v01.jpg", "a_t0005_v00.jpg", "a_t0005_v01.jpg", "b_t0010_v02.jpg"]
