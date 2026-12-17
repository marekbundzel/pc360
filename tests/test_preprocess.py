"""M1 smoke tests: geometry sanity + preprocessing on a tiny synthetic equirect clip."""

import importlib.util
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from pc360.geometry import View, default_views, quat_wxyz, rays_to_equirect, view_rays
from pc360.preprocess import Settings, preprocess_video


def test_view_centres_land_where_expected():
    w, h = 3600, 1800
    for yaw, pitch in [(0, 0), (60, 0), (-120, 0), (0, 90), (0, -90), (90, 30)]:
        v = View("t", yaw, pitch, 90, 640)
        c = view_rays(v)[320, 320]  # pixel next to the optical axis (0.13 deg off)
        lon = math.degrees(math.atan2(c[0], c[2]))
        lat = math.degrees(math.atan2(-c[1], math.hypot(c[0], c[2])))
        assert abs(lat - pitch) < 1.0
        if abs(pitch) < 80:
            assert abs((lon - yaw + 180) % 360 - 180) < 1.0
    u, v = rays_to_equirect(np.array([0.0, 0.0, 1.0]), w, h)
    assert abs(u - (w / 2 - 0.5)) < 1e-6 and abs(v - (h / 2 - 0.5)) < 1e-6


def test_quaternion_roundtrip():
    for v in default_views():
        q = quat_wxyz(v.cam_from_rig())
        assert abs(np.linalg.norm(q) - 1) < 1e-9
        w, x, y, z = q
        r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        assert np.allclose(r, v.cam_from_rig(), atol=1e-9)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_preprocess_synthetic_clip(tmp_path):
    clip = tmp_path / "Synthetic Clip.mp4"
    # 4 s, 1024x512 moving test pattern, 10 fps
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=1024x512:rate=10:duration=4",
                    "-pix_fmt", "yuv420p", str(clip)], check=True)
    work = tmp_path / "work"
    s = Settings(fps=2.0, analysis_width=512, hwaccel="none", threads=2)
    res = preprocess_video(clip, work, s)

    vid = "synthetic_clip"
    assert res.video_id == vid
    manifest = json.loads((work / "manifests" / f"{vid}.json").read_text())
    kept = manifest["kept"]
    assert 4 <= len(kept) <= 8
    assert 6 <= len(manifest["views"]) <= 8

    rig = json.loads((work / "rigs" / f"{vid}.json").read_text())
    cams = rig[0]["cameras"]
    assert len(cams) == len(manifest["views"])
    assert cams[0]["ref_sensor"] is True
    assert all(c["image_prefix"].startswith(f"{vid}/cam") for c in cams)

    for c in cams:
        cam = c["image_prefix"].split("/")[1]
        imgs = sorted((work / "images" / vid / cam).glob("frame_*.jpg"))
        assert len(imgs) == len(kept)
        for p in imgs:
            m = work / "masks" / vid / cam / (p.name + ".png")
            assert m.exists()
        im = cv2.imread(str(imgs[0]))
        assert im.shape[0] == im.shape[1] == manifest["views"][0]["size"]
        assert im.std() > 5  # not blank

    # down view must be partly masked, horizontal view 0 not at all
    down = [v["name"] for v in manifest["views"] if v["pitch_deg"] == -90]
    if down:
        m = cv2.imread(str(next((work / "masks" / vid / down[0]).glob("*.png"))), cv2.IMREAD_GRAYSCALE)
        assert 0.05 < (m > 0).mean() < 0.95
    m0 = cv2.imread(str(next((work / "masks" / vid / "cam0").glob("*.png"))), cv2.IMREAD_GRAYSCALE)
    assert (m0 > 0).all()
    assert (work / "previews" / f"{vid}_views.jpg").exists()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_select_expr_handles_long_videos(tmp_path):
    """Regression: a flat select chain of ~500 terms made ffmpeg fail (and hang the pipeline)."""
    from pc360.preprocess import select_expr

    keep = list(range(0, 3000, 3))  # 1000 frames
    script = tmp_path / "sel.txt"
    script.write_text("select='" + select_expr(keep) + "'")
    out = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                          "testsrc=size=32x16:rate=100:duration=30", "-/vf", str(script),
                          "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, timeout=120)
    assert out.returncode == 0, out.stderr.decode(errors="replace")[:500]
    assert len(out.stdout) == len(keep) * 32 * 16


CLIP_A = Path(os.environ.get("PC360_TEST_CLIP", Path(__file__).resolve().parents[1] / "data" / "clips" / "test_a.mp4"))


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch not installed")
@pytest.mark.skipif(not CLIP_A.exists(), reason="clip A not present")
def test_person_mask_finds_operator_in_clip_a():
    from pc360.geometry import remap_tables
    from pc360.person_mask import PersonSegmenter

    # one equirect frame at t=20 s, operator is behind the camera (yaw ~170 deg, below the horizon)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", "20", "-i", str(CLIP_A), "-frames:v", "1",
                          "-vf", "scale=3840:1920", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         check=True, capture_output=True).stdout
    eq = np.frombuffer(raw, np.uint8).reshape(1920, 3840, 3)
    seg = PersonSegmenter()
    behind = cv2.remap(eq, *remap_tables(View("b", 170, -20, 100, 800), 3840, 1920), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_WRAP)
    ceiling = cv2.remap(eq, *remap_tables(View("u", 0, 90, 90, 800), 3840, 1920), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_WRAP)
    m_behind, m_ceiling = seg([behind, ceiling])
    assert (m_behind > 0).mean() > 0.03
    assert (m_ceiling > 0).mean() < 0.01


def test_blur_gap_is_capped():
    import numpy as np
    from pc360.preprocess import FrameScore, Settings, select_frames

    # 20 s at 2 fps; seconds 5-15 are badly blurred (fogged lens).
    scores = [FrameScore(i, i / 2, 1.0 if 10 <= i < 30 else 100.0) for i in range(40)]
    thumbs = {i: np.full((8, 8), i * 10 % 256, np.uint8) for i in range(40)}
    kept = select_frames(scores, thumbs, Settings(fps=2.0))
    times = [f.time for f in kept]
    assert max(np.diff(times)) <= 1.5
    no_cap = select_frames(scores, thumbs, Settings(fps=2.0, max_blur_gap=0))
    assert max(np.diff([f.time for f in no_cap])) > 10
