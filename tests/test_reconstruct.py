"""M2 smoke test: synthetic room video -> preprocess -> COLMAP sparse model with the rig."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from pc360.preprocess import Settings, preprocess_video
from pc360.reconstruct import DEFAULT_VOCAB_TREE, ReconSettings, colmap_exe, parse_stats, reconstruct
from synthetic import write_room_video


def _have_colmap():
    try:
        colmap_exe()
        return True
    except FileNotFoundError:
        return False


def test_parse_stats():
    text = ("I20261208 10:00:00.0 1 model.cc:1] Registered images: 784\n"
            "I20261208 10:00:00.0 1 model.cc:2] Points: 51234\n"
            "I20261208 10:00:00.0 1 model.cc:3] Mean reprojection error: 0.71px\n")
    s = parse_stats(text)
    assert s["registered_images"] == 784 and s["points"] == 51234
    assert abs(s["mean_reprojection_error"] - 0.71) < 1e-9


def _cam0_centres(model_dir, tmp_path):
    txt = tmp_path / "txt"
    txt.mkdir()
    subprocess.run([colmap_exe(), "model_converter", "--input_path", str(model_dir),
                    "--output_path", str(txt), "--output_type", "TXT"], check=True, capture_output=True)
    centres = {}
    lines = [l for l in (txt / "images.txt").read_text().splitlines() if l and not l.startswith("#")]
    for l in lines[::2]:
        f = l.split()
        q = np.array(list(map(float, f[1:5])))
        t = np.array(list(map(float, f[5:8])))
        name = f[9]
        if "/cam0/" not in name:
            continue
        w, x, y, z = q / np.linalg.norm(q)
        r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        centres[name] = -r.T @ t
    return centres


@pytest.mark.skipif(shutil.which("ffmpeg") is None or not _have_colmap(), reason="needs ffmpeg + COLMAP")
def test_reconstruct_synthetic_room(tmp_path):
    clip = tmp_path / "room.mp4"
    truth = write_room_video(clip, n_frames=24, fps=8)
    work = tmp_path / "work"
    # keep every frame (8 fps), no blur/dup dropping, no up/down views to keep it quick
    preprocess_video(clip, work, Settings(fps=8, blur_ratio=0.0, dup_threshold=0.0, analysis_width=512,
                                          hwaccel="none", threads=4))
    rep = reconstruct(work, ReconSettings(max_features=4096, seq_overlap=6))
    assert rep["registered_fraction"] > 0.9, rep
    best = rep["models"][0]
    assert best["mean_reprojection_error"] < 1.5
    assert (work / "exports" / "sparse.ply").stat().st_size > 10_000

    # recovered cam0 trajectory must match the true one up to a similarity transform
    est = _cam0_centres(work / "sparse" / rep["best_model"], tmp_path)
    names = sorted(est)
    frames = [int(n.split("frame_")[1][:6]) for n in names]
    a = np.array([est[n] for n in names])
    b = np.array([truth[k] for k in frames])
    a0, b0 = a - a.mean(0), b - b.mean(0)
    u, sv, vt = np.linalg.svd(b0.T @ a0)
    r = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    scale = sv.sum() / (a0 ** 2).sum()
    resid = np.linalg.norm(scale * a0 @ r.T - b0, axis=1)
    assert resid.max() < 0.05, f"trajectory error up to {resid.max():.3f} m"
    json.dumps(rep)  # report is serialisable


@pytest.mark.skipif(shutil.which("ffmpeg") is None or not _have_colmap() or not DEFAULT_VOCAB_TREE.exists(),
                    reason="needs ffmpeg + COLMAP + vocabulary tree")
def test_two_overlapping_videos_join_with_global_mapper(tmp_path):
    """M3: two clips of the same room that only share frames 10-15 must end up in ONE model."""
    full = tmp_path / "full.mp4"
    write_room_video(full, n_frames=26, fps=8)
    clips = []
    for name, start, n in (("Clip uno", 0, 16), ("Clip dos ñ", 10, 16)):
        c = tmp_path / f"{name}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(full), "-vf",
                        f"select='between(n,{start},{start + n - 1})',setpts=N/8/TB", "-r", "8",
                        "-c:v", "libx264", "-crf", "12", str(c)], check=True)
        clips.append(c)
    work = tmp_path / "work"
    s = Settings(fps=8, blur_ratio=0.0, dup_threshold=0.0, analysis_width=512, hwaccel="none", threads=4)
    for c in clips:
        preprocess_video(c, work, s)
    assert sorted(d.name for d in (work / "images").iterdir()) == ["clip_dos_n", "clip_uno"]
    rep = reconstruct(work, ReconSettings(mapper="global", max_features=4096, seq_overlap=6,
                                          vocab_tree=str(DEFAULT_VOCAB_TREE), vocab_num_images=20))
    best = rep["models"][0]
    assert set(best["images_per_video"]) == {"clip_uno", "clip_dos_n"}, rep["models"]
    assert rep["registered_fraction"] > 0.9, rep
    assert (work / "reports" / f"map_{best['model']}.png").exists()
