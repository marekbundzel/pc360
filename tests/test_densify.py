"""Adding frames + targeted matching to an existing workspace, then re-mapping with --resume."""

import shutil
import sqlite3

import pytest

from pc360.densify import run_spec
from pc360.preprocess import Settings, preprocess_video
from pc360.reconstruct import ReconSettings, colmap_exe, reconstruct
from synthetic import write_room_video


def _have_colmap():
    try:
        colmap_exe()
        return True
    except FileNotFoundError:
        return False


@pytest.mark.skipif(shutil.which("ffmpeg") is None or not _have_colmap(), reason="needs ffmpeg + COLMAP")
def test_add_frames_and_remap(tmp_path):
    clips = tmp_path / "clips"
    clips.mkdir()
    write_room_video(clips / "Room.mp4", n_frames=24, fps=8)
    work = tmp_path / "work"
    s = Settings(fps=4, blur_ratio=0.0, dup_threshold=0.0, analysis_width=512, hwaccel="none", threads=4)
    preprocess_video(clips / "Room.mp4", work, s)
    rs = ReconSettings(max_features=4096, seq_overlap=6)
    reconstruct(work, rs)
    n_before = len(list((work / "images").glob("room/cam*/frame_*.jpg")))

    rep = run_spec(work, clips, {"add_frames": [{"video": "Room.mp4", "from": 0, "to": 3, "fps": 8}],
                                 "links": [{"a": "Room.mp4", "a_from": 0, "a_to": 0.5,
                                            "b": "Room.mp4", "b_from": 2.5, "b_to": 3}],
                                 "neighbours": 3}, "t")
    n_after = len(list((work / "images").glob("room/cam*/frame_*.jpg")))
    assert rep["new_images"] == n_after - n_before > 0
    assert rep["pairs"] > 0

    con = sqlite3.connect(work / "database.db")
    n_db = con.execute("SELECT count(*) FROM images").fetchone()[0]
    n_in_frames = con.execute("SELECT count(DISTINCT data_id) FROM frame_data").fetchone()[0]
    con.close()
    assert n_db == n_after and n_in_frames == n_after  # every new image joined a rig frame

    (work / "logs" / "5_mapper.done").unlink()
    rep = reconstruct(work, rs, resume=True)
    assert rep["registered_fraction"] > 0.9, rep
    assert rep["models"][0]["images"] == n_after


def test_chain_pairs_links_consecutive_clips(tmp_path, monkeypatch):
    from pc360 import densify

    frames = {"a": [(i, i / 2) for i in range(100)], "b": [(i, i / 2) for i in range(40)], "c": []}
    monkeypatch.setattr(densify, "frames_of", lambda work, vid: frames[vid])
    monkeypatch.setattr(densify, "video_id_from_path", lambda p: p.stem)
    monkeypatch.setattr(densify, "_names", lambda work, vid, i: [f"{vid}/cam0/frame_{i:06d}.jpg"])
    pairs = densify.chain_pairs(tmp_path, tmp_path, ["a.mp4", "b.mp4", "c.mp4"], seconds=5, max_frames=4)
    assert len(pairs) == 16                     # a->b only; c has no frames
    a_side = {x for p in pairs for x in p if x.startswith("a/")}
    assert all(int(n[-10:-4]) >= 89 for n in a_side)   # last 5 s of a (t >= 44.5)
