"""Renaming a video keeps all work: folders, manifests, rig, database names, images.bin names."""

import json
import sqlite3
import struct

import pytest

from pc360.model_io import read_images_bin
from pc360.rename_video import rename_videos


def _write_images_bin(path, names):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(names)))
        for i, n in enumerate(names, 1):
            f.write(struct.pack("<I4d3dI", i, 1, 0, 0, 0, i, 0, 0, 1))
            f.write(n.encode() + b"\0")
            f.write(struct.pack("<Q", 2))
            f.write(struct.pack("<ddq", 1.5, 2.5, -1) + struct.pack("<ddq", 3.5, 4.5, 7))


def _workspace(tmp_path):
    clips, work = tmp_path / "clips", tmp_path / "work"
    clips.mkdir()
    (clips / "Passage U.mp4").write_bytes(b"x")
    (clips / "Other.mp4").write_bytes(b"y")
    names = []
    for vid in ("passage_u", "other"):
        for cam in ("cam0", "cam1"):
            (work / "images" / vid / cam).mkdir(parents=True)
            (work / "masks" / vid / cam).mkdir(parents=True)
            (work / "images" / vid / cam / "frame_000000.jpg").write_bytes(b"j")
            names.append(f"{vid}/{cam}/frame_000000.jpg")
        (work / "rigs").mkdir(exist_ok=True)
        (work / "rigs" / f"{vid}.json").write_text(json.dumps(
            [{"cameras": [{"image_prefix": f"{vid}/cam0/", "ref_sensor": True}]}]))
        (work / "manifests").mkdir(exist_ok=True)
        (work / "manifests" / f"{vid}.json").write_text(json.dumps(
            {"video_id": vid, "info": {"path": f"clips\\{'Passage U' if vid == 'passage_u' else 'Other'}.mp4"}}))
        (work / "manifests" / f"{vid}_select.txt").write_text("select")
        (work / "previews").mkdir(exist_ok=True)
        (work / "previews" / f"{vid}_views.jpg").write_bytes(b"p")
    con = sqlite3.connect(work / "database.db")
    con.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT UNIQUE, camera_id INTEGER)")
    con.executemany("INSERT INTO images (name, camera_id) VALUES (?, 1)", [(n,) for n in names])
    con.commit()
    con.close()
    (work / "sparse" / "0").mkdir(parents=True)
    _write_images_bin(work / "sparse" / "0" / "images.bin", names)
    (work / "image_list.txt").write_text("\n".join(names) + "\n")
    (work / "reports").mkdir()
    (work / "reports" / "reconstruct.json").write_text(json.dumps(
        {"images_per_video": {"passage_u": 2, "other": 2}, "models": [{"images_per_video": {"passage_u": 2}}]}))
    return clips, work


def test_rename_keeps_work(tmp_path):
    clips, work = _workspace(tmp_path)
    before = (work / "sparse" / "0" / "images.bin").stat().st_size
    rename_videos(work, clips, {"Passage U.mp4": "Passage T and part of U"})

    new = "passage_t_and_part_of_u"
    assert (clips / "Passage T and part of U.mp4").exists() and not (clips / "Passage U.mp4").exists()
    assert sorted(d.name for d in (work / "images").iterdir()) == ["other", new]
    assert (work / "masks" / new / "cam1").is_dir()
    assert json.loads((work / "rigs" / f"{new}.json").read_text())[0]["cameras"][0]["image_prefix"] == f"{new}/cam0/"
    man = json.loads((work / "manifests" / f"{new}.json").read_text())
    assert man["video_id"] == new and man["info"]["path"].endswith("Passage T and part of U.mp4")
    assert (work / "manifests" / f"{new}_select.txt").exists()
    assert (work / "previews" / f"{new}_views.jpg").exists()
    assert not (work / "rigs" / "passage_u.json").exists() and not (work / "manifests" / "passage_u.json").exists()

    con = sqlite3.connect(work / "database.db")
    db_names = sorted(n for n, in con.execute("SELECT name FROM images"))
    con.close()
    assert db_names == sorted(["other/cam0/frame_000000.jpg", "other/cam1/frame_000000.jpg",
                               f"{new}/cam0/frame_000000.jpg", f"{new}/cam1/frame_000000.jpg"])
    model = read_images_bin(work / "sparse" / "0" / "images.bin")
    assert sorted(model) == db_names
    size = (work / "sparse" / "0" / "images.bin").stat().st_size
    assert size == before + 2 * (len(new) - len("passage_u"))
    assert sorted((work / "image_list.txt").read_text().split()) == db_names
    rep = json.loads((work / "reports" / "reconstruct.json").read_text())
    assert rep["images_per_video"] == {new: 2, "other": 2} and rep["models"][0]["images_per_video"] == {new: 2}


def test_rename_refuses_collisions(tmp_path):
    clips, work = _workspace(tmp_path)
    with pytest.raises(ValueError):
        rename_videos(work, clips, {"Passage U.mp4": "Other copy", "Other.mp4": "other copy!"})
    with pytest.raises(ValueError):
        rename_videos(work, clips, {"Passage U.mp4": "a:b"})
    assert (clips / "Passage U.mp4").exists()
