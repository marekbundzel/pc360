import json
import sqlite3

import numpy as np

from pc360 import auto_densify as ad


def test_weak_spans_merge_and_pad():
    t = np.arange(20) * 0.5
    s = np.full(19, 1000.0)
    s[5] = 20       # weak cut 2.5-3.0 s
    s[7] = 50       # close to the first: merged
    s[15] = 0       # separate
    spans = ad.weak_spans({"time": t, "inliers": s, "pairs": np.ones(19)}, frac=0.1, pad=1.0)
    assert len(spans) == 2
    assert spans[0]["from"] == 1.5 and spans[0]["to"] == 5.0 and len(spans[0]["cuts"]) == 2
    assert spans[0]["weakest"] == 20
    assert spans[1]["cuts"][0]["t"] == 7.5


def test_cut_scores_from_database(tmp_path):
    w = tmp_path
    vid, views = "clip", ["cam0", "cam1"]
    idx = [0, 15, 30, 45, 60]
    (w / "manifests").mkdir()
    (w / "manifests" / f"{vid}.json").write_text(json.dumps({
        "views": [{"name": v} for v in views],
        "kept": [{"index": i, "time": i / 30} for i in idx]}))
    for v in views:
        (w / "images" / vid / v).mkdir(parents=True)
        for i in idx:
            (w / "images" / vid / v / f"frame_{i:06d}.jpg").write_bytes(b"")
    con = sqlite3.connect(w / "database.db")
    con.execute("CREATE TABLE images (image_id INTEGER, name TEXT)")
    con.execute("CREATE TABLE two_view_geometries (pair_id INTEGER, rows INTEGER)")
    ids = {}
    for v in views:
        for i in idx:
            ids[(v, i)] = len(ids) + 1
            con.execute("INSERT INTO images VALUES (?, ?)", (ids[(v, i)], f"{vid}/{v}/frame_{i:06d}.jpg"))

    def pair(a, b, n):
        a, b = sorted((ids[a], ids[b]))
        con.execute("INSERT INTO two_view_geometries VALUES (?, ?)", (a * ad.MAX_ID + b, n))

    pair(("cam0", 0), ("cam0", 15), 100)
    pair(("cam1", 0), ("cam0", 15), 50)
    pair(("cam0", 0), ("cam0", 30), 40)   # crosses cuts 0 and 1
    pair(("cam0", 15), ("cam1", 30), 10)  # below min_inliers
    pair(("cam0", 45), ("cam0", 60), 80)
    pair(("cam0", 0), ("cam1", 0), 500)   # same frame: ignored
    con.commit()
    con.close()
    sc = ad.cut_scores(w, min_inliers=15, window=10)[vid]
    assert list(sc["inliers"]) == [190, 40, 0, 80]
    assert list(sc["pairs"]) == [3, 1, 0, 1]
    spans = ad.weak_spans(sc, frac=0.5, pad=0.0)
    assert [c["t"] for sp in spans for c in sp["cuts"]] == [1.0]
