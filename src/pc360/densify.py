"""Strengthen weak joins in an existing workspace without redoing the work.

1. add_frames: extract extra frames for a time range of one video (blur filter off by default),
   e.g. where a fogged lens or a fast crawl left a gap. Existing images are kept unchanged.
2. new images get features; the rig config is re-applied so they join their rig frames.
3. targeted matching (COLMAP matches_importer, GPU): each new frame against its neighbours
   in the same video, plus "links": every view of a time range of video A against every
   view of a time range of video B (where two walks meet but cross-video matching found nothing).

Then rerun the mapper: python -m pc360.reconstruct --work <ws> --resume (after removing logs/5_mapper.done).

Usage:
    python -m pc360.densify --work data/work/<ws> --clips data/clips --spec joins.json
joins.json:
    {"add_frames": [{"video": "<file>.mp4", "from": 86, "to": 106, "fps": 4}],
     "links": [{"a": "<file>.mp4", "a_from": 262, "a_to": 283, "b": "<file>.mp4", "b_from": 0, "b_to": 20}],
     "neighbours": 6, "link_frames": 40}
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .geometry import View, equirect_latitudes, remap_tables
from .preprocess import (Settings, _ffmpeg_base, _ffmpeg_error, _read_exact, _stderr_file, build_equirect_mask,
                         probe, video_id_from_path)
from .reconstruct import merged_rig_config, run_colmap, video_ids


def log(msg: str) -> None:
    print(f"[densify] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def _manifest(work: Path, vid: str) -> dict:
    return json.loads((work / "manifests" / f"{vid}.json").read_text())


def add_frames(video: Path, work: Path, t0: float, t1: float, fps: float, blur_filter: bool = False,
               hwaccel: str | None = None) -> list[str]:
    """Extract the sharpest frame of every 1/fps window in [t0, t1] that has no kept frame yet.

    Returns the new image names (<vid>/cam<k>/frame_<n>.jpg). With blur_filter=False the frames
    are kept however soft they are (fogged lens): a soft frame still beats a hole in the chain.
    """
    vid = video_id_from_path(video)
    man = _manifest(work, vid)
    s = Settings(**man["settings"])
    if hwaccel is not None:
        s.hwaccel = hwaccel
    info = probe(video)
    last = int(info.duration * info.fps) - 1
    a, b = max(0, int(t0 * info.fps)), min(last, int(math.ceil(t1 * info.fps)))
    win = lambda n: int(math.floor(n / info.fps * fps + 1e-9))  # noqa: E731
    existing = {f["index"] for f in man["kept"]}
    taken = {win(i) for i in existing}
    med = float(np.median([f["sharpness"] for f in man["kept"]]))

    views = [View(**v) for v in man["views"]]
    eq_mask = build_equirect_mask(info.width, info.height, s)
    tables = {v.name: remap_tables(v, info.width, info.height) for v in views}
    vmask = {v.name: cv2.imencode(".png", cv2.remap(eq_mask, *tables[v.name], cv2.INTER_NEAREST,
                                                    borderMode=cv2.BORDER_WRAP))[1].tobytes() for v in views}
    aw, ah = s.analysis_width, s.analysis_width // 2
    keep_rows = equirect_latitudes(ah) >= s.mask_below_deg if not s.mask_image else np.ones(ah, bool)
    params = [cv2.IMWRITE_JPEG_QUALITY, s.jpeg_quality]

    log(f"{vid}: frames {a}..{b} ({t0:.1f}-{t1:.1f} s) at {fps} fps, {len(taken & set(map(win, range(a, b + 1))))}"
        f" windows already have a frame")
    cmd = _ffmpeg_base(s) + ["-i", str(video), "-vf", f"select='between(n,{a},{b})'", "-fps_mode", "passthrough",
                             "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    errp, errf = _stderr_file(work, f"{vid}_add_{int(t0)}_{int(t1)}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf)
    nbytes = info.width * info.height * 3
    added: list[dict] = []
    names: list[str] = []

    def write(img: np.ndarray, n: int, sharp: float) -> None:
        name = f"frame_{n:06d}.jpg"

        def one(v: View) -> None:
            out = cv2.remap(img, *tables[v.name], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            cv2.imencode(".jpg", out, params)[1].tofile(str(work / "images" / vid / v.name / name))
            (work / "masks" / vid / v.name / f"{name}.png").write_bytes(vmask[v.name])

        with ThreadPoolExecutor(max_workers=s.threads) as pool:
            list(pool.map(one, views))
        added.append({"index": n, "time": n / info.fps, "sharpness": sharp, "kept": True, "reason": "added"})
        names.extend(f"{vid}/{v.name}/{name}" for v in views)

    best = None  # (sharpness, n, img)
    n = a
    while n <= b:
        raw = _read_exact(proc.stdout, nbytes)
        if raw is None or len(raw) < nbytes:
            break
        w = win(n)
        if w not in taken:
            img = np.frombuffer(raw, np.uint8).reshape(info.height, info.width, 3)
            g = cv2.cvtColor(cv2.resize(img, (aw, ah), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)[keep_rows]
            sharp = float(cv2.Laplacian(g, cv2.CV_32F).var())
            if best is not None and win(best[1]) != w:
                write(best[2], best[1], best[0])
                best = None
            if best is None or sharp > best[0]:
                best = (sharp, n, img.copy())
        n += 1
    if best is not None:
        write(best[2], best[1], best[0])
    proc.stdout.close()
    rc = proc.wait()
    errf.close()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed (exit {rc}): {_ffmpeg_error(errp)}")
    if blur_filter:
        soft = [f for f in added if f["sharpness"] < s.blur_ratio * med]
        for f in soft:  # remove again
            for v in views:
                nm = f"frame_{f['index']:06d}.jpg"
                (work / "images" / vid / v.name / nm).unlink()
                (work / "masks" / vid / v.name / f"{nm}.png").unlink()
                names.remove(f"{vid}/{v.name}/{nm}")
        added = [f for f in added if f not in soft]

    man = _manifest(work, vid)
    man["kept"] = sorted(man["kept"] + added, key=lambda f: f["index"])
    man["n_images"] += len(added) * len(views)
    man.setdefault("added", []).append({"from": t0, "to": t1, "fps": fps, "frames": len(added),
                                        "blur_filter": blur_filter})
    (work / "manifests" / f"{vid}.json").write_text(json.dumps(man, indent=2))
    soft_n = sum(f["sharpness"] < s.blur_ratio * med for f in added)
    log(f"  added {len(added)} frames ({len(names)} images, {soft_n} below the usual blur limit)")
    if s.person_mask and names:
        from .person_mask import apply_person_masks
        apply_person_masks(work, vid, score=s.person_score, images=[work / "images" / n for n in names])
    return names


def frames_of(work: Path, vid: str) -> list[tuple[int, float]]:
    """(frame index, time) of every frame that has images, in order."""
    man = _manifest(work, vid)
    have = {int(p.name[6:12]) for p in (work / "images" / vid / man["views"][0]["name"]).glob("frame_*.jpg")}
    return [(f["index"], f["time"]) for f in man["kept"] if f["index"] in have]


def _names(work: Path, vid: str, idx: int) -> list[str]:
    return [f"{vid}/{v['name']}/frame_{idx:06d}.jpg" for v in _manifest(work, vid)["views"]]


def neighbour_pairs(work: Path, new_names: list[str], k: int) -> set[tuple[str, str]]:
    """All views of each new frame against all views of the k nearest frames before and after it."""
    pairs = set()
    by_vid: dict[str, set[int]] = {}
    for n in new_names:
        v, _, f = n.split("/")
        by_vid.setdefault(v, set()).add(int(f[6:12]))
    for vid, new in by_vid.items():
        order = [i for i, _ in frames_of(work, vid)]
        pos = {i: p for p, i in enumerate(order)}
        for i in new:
            p = pos[i]
            for j in order[max(0, p - k):p] + order[p + 1:p + 1 + k]:
                for x in _names(work, vid, i):
                    for y in _names(work, vid, j):
                        pairs.add(tuple(sorted((x, y))))
    return pairs


def link_pairs(work: Path, link: dict, clips: Path, max_frames: int) -> set[tuple[str, str]]:
    def pick(video: str, t0: float, t1: float) -> list[int]:
        vid = video_id_from_path(clips / video)
        fr = [i for i, t in frames_of(work, vid) if t0 <= t <= t1]
        if len(fr) > max_frames:
            fr = [fr[round(j * (len(fr) - 1) / (max_frames - 1))] for j in range(max_frames)]
        return [n for i in fr for n in _names(work, vid, i)]

    A = pick(link["a"], link["a_from"], link["a_to"])
    B = pick(link["b"], link["b_from"], link["b_to"])
    return {tuple(sorted((x, y))) for x in A for y in B}


def unify_cameras(db: Path) -> None:
    """Give every image of a view folder the folder's first camera; drop orphan cameras.

    A second feature_extractor run creates new cameras for new images in the same folder, and
    rig_configurator then aborts (one sensor, two cameras). The views are identical, so merging is exact.
    """
    con = sqlite3.connect(db)
    with con:
        first: dict[str, int] = {}
        for name, cam in con.execute("SELECT name, camera_id FROM images ORDER BY camera_id"):
            first.setdefault(name.rsplit("/", 1)[0], cam)
        for folder, cam in first.items():
            con.execute("UPDATE images SET camera_id = ? WHERE substr(name, 1, ?) = ?",
                        (cam, len(folder) + 1, folder + "/"))
        con.execute("DELETE FROM cameras WHERE camera_id NOT IN (SELECT DISTINCT camera_id FROM images)")
    con.close()


def extract_new_features(work: Path, names: list[str], max_features: int, tag: str) -> None:
    lst = work / f"image_list_{tag}.txt"
    lst.write_text("\n".join(sorted(names)) + "\n")
    run_colmap(work, f"8_features_{tag}", [
        "feature_extractor", "--database_path", str(work / "database.db"), "--image_path", str(work / "images"),
        "--image_list_path", str(lst), "--ImageReader.mask_path", str(work / "masks"),
        "--ImageReader.camera_model", "PINHOLE", "--ImageReader.single_camera_per_folder", "1",
        "--FeatureExtraction.use_gpu", "1", "--SiftExtraction.max_num_features", str(max_features)])
    unify_cameras(work / "database.db")
    run_colmap(work, f"8_rig_{tag}", [
        "rig_configurator", "--database_path", str(work / "database.db"),
        "--rig_config_path", str(merged_rig_config(work, video_ids(work)))])


def chain_pairs(work: Path, clips: Path, videos: list[str], seconds: float, max_frames: int = 25
                ) -> set[tuple[str, str]]:
    """Pairs linking the last `seconds` of each clip with the first `seconds` of the next one.

    For a single pass filmed as consecutive clips (sorted by name), where the next clip starts
    where the previous one stopped.
    """
    pairs: set[tuple[str, str]] = set()
    for a, b in zip(videos, videos[1:]):
        fa = frames_of(work, video_id_from_path(clips / a))
        if not fa or not frames_of(work, video_id_from_path(clips / b)):
            continue
        end = fa[-1][1]
        lp = link_pairs(work, {"a": a, "a_from": end - seconds, "a_to": end,
                               "b": b, "b_from": 0.0, "b_to": seconds}, clips, max_frames)
        log(f"chain {a} -> {b}: {len(lp)} pairs")
        pairs |= lp
    return pairs


def match_pairs(work: Path, pairs: set[tuple[str, str]], tag: str, resume: bool = False) -> None:
    f = work / f"pairs_{tag}.txt"
    f.write_text("".join(f"{a} {b}\n" for a, b in sorted(pairs)))
    log(f"matching {len(pairs)} image pairs ({f.name})")
    run_colmap(work, f"9_match_{tag}", [
        "matches_importer", "--database_path", str(work / "database.db"),
        "--match_list_path", str(f), "--match_type", "pairs", "--FeatureMatching.use_gpu", "1"], resume)


def run_spec(work: Path, clips: Path, spec: dict, tag: str, max_features: int = 4096) -> dict:
    new: list[str] = []
    for a in spec.get("add_frames", []):
        new += add_frames(clips / a["video"], work, a["from"], a["to"], a["fps"], a.get("blur_filter", False))
    if new:
        extract_new_features(work, new, max_features, tag)
    pairs = neighbour_pairs(work, new, spec.get("neighbours", 6)) if new else set()
    for ln in spec.get("links", []):
        lp = link_pairs(work, ln, clips, spec.get("link_frames", 40))
        log(f"link {ln['a'][:30]} <-> {ln['b'][:30]}: {len(lp)} pairs")
        pairs |= lp
    if pairs:
        match_pairs(work, pairs, tag)
    return {"new_images": len(new), "pairs": len(pairs)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--max-features", type=int, default=4096)
    a = p.parse_args(argv)
    print(run_spec(a.work, a.clips, json.loads(a.spec.read_text(encoding="utf-8")), a.spec.stem, a.max_features))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
