"""Bridge model between two clips that the big mapper could not join (a clip junction or a long in-clip gap).

A bridge is a small, separate COLMAP model of the END of clip A and the START of clip B, made of many narrow
perspective views per frame. piece_warp (--bridge vidA=vidB:<dir>) and join_halves (--bridge <dir>/sp/<k>) read
the camera centres and rotations from it. Image names: <a|b>_t<time>_v<view>.jpg.

Three steps, all writing into one gap directory:

  python -m pc360.bridge views --gap <dir> --side a --clip A.mp4 --t0 <s> --t1 <s> [--step 1]
  python -m pc360.bridge views --gap <dir> --side b --clip B.mp4 --t0 0 --t1 20
  python -m pc360.bridge prep  --gap <dir> [--clahe] [--no-person-mask]
  python -m pc360.bridge run   --gap <dir> [--affine] [--guided]

Two view layouts:
* ring (default): 1400 px, 60 deg FOV, 4 pitch rings (-35, 0, 30, 60) x 12 yaws + zenith = 49 views per frame.
  Pairs: same side within 2 s; across sides only views of the same ring (or ring 60 deg with the zenith).
  Worked for 4 of 6 junctions in our tests.
* aimed (--aim "yaw,pitch;yaw,pitch;..." --fov F --size S): views pointed at one landmark both sides can see
  (pick it in the 360 player), a different FOV per side if the distance differs. Times are stored in 0.1 s and the
  directions in dirs.json. Pairs: every a view x every b view, same side within 1.5 s. Use with --clahe, --affine,
  --guided. This joined the hardest junction (pale stone seen from 10 m and from 3 m).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np

RING_DIRS = [(y, p) for p in (-35, 0, 30, 60) for y in range(0, 360, 30)] + [(0, 90)]
RING_SIZE, RING_FOV = 1400, 60.0


def remap_tables(yaw: float, pitch: float, fov: float, S: int, W: int, H: int):
    f = S / 2 / np.tan(np.radians(fov / 2))
    u, v = np.meshgrid(np.arange(S) - S / 2 + .5, np.arange(S) - S / 2 + .5)
    d = np.stack([u, v, np.full_like(u, f)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    y, p = np.radians(yaw), -np.radians(pitch)
    Rx = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    w = d @ (Ry @ Rx).T
    lon, lat = np.arctan2(w[..., 0], w[..., 2]), np.arcsin(-w[..., 1])
    return ((lon / np.pi + 1) / 2 * W - .5).astype(np.float32), ((0.5 - lat / np.pi) * H - .5).astype(np.float32)


def grab(clip: str, t: float):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", clip, "-frames:v", "1",
                          "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True).stdout
    return cv2.imdecode(np.frombuffer(raw, np.uint8), 1)


def cmd_views(a):
    gap = Path(a.gap); raw = gap / "raw"; raw.mkdir(parents=True, exist_ok=True)
    spec_p = gap / "dirs.json"
    if a.aim:
        dirs = [tuple(map(float, s.split(","))) for s in a.aim.split(";")]
        spec = json.loads(spec_p.read_text()) if spec_p.exists() else {"tdiv": 10, "dirs": [], "fov": {}, "size": a.size}
        if a.side in spec:
            raise SystemExit(f"side {a.side} already in {spec_p}; delete it (and raw/{a.side}_*) to redo")
        off = len(spec["dirs"])
        spec["dirs"] += [list(d) for d in dirs]; spec[a.side] = [off, off + len(dirs)]
        spec["fov"][a.side] = a.fov; spec["size"] = a.size
        size, fov, tdiv = a.size, a.fov, 10
    else:
        if spec_p.exists():
            raise SystemExit("this gap dir uses aimed views (dirs.json); use a new dir for ring views")
        dirs, off, size, fov, tdiv = RING_DIRS, 0, RING_SIZE, RING_FOV, 1
        if a.step < 1:
            raise SystemExit("ring views name frames by whole seconds: --step must be >= 1")
    cache, n = {}, 0
    for t in np.arange(a.t0, a.t1 + 1e-6, a.step):
        eq = grab(a.clip, t); H, W = eq.shape[:2]
        for k, (y, p) in enumerate(dirs):
            if k not in cache:
                cache[k] = remap_tables(y, p, fov, size, W, H)
            name = f"{a.side}_t{int(round(t * tdiv)):0{4 if tdiv > 1 else 3}d}_v{k + off:02d}.jpg"
            cv2.imwrite(str(raw / name), cv2.remap(eq, *cache[k], cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92]); n += 1
    if a.aim:
        spec_p.write_text(json.dumps(spec, indent=1))
    (gap / f"clip_{a.side}.txt").write_text(f"{a.clip}\n{a.t0} {a.t1} {a.step}\n")
    print(f"{n} views of side {a.side} -> {raw}")


def cmd_prep(a):
    gap = Path(a.gap); raw, views, cmask = gap / "raw", gap / "views", gap / "cmask"
    views.mkdir(exist_ok=True); cmask.mkdir(exist_ok=True)
    names = sorted(os.listdir(raw))
    cl = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    for n in names:  # CLAHE lifts texture in dark, low-contrast rock
        if not (views / n).exists():
            im = cv2.imread(str(raw / n))
            if a.clahe:
                lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB); lab[..., 0] = cl.apply(lab[..., 0])
                im = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            cv2.imwrite(str(views / n), im, [cv2.IMWRITE_JPEG_QUALITY, 94])
    todo = [n for n in names if not (cmask / f"{n}.png").exists()]
    if todo and not a.no_person_mask:
        from .person_mask import PersonSegmenter, dilate
        seg = PersonSegmenter()
        for i in range(0, len(todo), 4):
            ims = [cv2.imread(str(raw / n)) for n in todo[i:i + 4]]
            for n, m in zip(todo[i:i + 4], seg(ims)):
                cv2.imwrite(str(cmask / f"{n}.png"), np.where(dilate(m, 30) > 0, 0, 255).astype(np.uint8))
    elif todo:
        S = cv2.imread(str(raw / todo[0])).shape[:2]
        for n in todo:
            cv2.imwrite(str(cmask / f"{n}.png"), np.full(S, 255, np.uint8))
    aimed = (gap / "dirs.json").exists()

    def key(n):  # a_t055_v13.jpg
        s, t, v = n[:-4].split("_"); k = int(v[1:])
        return s, int(t[1:]) / (10 if aimed else 1), (k // 12 if k < 48 else 4)
    K = {n: key(n) for n in names}
    pairs = []
    for x, y in itertools.combinations(names, 2):
        (s1, t1, r1), (s2, t2, r2) = K[x], K[y]
        if s1 == s2:
            ok = abs(t1 - t2) <= (1.5 if aimed else 2)
        else:
            ok = aimed or r1 == r2 or {r1, r2} == {3, 4}
        if ok:
            pairs.append(f"{x} {y}")
    (gap / "pairs.txt").write_text("\n".join(pairs) + "\n")
    for s in "ab":
        (gap / f"list_{s}.txt").write_text("\n".join(n for n in names if n[0] == s) + "\n")
    print(len(names), "views,", len(pairs), "pairs")


def cmd_run(a):
    from .reconstruct import colmap_exe
    gap = Path(a.gap); C = colmap_exe()
    spec = json.loads((gap / "dirs.json").read_text()) if (gap / "dirs.json").exists() else None
    db = gap / "b.db"
    X = ["--FeatureExtraction.use_gpu", "1" if a.gpu else "0", "--SiftExtraction.max_num_features", str(a.max_features)]
    if a.affine:
        X += ["--SiftExtraction.estimate_affine_shape", "1", "--SiftExtraction.domain_size_pooling", "1"]

    def run(args, log):
        with open(gap / log, "a") as fh:
            r = subprocess.run([C] + args + ["--log_target", "stderr"], stdout=fh, stderr=subprocess.STDOUT)
        if r.returncode:
            raise SystemExit(f"COLMAP failed, see {gap / log}")
    for s in "ab":
        S, F = (spec["size"], spec["fov"][s]) if spec else (RING_SIZE, RING_FOV)
        f = S / 2 / np.tan(np.radians(F / 2))
        run(["feature_extractor", "--database_path", str(db), "--image_path", str(gap / "views"),
             "--image_list_path", str(gap / f"list_{s}.txt"), "--ImageReader.mask_path", str(gap / "cmask"),
             "--ImageReader.camera_model", "PINHOLE", "--ImageReader.single_camera", "1",
             "--ImageReader.camera_params", f"{f},{f},{S / 2},{S / 2}"] + X, "features.log")
    run(["matches_importer", "--database_path", str(db), "--match_list_path", str(gap / "pairs.txt"),
         "--match_type", "pairs", "--FeatureMatching.use_gpu", "1" if a.gpu else "0",
         "--FeatureMatching.guided_matching", "1" if a.guided else "0"], "match.log")
    (gap / "sp").mkdir(exist_ok=True)
    run(["mapper", "--database_path", str(db), "--image_path", str(gap / "views"), "--output_path", str(gap / "sp"),
         "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_principal_point", "0",
         "--Mapper.ba_refine_extra_params", "0", "--Mapper.init_min_num_inliers", str(a.init_inliers)], "mapper.log")
    print("models:", sorted(p.name for p in (gap / "sp").iterdir()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("views"); v.add_argument("--gap", required=True); v.add_argument("--side", choices="ab", required=True)
    v.add_argument("--clip", required=True); v.add_argument("--t0", type=float, required=True)
    v.add_argument("--t1", type=float, required=True); v.add_argument("--step", type=float, default=1.0)
    v.add_argument("--aim", help='aimed views "yaw,pitch;..." (deg; yaw 0 = equirect centre, pitch up +)')
    v.add_argument("--fov", type=float, default=60.0); v.add_argument("--size", type=int, default=1000)
    p = sub.add_parser("prep"); p.add_argument("--gap", required=True); p.add_argument("--clahe", action="store_true")
    p.add_argument("--no-person-mask", action="store_true", help="skip Mask R-CNN (no PyTorch needed)")
    r = sub.add_parser("run"); r.add_argument("--gap", required=True); r.add_argument("--affine", action="store_true")
    r.add_argument("--guided", action="store_true"); r.add_argument("--max-features", type=int, default=12000)
    r.add_argument("--init-inliers", type=int, default=50); r.add_argument("--cpu", dest="gpu", action="store_false")
    a = ap.parse_args()
    {"views": cmd_views, "prep": cmd_prep, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
