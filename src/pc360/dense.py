"""Chunked dense reconstruction (COLMAP PatchMatch stereo + fusion) of a finished sparse model.

The registered frames of each clip are taken every --frame-step frames and cut into chunks of
--chunk-frames consecutive frames (with --overlap). Per chunk (dense/chunk_<k>/):
  1. image_deleter -> sub-model with only the chunk's views (image_undistorter's image list does not filter)
  2. image_undistorter --max_image_size  -> ws/ (images, sparse, stereo configs)
  3. patch-match.cfg: --src source images per view instead of COLMAP's 20
  4. patch_match_stereo (geometric consistency)        [GPU]
  5. stereo_fusion with the person masks             -> ws/fused.ply + fused.ply.vis
  6. names.txt = vis index -> image name; depth/normal maps and undistorted images are deleted.
A chunk is done when chunk_<k>/done exists; reruns skip done chunks (resumable).

Throttling: COLMAP runs at below-normal CPU priority. Before each chunk the run waits while
dense/PAUSE exists, and while free disk space is below the chunk's need + --keep-free-gb.
The fused clouds are in model coordinates: pc360.dense_merge levels, scales and joins them.

Usage:
    python -m pc360.dense --work data/work/<ws> --model 0 [--frame-step 2] [--chunk-frames 120]
        [--max-size 800] [--src 10] [--iters 3] [--keep-free-gb 15] [--only 3] [--plan]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from .reconstruct import colmap_exe
from .split_export import read_images

BELOW_NORMAL = 0x00004000
MB_PER_VIEW_AT_1000 = 32.0  # depth + normal maps, photometric + geometric, measured on a 240-view chunk (7.1 GB) + images


def log(msg: str) -> None:
    print(f"[dense] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def plan_chunks(model_dir: Path, frame_step: int, chunk_frames: int, overlap: int) -> list[dict]:
    frames = defaultdict(lambda: defaultdict(list))
    for name, _ in read_images(model_dir / "images.bin").values():
        vid, cam, f = name.split("/")
        frames[vid][int(re.search(r"\d+", f).group())].append(name)
    chunks = []
    for vid in sorted(frames):
        fr = sorted(frames[vid])[::frame_step]
        step = max(1, chunk_frames - overlap)
        starts = list(range(0, max(1, len(fr) - overlap), step))
        for s in starts:
            sel = fr[s:s + chunk_frames]
            if len(sel) < max(5, overlap + 1) and chunks and chunks[-1]["vid"] == vid:
                continue
            chunks.append({"vid": vid, "frames": [sel[0], sel[-1]], "n_frames": len(sel),
                           "images": sorted(n for k in sel for n in frames[vid][k])})
    return chunks


def run(cmd: list[str], logf: Path, low_priority: bool = True) -> None:
    with open(logf, "a", encoding="utf-8") as lf:
        lf.write(f"\n$ {' '.join(cmd)}\n")
        lf.flush()
        flags = BELOW_NORMAL if (low_priority and sys.platform == "win32") else 0
        r = subprocess.run(cmd + ["--log_target", "stderr", "--log_color", "0"], stdout=lf, stderr=lf,
                           creationflags=flags)
    if r.returncode:
        raise RuntimeError(f"{cmd[1]} failed ({r.returncode}), see {logf}")


def wait_ok(dense: Path, need_gb: float, keep_free_gb: float) -> None:
    said = set()
    while True:
        if (dense / "PAUSE").exists():
            if "pause" not in said:
                log("paused (dense/PAUSE exists); waiting"); said.add("pause")
            time.sleep(60); continue
        free = shutil.disk_usage(dense).free / 1e9
        if free < need_gb + keep_free_gb:
            if "disk" not in said:
                log(f"waiting for disk: {free:.0f} GB free, chunk needs {need_gb:.0f} + {keep_free_gb:.0f} GB"); said.add("disk")
            time.sleep(300); continue
        return


def do_chunk(work: Path, model_dir: Path, all_names: list[str], k: int, ch: dict, a) -> dict:
    d = work / "dense" / f"chunk_{k:03d}"
    if (d / "done").exists():
        return json.loads((d / "done").read_text())
    d.mkdir(parents=True, exist_ok=True)
    C = colmap_exe()
    lg = d / "colmap.log"
    t0 = time.time()
    keep = set(ch["images"])
    need_gb = len(keep) * MB_PER_VIEW_AT_1000 * (a.max_size / 1000) ** 2 / 1000
    wait_ok(work / "dense", need_gb, a.keep_free_gb)
    log(f"chunk {k}: {ch['vid']} frames {ch['frames'][0]}-{ch['frames'][1]} ({len(keep)} views, ~{need_gb:.0f} GB temp)")
    ws = d / "ws"
    if ws.exists():
        shutil.rmtree(ws)  # unfinished earlier attempt
    sub = d / "sub"
    sub.mkdir(exist_ok=True)
    (d / "delete.txt").write_text("\n".join(n for n in all_names if n not in keep), encoding="utf-8")
    run([C, "image_deleter", "--input_path", str(model_dir), "--output_path", str(sub),
         "--image_names_path", str(d / "delete.txt")], lg)
    run([C, "image_undistorter", "--image_path", str(work / "images"), "--input_path", str(sub),
         "--output_path", str(ws), "--max_image_size", str(a.max_size)], lg)
    shutil.rmtree(sub)
    (d / "delete.txt").unlink()
    cfg = ws / "stereo" / "patch-match.cfg"
    cfg.write_text(re.sub(r"__auto__, \d+", f"__auto__, {a.src}", cfg.read_text()))
    t1 = time.time()
    run([C, "patch_match_stereo", "--workspace_path", str(ws),
         "--PatchMatchStereo.max_image_size", str(a.max_size),
         "--PatchMatchStereo.num_iterations", str(a.iters),
         "--PatchMatchStereo.window_step", str(a.window_step),
         "--PatchMatchStereo.geom_consistency", "true"], lg)
    t2 = time.time()
    masks = ws / "masks"
    n_mask = 0
    for n in keep:
        src = work / "masks" / f"{n}.png"
        if src.exists():
            (masks / n).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, masks / f"{n}.png")
            n_mask += 1
    fus = [C, "stereo_fusion", "--workspace_path", str(ws), "--output_path", str(d / "fused.ply"),
           "--input_type", "geometric", "--StereoFusion.num_threads", str(a.threads)]
    if n_mask:
        fus += ["--StereoFusion.mask_path", str(masks)]
    run(fus, lg)
    t3 = time.time()
    names = [n for n, _ in read_images(ws / "sparse" / "images.bin").values()]  # file order = vis index
    (d / "names.txt").write_text("\n".join(names), encoding="utf-8")
    shutil.rmtree(ws)
    rep = {"chunk": k, "vid": ch["vid"], "frames": ch["frames"], "views": len(keep),
           "prepare_s": round(t1 - t0), "patch_match_s": round(t2 - t1), "fusion_s": round(t3 - t2),
           "fused_mb": round((d / "fused.ply").stat().st_size / 1e6, 1)}
    (d / "done").write_text(json.dumps(rep))
    log(f"chunk {k} done: patch match {rep['patch_match_s']} s ({rep['patch_match_s'] / len(keep):.1f} s/view), "
        f"fusion {rep['fusion_s']} s, {rep['fused_mb']} MB")
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--model", default="0")
    ap.add_argument("--frame-step", type=int, default=2)
    ap.add_argument("--chunk-frames", type=int, default=120)
    ap.add_argument("--overlap", type=int, default=6)
    ap.add_argument("--max-size", type=int, default=800)
    ap.add_argument("--src", type=int, default=10, help="source images per view")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--window-step", type=int, default=1)
    ap.add_argument("--threads", type=int, default=-1, help="fusion CPU threads")
    ap.add_argument("--keep-free-gb", type=float, default=15)
    ap.add_argument("--only", type=int, action="append", help="run only these chunk numbers")
    ap.add_argument("--plan", action="store_true", help="print the chunk plan and stop")
    a = ap.parse_args(argv)
    work = a.work
    model_dir = work / "sparse" / a.model
    dense = work / "dense"
    dense.mkdir(exist_ok=True)
    chunks = plan_chunks(model_dir, a.frame_step, a.chunk_frames, a.overlap)
    (dense / "plan.json").write_text(json.dumps([{k: v for k, v in c.items() if k != "images"} | {"views": len(c["images"])}
                                                 for c in chunks], indent=1))
    views = sum(len(c["images"]) for c in chunks)
    log(f"{len(chunks)} chunks, {views} views (frame step {a.frame_step}, {a.max_size} px, src {a.src}, iters {a.iters})")
    if a.plan:
        return 0
    all_names = [n for n, _ in read_images(model_dir / "images.bin").values()]
    reps = []
    for k, ch in enumerate(chunks):
        if a.only and k not in a.only:
            continue
        reps.append(do_chunk(work, model_dir, all_names, k, ch, a))
        done = [r for r in reps if r]
        pm = sum(r["patch_match_s"] + r["fusion_s"] + r["prepare_s"] for r in done)
        v = sum(r["views"] for r in done)
        left = sum(len(c["images"]) for i, c in enumerate(chunks) if not (dense / f"chunk_{i:03d}" / "done").exists())
        if v:
            log(f"progress: {len(chunks) - sum(1 for i in range(len(chunks)) if not (dense / f'chunk_{i:03d}' / 'done').exists())}"
                f"/{len(chunks)} chunks; ~{left * pm / v / 3600:.1f} h left at this run's pace")
    (work / "reports").mkdir(exist_ok=True)
    (work / "reports" / "dense.json").write_text(json.dumps(
        [json.loads((dense / f"chunk_{i:03d}" / "done").read_text()) for i in range(len(chunks))
         if (dense / f"chunk_{i:03d}" / "done").exists()], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
