"""M1: per-video preprocessing.

equirect MP4 -> sharp, non-duplicate frames -> 6-8 perspective views per frame
+ operator masks + COLMAP rig config.

Output layout inside the work directory (one shared workspace for all videos):

    images/<video_id>/cam<k>/frame_<n>.jpg      n = source frame index, k = view index
    masks/<video_id>/cam<k>/frame_<n>.jpg.png   COLMAP mask (0 = ignore)
    rigs/<video_id>.json                        COLMAP rig_configurator config
    manifests/<video_id>.json                   kept frames, sharpness, settings
    previews/<video_id>_*.jpg                   mask overlay + view contact sheet

Usage:
    python -m pc360.preprocess data/clips/A.mp4 --work data/work/m1
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .geometry import View, default_views, equirect_latitudes, quat_wxyz, remap_tables


@dataclass
class Settings:
    fps: float = 2.0                 # target frames per second kept
    candidate_fps: float = 0.0       # 0 = analyse every decoded frame
    analysis_width: int = 2048       # equirect width used for blur/duplicate scoring
    blur_ratio: float = 0.5          # drop frame if sharpness < blur_ratio * median
    max_blur_gap: float = 1.5        # keep a blurry frame anyway if dropping it leaves a gap >= this (s); 0 = off
    dup_threshold: float = 1.5       # drop frame if mean abs diff to last kept < this (0-255 scale)
    mask_below_deg: float = -55.0    # operator mask: ignore everything below this latitude
    mask_image: str | None = None    # optional equirect mask image (white = keep), overrides latitude mask
    min_view_keep: float = 0.05      # drop a view whose mask keeps less than this fraction
    n_horizontal: int = 6
    fov_deg: float = 90.0
    view_size: int = 0               # 0 = match source resolution (fov/360 * width)
    up_view: bool = True
    down_view: bool = True
    jpeg_quality: int = 95
    hwaccel: str = "auto"            # passed to ffmpeg -hwaccel; "none" disables
    threads: int = 8
    person_mask: bool = False        # also mask people (operator) with Mask R-CNN (needs PyTorch)
    person_score: float = 0.5


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    duration: float
    codec: str


@dataclass
class FrameScore:
    index: int
    time: float
    sharpness: float
    kept: bool = False
    reason: str = ""


@dataclass
class Result:
    video_id: str
    info: VideoInfo
    views: list[str]
    frames: list[FrameScore] = field(default_factory=list)
    n_images: int = 0
    seconds: float = 0.0


def log(msg: str) -> None:
    print(f"[preprocess] {msg}", file=sys.stderr, flush=True)


def video_id_from_path(path: Path) -> str:
    ascii_stem = unicodedata.normalize("NFKD", path.stem).encode("ascii", "ignore").decode()
    s = re.sub(r"[^0-9a-zA-Z]+", "_", ascii_stem).strip("_").lower()
    return s or "video"


def probe(path: Path) -> VideoInfo:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate,codec_name:format=duration",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True).stdout
    d = json.loads(out)
    st = d["streams"][0]
    num, den = (st.get("avg_frame_rate") or st["r_frame_rate"]).split("/")
    fps = float(num) / float(den) if float(den) else 30.0
    info = VideoInfo(str(path), int(st["width"]), int(st["height"]), fps,
                     float(d["format"]["duration"]), st["codec_name"])
    if abs(info.width - 2 * info.height) > 2:
        raise ValueError(f"{path.name}: {info.width}x{info.height} is not 2:1 equirectangular")
    return info


_AUTO_HWACCEL: str | None = None


def resolve_hwaccel(name: str) -> str:
    """Map "auto" to a decoder that works now: cuda, then d3d11va, else software ("none").

    ffmpeg's own "-hwaccel auto" picks DXVA2 on Windows, which crashes ffmpeg when no desktop
    session is active (user disconnected / remote control only).
    """
    global _AUTO_HWACCEL
    if name != "auto":
        return name
    if _AUTO_HWACCEL is None:
        _AUTO_HWACCEL = "none"
        for hw in ("cuda", "d3d11va"):
            rc = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-init_hw_device", hw,
                                 "-f", "lavfi", "-i", "nullsrc=s=64x64", "-t", "0.1", "-f", "null", "-"],
                                capture_output=True).returncode
            if rc == 0:
                _AUTO_HWACCEL = hw
                break
        log(f"video decoding: hwaccel {_AUTO_HWACCEL}")
    return _AUTO_HWACCEL


def _ffmpeg_base(s: Settings) -> list[str]:
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    hw = resolve_hwaccel(s.hwaccel) if s.hwaccel else "none"
    if hw != "none":
        cmd += ["-hwaccel", hw]
    return cmd


def select_expr(indices: list[int]) -> str:
    """ffmpeg select expression keeping exactly these frame numbers.

    Written as a balanced tree of sums: a flat 'eq(n,a)+eq(n,b)+...' chain fails to parse in
    ffmpeg once it has a few hundred terms; the tree keeps the nesting depth at ~log2(n).
    """
    if not indices:
        raise ValueError("no frames selected")

    def tree(v: list[int]) -> str:
        if len(v) == 1:
            return f"eq(n,{v[0]})"
        m = len(v) // 2
        return f"({tree(v[:m])}+{tree(v[m:])})"

    return tree(sorted(indices))


def _stderr_file(work: Path, name: str):
    """ffmpeg stderr goes to a file: a PIPE that is only read at the end can fill up and deadlock."""
    p = work / "logs" / f"ffmpeg_{name}.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p, open(p, "wb")


def _ffmpeg_error(p: Path) -> str:
    t = p.read_text(errors="replace").strip()
    return t[-2000:] if len(t) > 2000 else t


def _read_exact(stream, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None if not buf else bytes(buf)
        buf += chunk
    return bytes(buf)


def build_equirect_mask(width: int, height: int, s: Settings) -> np.ndarray:
    """uint8 mask, 255 = use, 0 = ignore (operator)."""
    if s.mask_image:
        m = cv2.imread(s.mask_image, cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(s.mask_image)
        m = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
        return np.where(m > 127, 255, 0).astype(np.uint8)
    lat = equirect_latitudes(height)
    rows = np.where(lat < s.mask_below_deg, 0, 255).astype(np.uint8)
    return np.repeat(rows[:, None], width, axis=1)


def score_frames(info: VideoInfo, s: Settings, work: Path,
                 vid: str) -> tuple[list[FrameScore], dict[int, np.ndarray]]:
    """Pass 1: decode a small grey copy of every frame, score sharpness, keep thumbnails."""
    aw = s.analysis_width
    ah = aw // 2
    keep_rows = equirect_latitudes(ah) >= s.mask_below_deg if not s.mask_image else np.ones(ah, bool)
    vf = f"scale={aw}:{ah}:flags=area,format=gray"
    if s.candidate_fps > 0:
        vf = f"fps={s.candidate_fps}," + vf
    cmd = _ffmpeg_base(s) + ["-i", info.path, "-vf", vf, "-fps_mode", "passthrough",
                             "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    errp, errf = _stderr_file(work, f"{vid}_pass1")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf)
    scores: list[FrameScore] = []
    thumbs: dict[int, np.ndarray] = {}
    n = 0
    step_fps = s.candidate_fps if s.candidate_fps > 0 else info.fps
    while True:
        raw = _read_exact(proc.stdout, aw * ah)
        if raw is None or len(raw) < aw * ah:
            break
        g = np.frombuffer(raw, np.uint8).reshape(ah, aw)[keep_rows]
        sharp = float(cv2.Laplacian(g, cv2.CV_32F).var())
        scores.append(FrameScore(n, n / step_fps, sharp))
        thumbs[n] = cv2.resize(g, (256, max(1, g.shape[0] * 256 // aw)), interpolation=cv2.INTER_AREA)
        n += 1
        if n % 200 == 0:
            log(f"  scored {n} frames")
    proc.stdout.close()
    rc = proc.wait()
    errf.close()
    if rc != 0 or not scores:
        raise RuntimeError(f"ffmpeg pass 1 failed (exit {rc}): {_ffmpeg_error(errp)}")
    return scores, thumbs


def select_frames(scores: list[FrameScore], thumbs: dict[int, np.ndarray], s: Settings) -> list[FrameScore]:
    """Best frame per 1/fps window, then blur and duplicate filtering."""
    windows: dict[int, FrameScore] = {}
    for f in scores:
        w = int(math.floor(f.time * s.fps + 1e-9))
        if w not in windows or f.sharpness > windows[w].sharpness:
            windows[w] = f
    best = [windows[w] for w in sorted(windows)]
    for f in scores:
        f.kept, f.reason = False, "window"
    med = float(np.median([f.sharpness for f in best]))
    last = None
    for f in best:
        if f.sharpness < s.blur_ratio * med:
            # A long blurry stretch (fogged lens, fast turn) must not leave a hole in the trail:
            # keep the frame anyway once the gap to the last kept frame reaches max_blur_gap.
            if not (s.max_blur_gap > 0 and last is not None and f.time - last.time >= s.max_blur_gap):
                f.reason = "blur"
                continue
        if last is not None:
            diff = float(np.mean(cv2.absdiff(thumbs[f.index], thumbs[last.index])))
            if diff < s.dup_threshold:
                f.reason = "duplicate"
                continue
        f.kept, f.reason = True, ""
        last = f
    return [f for f in best if f.kept]


def make_views(info: VideoInfo, s: Settings) -> list[View]:
    size = s.view_size or int(round(s.fov_deg / 360.0 * info.width / 16.0)) * 16
    return default_views(s.n_horizontal, s.fov_deg, size, s.up_view, s.down_view)


def rig_config(video_id: str, views: list[View]) -> list[dict]:
    cams = []
    for i, v in enumerate(views):
        c = {"image_prefix": f"{video_id}/{v.name}/",
             "camera_model_name": "PINHOLE",
             "camera_params": v.pinhole_params}
        if i == 0:
            c["ref_sensor"] = True
        else:
            c["cam_from_rig_rotation"] = quat_wxyz(v.cam_from_rig())
            c["cam_from_rig_translation"] = [0.0, 0.0, 0.0]
        cams.append(c)
    return [{"cameras": cams}]


def preprocess_video(video: Path, work: Path, s: Settings) -> Result:
    t0 = time.time()
    info = probe(video)
    vid = video_id_from_path(video)
    log(f"{video.name}: {info.width}x{info.height} {info.codec} {info.fps:.3f} fps {info.duration:.1f} s -> id '{vid}'")

    for sub in ("images", "masks"):
        d = work / sub / vid
        if d.exists():
            shutil.rmtree(d)

    log("pass 1: sharpness / duplicate scoring")
    scores, thumbs = score_frames(info, s, work, vid)
    if s.candidate_fps > 0:
        # map candidate indices back to source frame numbers for pass 2
        for f in scores:
            f.index = int(round(f.time * info.fps))
        thumbs = {int(round(i / s.candidate_fps * info.fps)): t for i, t in thumbs.items()}
    kept = select_frames(scores, thumbs, s)
    n_blur = sum(f.reason == "blur" for f in scores)
    n_dup = sum(f.reason == "duplicate" for f in scores)
    log(f"  {len(scores)} frames scored, {len(kept)} kept ({n_blur} blurry, {n_dup} duplicate windows dropped)")
    if not kept:
        raise RuntimeError("no frames kept")

    # views and masks
    eq_mask = build_equirect_mask(info.width, info.height, s)
    views_all = make_views(info, s)
    tables, view_masks, views = {}, {}, []
    for v in views_all:
        mx, my = remap_tables(v, info.width, info.height)
        vm = cv2.remap(eq_mask, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP)
        frac = float(np.mean(vm > 0))
        if frac < s.min_view_keep:
            log(f"  view {v.name} (yaw {v.yaw_deg:.0f}, pitch {v.pitch_deg:.0f}) dropped: only {frac:.0%} unmasked")
            continue
        views.append(v)
        tables[v.name] = (mx, my)
        view_masks[v.name] = cv2.imencode(".png", vm)[1].tobytes()
    log(f"  {len(views)} views of {views[0].size}px, fov {s.fov_deg:.0f} deg")

    for v in views:
        (work / "images" / vid / v.name).mkdir(parents=True, exist_ok=True)
        (work / "masks" / vid / v.name).mkdir(parents=True, exist_ok=True)

    # pass 2: decode selected frames at full resolution
    log(f"pass 2: extracting {len(kept)} frames x {len(views)} views")
    script = work / "manifests" / f"{vid}_select.txt"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("select='" + select_expr([f.index for f in kept]) + "'")
    cmd = _ffmpeg_base(s) + ["-i", info.path, "-/vf", str(script), "-fps_mode", "passthrough",
                             "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    errp, errf = _stderr_file(work, f"{vid}_pass2")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf)
    nbytes = info.width * info.height * 3
    params = [cv2.IMWRITE_JPEG_QUALITY, s.jpeg_quality]
    preview_frame = None
    n_images = 0

    def write_view(img: np.ndarray, v: View, name: str) -> None:
        out = cv2.remap(img, *tables[v.name], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        cv2.imencode(".jpg", out, params)[1].tofile(str(work / "images" / vid / v.name / name))
        (work / "masks" / vid / v.name / f"{name}.png").write_bytes(view_masks[v.name])

    with ThreadPoolExecutor(max_workers=s.threads) as pool:
        for i, f in enumerate(kept):
            raw = _read_exact(proc.stdout, nbytes)
            if raw is None or len(raw) < nbytes:
                break
            img = np.frombuffer(raw, np.uint8).reshape(info.height, info.width, 3)
            name = f"frame_{f.index:06d}.jpg"
            list(pool.map(lambda v: write_view(img, v, name), views))
            n_images += len(views)
            if i == len(kept) // 2:
                preview_frame = (img.copy(), name)
            if (i + 1) % 20 == 0:
                log(f"  {i + 1}/{len(kept)} frames")
    proc.stdout.close()
    rc = proc.wait()
    errf.close()
    if rc != 0:
        raise RuntimeError(f"ffmpeg pass 2 failed (exit {rc}): {_ffmpeg_error(errp)}")
    if n_images != len(kept) * len(views):
        raise RuntimeError(f"pass 2 produced {n_images // max(1, len(views))} of {len(kept)} frames; "
                           f"ffmpeg said: {_ffmpeg_error(errp) or '(nothing)'}")

    # rig config, manifest, previews
    (work / "rigs").mkdir(parents=True, exist_ok=True)
    (work / "rigs" / f"{vid}.json").write_text(json.dumps(rig_config(vid, views), indent=2))
    res = Result(vid, info, [v.name for v in views], scores, n_images, time.time() - t0)
    manifest = {
        "video_id": vid, "info": asdict(info), "settings": asdict(s),
        "views": [asdict(v) for v in views],
        "kept": [asdict(f) for f in kept],
        "dropped": {"blur": n_blur, "duplicate": n_dup},
        "n_images": n_images, "seconds": round(res.seconds, 1),
    }
    (work / "manifests" / f"{vid}.json").write_text(json.dumps(manifest, indent=2))
    if preview_frame is not None:
        write_previews(work, vid, preview_frame[0], eq_mask, views, tables, view_masks)
    if s.person_mask:
        from .person_mask import apply_person_masks  # lazy: PyTorch is optional
        log("person masking (Mask R-CNN)")
        apply_person_masks(work, vid, score=s.person_score)
    res.seconds = time.time() - t0
    log(f"done: {n_images} images in {res.seconds:.0f} s")
    return res


def write_previews(work: Path, vid: str, img: np.ndarray, eq_mask: np.ndarray, views: list[View],
                   tables: dict, view_masks: dict) -> None:
    pdir = work / "previews"
    pdir.mkdir(parents=True, exist_ok=True)
    w = 2048
    h = w * img.shape[0] // img.shape[1]
    small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    m = cv2.resize(eq_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    over = small.copy()
    over[m == 0] = (0.4 * over[m == 0] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
    cv2.imencode(".jpg", over, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(pdir / f"{vid}_mask.jpg"))
    tiles = []
    for v in views:
        t = cv2.remap(img, *tables[v.name], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        vm = cv2.imdecode(np.frombuffer(view_masks[v.name], np.uint8), cv2.IMREAD_GRAYSCALE)
        t[vm == 0] = (0.4 * t[vm == 0] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
        t = cv2.resize(t, (480, 480), interpolation=cv2.INTER_AREA)
        cv2.putText(t, f"{v.name} y{v.yaw_deg:.0f} p{v.pitch_deg:.0f}", (8, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(t)
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
    cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(pdir / f"{vid}_views.jpg"))


def main(argv: list[str] | None = None) -> int:
    d = Settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("videos", nargs="+", type=Path)
    p.add_argument("--work", type=Path, default=Path("data/work/default"))
    p.add_argument("--fps", type=float, default=d.fps)
    p.add_argument("--candidate-fps", type=float, default=d.candidate_fps)
    p.add_argument("--blur-ratio", type=float, default=d.blur_ratio)
    p.add_argument("--dup-threshold", type=float, default=d.dup_threshold)
    p.add_argument("--mask-below", type=float, default=d.mask_below_deg, dest="mask_below_deg")
    p.add_argument("--mask-image", default=None)
    p.add_argument("--views", type=int, default=d.n_horizontal, dest="n_horizontal")
    p.add_argument("--fov", type=float, default=d.fov_deg, dest="fov_deg")
    p.add_argument("--view-size", type=int, default=d.view_size)
    p.add_argument("--no-up", action="store_false", dest="up_view")
    p.add_argument("--no-down", action="store_false", dest="down_view")
    p.add_argument("--hwaccel", default=d.hwaccel)
    p.add_argument("--threads", type=int, default=d.threads)
    p.add_argument("--person-mask", action="store_true", help="mask people with Mask R-CNN (needs PyTorch)")
    p.add_argument("--person-score", type=float, default=d.person_score)
    a = vars(p.parse_args(argv))
    videos, work = a.pop("videos"), a.pop("work")
    s = Settings(**a)
    for v in videos:
        preprocess_video(v, work, s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
