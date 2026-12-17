"""Match exported equirect MP4s to the original Insta360 recordings (.insv + .lrv preview).

Studio exports may be trimmed and get new names. For every frame we take the mean brightness
of a tiny grey thumbnail (independent of how the 360 view is rotated or levelled), then find
where the MP4's brightness changes line up with a recording's by normalised cross-correlation.
The low-resolution .lrv preview stands in for the .insv (same frames, fast to decode), so a
recording whose .insv is missing can still be identified.

    python -m pc360.insv_match --clips data/clips --insv data/clips/INSV --out data/work/<ws>/insv_match.json

Output per MP4: recording stem, .insv path (if present), offset (MP4 frame 0 = recording frame
`offset_frames`; split recordings are treated as one continuous recording), correlation and the
next best correlation (a clear gap means an unambiguous match).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from .preprocess import log, resolve_hwaccel

VIDEO_EXT = {".mp4", ".mov"}


def brightness(path: Path, hwaccel: str = "none") -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if hwaccel != "none":
        cmd += ["-hwaccel", hwaccel]
    cmd += ["-i", str(path), "-map", "0:v:0", "-vf", "scale=32:16,format=gray", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 512).astype(np.float64).mean(1)


def cached_brightness(path: Path, cache: Path, hwaccel: str) -> np.ndarray:
    f = cache / f"{path.name}.npy"
    if f.exists() and f.stat().st_mtime >= path.stat().st_mtime:
        return np.load(f)
    b = brightness(path, hwaccel)
    np.save(f, b)
    log(f"brightness: {path.name} ({len(b)} frames)")
    return b


def ncc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Normalised cross-correlation of a (short) at every full-overlap offset k in b (long)."""
    n, m = len(a), len(b)
    if n < 2 or m < n:
        return np.empty(0)
    a = (a - a.mean()) / (a.std() + 1e-12)
    size = 1 << int(np.ceil(np.log2(n + m)))
    num = np.fft.irfft(np.fft.rfft(b, size) * np.conj(np.fft.rfft(a, size)), size)[: m - n + 1]
    c1 = np.concatenate([[0.0], np.cumsum(b)])
    c2 = np.concatenate([[0.0], np.cumsum(b * b)])
    s1 = c1[n:] - c1[:-n]
    s2 = c2[n:] - c2[:-n]
    std = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 1e-12))
    return num / (n * std)


def recordings(insv_dir: Path) -> dict[str, list[Path]]:
    """Recording key (date_time) -> its .lrv segments in order (the camera splits at 30 min)."""
    recs: dict[str, list[Path]] = {}
    for p in sorted(insv_dir.glob("LRV_*.lrv")):
        m = re.match(r"LRV_(\d{8}_\d{6})_\d+_(\d+)\.lrv$", p.name)
        if m:
            recs.setdefault(m.group(1), []).append(p)
    return recs


def match(clips: Path, insv_dir: Path, cache: Path) -> list[dict]:
    cache.mkdir(parents=True, exist_ok=True)
    hw = resolve_hwaccel("auto")
    recs = recordings(insv_dir)
    rb = {k: np.concatenate([cached_brightness(p, cache, "none") for p in segs]) for k, segs in recs.items()}
    out = []
    for mp4 in sorted(p for p in clips.iterdir() if p.suffix.lower() in VIDEO_EXT):
        a = np.diff(cached_brightness(mp4, cache, hw))
        cands = []
        for key, b in rb.items():
            c = ncc(a, np.diff(b))
            if len(c):
                k = int(np.argmax(c))
                cands.append((float(c[k]), k, key))
        cands.sort(reverse=True)
        if not cands:
            out.append({"mp4": mp4.name, "recording": None})
            continue
        corr, k, key = cands[0]
        segs = recs[key]
        insv = sorted(insv_dir.glob(f"VID_{key}_*.insv"))
        out.append({
            "mp4": mp4.name, "recording": key, "lrv": [s.name for s in segs],
            "insv": [p.name for p in insv], "offset_frames": k,
            "mp4_frames": len(a) + 1, "recording_frames": len(rb[key]),
            "corr": round(corr, 3), "next_best_corr": round(cands[1][0], 3) if len(cands) > 1 else None,
        })
        log(f"{mp4.name[:60]:60s} -> {key} +{k} frames  corr {corr:.3f}"
            f" (next {out[-1]['next_best_corr']}){'' if insv else '  [no .insv]'}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--insv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None, help="default: <out dir>/brightness_cache")
    a = ap.parse_args(argv)
    res = match(a.clips, a.insv, a.cache or a.out.parent / "brightness_cache")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
