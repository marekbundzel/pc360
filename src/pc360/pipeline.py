"""Unattended run: preprocess every clip, then one shared sparse reconstruction of all of them.

Safe to re-run: videos whose preprocessing finished with the same settings are skipped, and
--resume continues the COLMAP part from the last finished step.

Usage (overnight, whole cave, map-focused settings):
    python -m pc360.pipeline --clips data/clips --work data/work/<ws>
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from .preprocess import Settings, preprocess_video, video_id_from_path
from .reconstruct import DEFAULT_VOCAB_TREE, ReconSettings, reconstruct

MAP_PRESET = dict(fps=2.0, view_size=1280, person_mask=True)
VIDEO_EXT = {".mp4", ".mov", ".insv"}


def log(msg: str) -> None:
    print(f"[pipeline] {time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


def already_done(work: Path, video: Path, s: Settings) -> bool:
    vid = video_id_from_path(video)
    man = work / "manifests" / f"{vid}.json"
    if not man.exists():
        return False
    d = json.loads(man.read_text())
    # Settings added later are absent from old manifests: those count as done only at their default.
    stored, now, default = d.get("settings") or {}, asdict(s), asdict(Settings())
    if any(stored.get(k, default[k]) != v for k, v in now.items()) or (s.person_mask and "person_mask" not in d):
        return False
    n = sum(1 for _ in (work / "images" / vid).glob("cam*/frame_*.jpg"))
    return n == d.get("n_images")


def estimate_gb(videos: list[Path], s: Settings) -> float:
    """Rough image disk need: ~0.30 MB per 1280 px JPEG view, scaling with pixel count."""
    from .preprocess import probe
    secs = sum(probe(v).duration for v in videos)
    n_views = s.n_horizontal + s.up_view + s.down_view
    mb_per_img = 0.30 * (s.view_size / 1280) ** 2 if s.view_size else 0.75
    return secs * s.fps * n_views * mb_per_img / 1024


def keep_system_awake() -> None:
    """Ask Windows not to idle-sleep while this process runs (released automatically on exit)."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        if ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
            log("keeping the system awake while running (screen may still turn off)")


def main(argv: list[str] | None = None) -> int:
    keep_system_awake()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", type=Path, default=Path("data/clips"))
    p.add_argument("--work", type=Path, default=Path("data/work/cave"))
    p.add_argument("--fps", type=float, default=MAP_PRESET["fps"])
    p.add_argument("--view-size", type=int, default=MAP_PRESET["view_size"])
    p.add_argument("--no-person-mask", action="store_true")
    p.add_argument("--max-features", type=int, default=4096)
    p.add_argument("--mapper", choices=["incremental", "global"], default="global")
    p.add_argument("--vocab-tree", default=str(DEFAULT_VOCAB_TREE))
    p.add_argument("--resume", action="store_true", help="keep the COLMAP database and skip finished steps")
    p.add_argument("--min-free-gb", type=float, default=10.0)
    p.add_argument("--chain", type=float, default=0.0, metavar="SECONDS",
                   help="clips are one pass in name order: also match the last SECONDS of each clip "
                        "with the first SECONDS of the next one (0 = off)")
    p.add_argument("--auto-densify", action="store_true",
                   help="before the mapper, add frames where a clip's frames are weakly linked (pc360.auto_densify)")
    a = p.parse_args(argv)

    t0 = time.time()
    videos = sorted(v for v in a.clips.iterdir() if v.suffix.lower() in VIDEO_EXT)
    if not videos:
        log(f"no videos in {a.clips}")
        return 1
    s = Settings(fps=a.fps, view_size=a.view_size, person_mask=not a.no_person_mask)
    a.work.mkdir(parents=True, exist_ok=True)
    todo = [v for v in videos if not already_done(a.work, v, s)]
    need = estimate_gb(todo, s) * 1.5 + 3  # images + masks/database margin
    free = shutil.disk_usage(a.work).free / 1e9
    log(f"{len(videos)} videos, {len(todo)} to preprocess; need ~{need:.0f} GB, free {free:.0f} GB")
    if free - need < a.min_free_gb:
        log("not enough disk space, stopping")
        return 2

    failed = []
    for i, v in enumerate(videos, 1):
        if v not in todo:
            log(f"[{i}/{len(videos)}] {v.name}: already preprocessed, skipped")
            continue
        log(f"[{i}/{len(videos)}] {v.name}")
        try:
            preprocess_video(v, a.work, s)
        except Exception:
            log(f"  FAILED: {v.name}\n{traceback.format_exc()}")
            failed.append(v.name)
    if failed:
        log(f"{len(failed)} video(s) failed preprocessing and are left out: {failed}")
        for v in failed:
            vid = video_id_from_path(Path(v))
            for sub in ("images", "masks"):
                shutil.rmtree(a.work / sub / vid, ignore_errors=True)
    log(f"preprocessing finished after {(time.time() - t0) / 60:.0f} min")

    rs = ReconSettings(mapper=a.mapper, max_features=a.max_features, vocab_tree=a.vocab_tree or None)
    names = [v.name for v in videos if v.name not in failed]

    def hook(resume: bool) -> None:
        if a.chain > 0:
            from .densify import chain_pairs, match_pairs
            pairs = chain_pairs(a.work, a.clips, names, a.chain)
            if pairs:
                match_pairs(a.work, pairs, "chain", resume)
        if a.auto_densify:
            from .auto_densify import run as auto_run
            auto_run(a.work, max_features=a.max_features, resume=resume)
    rep = reconstruct(a.work, rs, resume=a.resume, before_mapper=hook)
    log(f"ALL DONE after {(time.time() - t0) / 3600:.1f} h; {len(rep['models'])} model(s), "
        f"largest {rep['registered_fraction']:.0%} of images. Point clouds in {a.work / 'exports'}, "
        f"maps in {a.work / 'reports'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
