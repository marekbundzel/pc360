"""M2/M3: sparse COLMAP reconstruction of one or many preprocessed videos in one workspace.

Steps (all COLMAP executables called via subprocess):
    1 feature_extractor    PINHOLE, one camera per view folder, masks, GPU SIFT
    2 rig_configurator     rigs/<video_id>.json from pc360.preprocess (fixed view orientations)
    3 sequential_matcher   within each video, expanded to all views of neighbouring frames
    4 vocab_tree_matcher   (if a vocabulary tree is given) retrieval matching ACROSS videos + loops
    5 mapper               incremental (default) or global; rig + intrinsics kept fixed
    6 model_analyzer       statistics per model -> reports/reconstruct.json
    7 model_converter      every model -> exports/model_<k>.ply; largest -> exports/sparse.ply
    8 map preview          reports/map_<k>.png (top view, one coloured path per video)

With --resume the database is kept and finished steps (logs/<step>.done) are skipped;
COLMAP itself also skips already extracted images and already matched pairs.

Usage:
    python -m pc360.reconstruct --work data/work/m1
    python -m pc360.reconstruct --work data/work/<ws> --mapper global --vocab-tree <tree.bin>
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_VOCAB_TREE = Path.home() / "Tools" / "colmap" / "vocab" / "vocab_tree_faiss_flickr100K_words256K.bin"


@dataclass
class ReconSettings:
    mapper: str = "incremental"      # incremental | global
    max_features: int = 8192
    seq_overlap: int = 10            # neighbouring frames matched in sequence
    vocab_tree: str | None = None    # enables cross-video retrieval matching
    vocab_num_images: int = 30       # retrieved images per query image
    use_gpu: bool = True
    refine_rig: bool = False         # rig comes from known view geometry: keep it fixed
    refine_intrinsics: bool = False  # PINHOLE params are exact for virtual views
    min_model_size: int = 10


def log(msg: str) -> None:
    print(f"[reconstruct] {time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


def colmap_exe() -> str:
    for c in (os.environ.get("PC360_COLMAP"), shutil.which("colmap"),
              str(Path.home() / "Tools" / "colmap" / "bin" / "colmap.exe")):
        if c and Path(c).exists():
            # bin\colmap.exe needs the Qt plugins next to bin\ (COLMAP.bat sets this; the CPU build opens an OpenGL
            # context for SIFT and shows a "no Qt platform plugin" dialog without it)
            plugins = Path(c).resolve().parent.parent / "plugins"
            if plugins.is_dir() and "QT_PLUGIN_PATH" not in os.environ:
                os.environ["QT_PLUGIN_PATH"] = str(plugins)
            return c
    raise FileNotFoundError("COLMAP not found (set PC360_COLMAP or put colmap on PATH)")


def run_colmap(work: Path, step: str, args: list[str], resume: bool = False) -> str:
    """Run one COLMAP command, streaming its output to logs/<step>.log; returns the output."""
    logdir = work / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    logf, done = logdir / f"{step}.log", logdir / f"{step}.done"
    if resume and done.exists():
        log(f"  {step}: already done, skipped")
        return logf.read_text(encoding="utf-8", errors="replace") if logf.exists() else ""
    done.unlink(missing_ok=True)
    cmd = [colmap_exe()] + args + ["--log_target", "stderr", "--log_color", "0"]
    t0 = time.time()
    log(f"  {step}: running (live log: {logf})")
    with open(logf, "w", encoding="utf-8", errors="replace") as fh:
        fh.write(" ".join(f'"{a}"' if " " in a else a for a in cmd) + "\n\n")
        fh.flush()
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    out = logf.read_text(encoding="utf-8", errors="replace")
    if rc != 0:
        tail = "\n".join(out.strip().splitlines()[-25:])
        raise RuntimeError(f"colmap {args[0]} failed (exit {rc}), see {logf}\n{tail}")
    done.write_text(f"{time.time() - t0:.0f} s\n")
    log(f"  {step}: {time.time() - t0:.0f} s")
    return out


def video_ids(work: Path) -> list[str]:
    return sorted(d.name for d in (work / "images").iterdir() if d.is_dir())


def write_image_list(work: Path, vids: list[str]) -> Path:
    names = sorted(p.relative_to(work / "images").as_posix()
                   for v in vids for p in (work / "images" / v).glob("cam*/frame_*.jpg"))
    if not names:
        raise FileNotFoundError(f"no images in {work / 'images'}")
    out = work / "image_list.txt"
    out.write_text("\n".join(names) + "\n")
    return out


def merged_rig_config(work: Path, vids: list[str]) -> Path:
    rigs = []
    for v in vids:
        rigs += json.loads((work / "rigs" / f"{v}.json").read_text())
    out = work / "rig_config.json"
    out.write_text(json.dumps(rigs, indent=2))
    return out


_STAT = re.compile(r"\]\s*([A-Za-z][A-Za-z ]+?):\s*([-+0-9.eE]+)")


def parse_stats(text: str) -> dict[str, float]:
    stats = {}
    for line in text.splitlines():
        m = _STAT.search(line)
        if m:
            key = m.group(1).strip().lower().replace(" ", "_")
            try:
                stats[key] = float(m.group(2).rstrip("."))
            except ValueError:
                pass
    return stats


def reconstruct(work: Path, s: ReconSettings, vids: list[str] | None = None, resume: bool = False,
                before_mapper=None, stop_before_mapper: bool = False) -> dict:
    """before_mapper(resume) runs after all matching steps, e.g. to match extra image pairs."""
    from .model_io import map_preview

    t0 = time.time()
    vids = vids or video_ids(work)
    db = work / "database.db"
    sparse = work / "sparse"
    if not resume:
        for p in (db, work / "database.db-shm", work / "database.db-wal"):
            p.unlink(missing_ok=True)
        for d in (work / "logs",):
            for f in d.glob("*.done") if d.exists() else []:
                f.unlink()
    img_list = write_image_list(work, vids)
    n_images = len(img_list.read_text().split())
    log(f"{len(vids)} video(s), {n_images} images, mapper={s.mapper}, "
        f"cross-video matching={'on' if s.vocab_tree else 'off'}, resume={resume}")
    gpu = "1" if s.use_gpu else "0"

    run_colmap(work, "1_features", [
        "feature_extractor", "--database_path", str(db), "--image_path", str(work / "images"),
        "--image_list_path", str(img_list), "--ImageReader.mask_path", str(work / "masks"),
        "--ImageReader.camera_model", "PINHOLE", "--ImageReader.single_camera_per_folder", "1",
        "--FeatureExtraction.use_gpu", gpu, "--SiftExtraction.max_num_features", str(s.max_features)], resume)

    run_colmap(work, "2_rig", [
        "rig_configurator", "--database_path", str(db),
        "--rig_config_path", str(merged_rig_config(work, vids))], resume)

    run_colmap(work, "3_match_seq", [
        "sequential_matcher", "--database_path", str(db), "--FeatureMatching.use_gpu", gpu,
        "--SequentialMatching.overlap", str(s.seq_overlap),
        "--SequentialMatching.expand_rig_images", "1"], resume)

    if s.vocab_tree:
        if not Path(s.vocab_tree).exists():
            raise FileNotFoundError(s.vocab_tree)
        run_colmap(work, "4_match_vocab", [
            "vocab_tree_matcher", "--database_path", str(db), "--FeatureMatching.use_gpu", gpu,
            "--FeatureMatching.skip_image_pairs_in_same_frame", "1",
            "--VocabTreeMatching.vocab_tree_path", str(s.vocab_tree),
            "--VocabTreeMatching.num_images", str(s.vocab_num_images)], resume)

    if before_mapper is not None:
        before_mapper(resume)
        img_list = write_image_list(work, vids)  # the hook may have added images
        n_images = len(img_list.read_text().split())
    if stop_before_mapper:
        log("stopping before the mapper (--stop-before-mapper)")
        return {}

    fix = "1" if s.refine_intrinsics else "0"
    rig = "1" if s.refine_rig else "0"
    if not (resume and (work / "logs" / "5_mapper.done").exists()):
        if sparse.exists():
            shutil.rmtree(sparse)
        sparse.mkdir(parents=True)
    if s.mapper == "global":
        run_colmap(work, "5_mapper", [
            "global_mapper", "--database_path", str(db), "--image_path", str(work / "images"),
            "--output_path", str(sparse),
            "--GlobalMapper.refine_sensor_from_rig", rig,
            "--GlobalMapper.ba_refine_focal_length", fix, "--GlobalMapper.ba_refine_principal_point", "0",
            "--GlobalMapper.ba_refine_extra_params", fix,
            "--GlobalMapper.min_model_size", str(s.min_model_size)], resume)
    else:
        run_colmap(work, "5_mapper", [
            "mapper", "--database_path", str(db), "--image_path", str(work / "images"),
            "--output_path", str(sparse),
            "--Mapper.ba_refine_sensor_from_rig", rig,
            "--Mapper.ba_refine_focal_length", fix, "--Mapper.ba_refine_principal_point", "0",
            "--Mapper.ba_refine_extra_params", fix, "--Mapper.min_model_size", str(s.min_model_size)], resume)

    model_dirs = sorted((p for p in sparse.iterdir() if p.is_dir() and (p / "images.bin").exists()),
                        key=lambda p: int(p.name) if p.name.isdigit() else 0)
    if not model_dirs:
        raise RuntimeError("mapper produced no model")
    exports, reports = work / "exports", work / "reports"
    exports.mkdir(exist_ok=True)
    reports.mkdir(exist_ok=True)
    for old in list(exports.glob("model_*.ply")) + list(reports.glob("map_*.png")):
        old.unlink()
    models = []
    for d in model_dirs:
        st = parse_stats(run_colmap(work, f"6_analyze_{d.name}", ["model_analyzer", "--path", str(d)]))
        ply = exports / f"model_{d.name}.ply"
        run_colmap(work, f"7_export_{d.name}", ["model_converter", "--input_path", str(d),
                                               "--output_path", str(ply), "--output_type", "PLY"])
        st["model"] = d.name
        st["ply"] = str(ply)
        try:
            st["images_per_video"] = map_preview(d, ply, reports / f"map_{d.name}.png")
        except Exception as e:  # preview must never fail the run
            log(f"  map preview for model {d.name} failed: {e}")
        models.append(st)
    models.sort(key=lambda m: m.get("registered_images", 0), reverse=True)
    best = models[0]
    shutil.copyfile(best["ply"], exports / "sparse.ply")

    per_video_total = {}
    for line in img_list.read_text().split():
        v = line.split("/")[0]
        per_video_total[v] = per_video_total.get(v, 0) + 1
    report = {
        "videos": vids, "settings": asdict(s), "images_total": n_images,
        "images_per_video": per_video_total,
        "models": models, "best_model": best["model"],
        "registered_fraction": round(best.get("registered_images", 0) / n_images, 4),
        "ply": str(exports / "sparse.ply"), "seconds": round(time.time() - t0, 1),
    }
    (reports / "reconstruct.json").write_text(json.dumps(report, indent=2))
    log(f"done in {report['seconds']:.0f} s: {len(models)} model(s); best has "
        f"{best.get('registered_images', 0):.0f}/{n_images} images, {best.get('points', 0):.0f} points, "
        f"reproj {best.get('mean_reprojection_error', float('nan')):.2f} px")
    for m in models:
        log(f"  model {m['model']}: {m.get('registered_images', 0):.0f} images, videos: "
            + ", ".join(f"{v} {n}/{per_video_total.get(v, 0)}" for v, n in m.get("images_per_video", {}).items()))
    return report


def main(argv: list[str] | None = None) -> int:
    d = ReconSettings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--video-id", action="append", dest="vids")
    p.add_argument("--mapper", choices=["incremental", "global"], default=d.mapper)
    p.add_argument("--max-features", type=int, default=d.max_features)
    p.add_argument("--overlap", type=int, default=d.seq_overlap, dest="seq_overlap")
    p.add_argument("--vocab-tree", nargs="?", const=str(DEFAULT_VOCAB_TREE), default=None,
                   help="enable cross-video matching (default tree in ~/Tools/colmap/vocab)")
    p.add_argument("--vocab-images", type=int, default=d.vocab_num_images, dest="vocab_num_images")
    p.add_argument("--cpu", action="store_false", dest="use_gpu")
    p.add_argument("--refine-rig", action="store_true")
    p.add_argument("--refine-intrinsics", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--auto-densify", action="store_true",
                   help="before the mapper, add frames where a clip's frames are weakly linked (pc360.auto_densify)")
    p.add_argument("--stop-before-mapper", action="store_true")
    a = vars(p.parse_args(argv))
    work, vids, resume = a.pop("work"), a.pop("vids"), a.pop("resume")
    auto, stop = a.pop("auto_densify"), a.pop("stop_before_mapper")
    hook = None
    if auto:
        from .auto_densify import run as auto_run
        hook = lambda r: auto_run(work, max_features=a["max_features"], resume=r)  # noqa: E731
    reconstruct(work, ReconSettings(**a), vids, resume, before_mapper=hook, stop_before_mapper=stop)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
