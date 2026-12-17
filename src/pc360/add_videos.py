"""Add new videos to an existing workspace without redoing the work already in its database.

1. Preprocess the new videos (map preset: frames, views, masks, rig config).
2. Features for their images only; cameras unified and the rig re-applied (pc360.densify).
3. Inside each new video: all views of each frame against all views of the k frames before and after.
4. Vocabulary-tree matching with only the new images as queries, against every image in the database.

Safe to rerun with the same --tag after a failure (finished steps are skipped).
Needs free disk of about the database size: the rig step rewrites it through SQLite's journal.

Then rerun the mapper: delete logs/5_mapper.done, 6_analyze_*.done, 7_export_*.done and run
python -m pc360.pipeline --clips <dir> --work <ws> --resume.

Usage:
    python -m pc360.add_videos --work data/work/<ws> --videos data/clips/A.mp4 data/clips/B.mp4 [--tag add_2026-12-11]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .densify import extract_new_features, match_pairs, neighbour_pairs
from .pipeline import MAP_PRESET, already_done
from .preprocess import Settings, preprocess_video, video_id_from_path
from .reconstruct import DEFAULT_VOCAB_TREE, ReconSettings, run_colmap


def log(msg: str) -> None:
    print(f"[add_videos] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def image_names(work: Path, vid: str) -> list[str]:
    return sorted(f"{vid}/{p.parent.name}/{p.name}" for p in (work / "images" / vid).glob("cam*/*.jpg"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--videos", type=Path, nargs="+", required=True)
    ap.add_argument("--tag", default=f"add_{time.strftime('%Y-%m-%d')}")
    ap.add_argument("--neighbours", type=int, default=5, help="frames before/after matched inside a video")
    ap.add_argument("--max-features", type=int, default=4096)
    a = ap.parse_args(argv)

    s = Settings(fps=MAP_PRESET["fps"], view_size=MAP_PRESET["view_size"], person_mask=MAP_PRESET["person_mask"])
    vids = []
    for v in a.videos:
        if not already_done(a.work, v, s):
            log(f"preprocessing {v.name}")
            preprocess_video(v, a.work, s)
        vids.append(video_id_from_path(v))
    new = [n for vid in vids for n in image_names(a.work, vid)]
    log(f"{len(vids)} video(s), {len(new)} new images")

    if not (a.work / "logs" / f"8_rig_{a.tag}.done").exists():  # rerun after a failure: features are kept
        extract_new_features(a.work, new, a.max_features, a.tag)
    pairs = neighbour_pairs(a.work, new, a.neighbours)
    match_pairs(a.work, pairs, f"{a.tag}_seq", resume=True)

    rs = ReconSettings()
    lst = a.work / f"vocab_queries_{a.tag}.txt"
    lst.write_text("\n".join(new) + "\n")
    run_colmap(a.work, f"9_match_{a.tag}_vocab", [
        "vocab_tree_matcher", "--database_path", str(a.work / "database.db"), "--FeatureMatching.use_gpu", "1",
        "--FeatureMatching.skip_image_pairs_in_same_frame", "1",
        "--VocabTreeMatching.vocab_tree_path", str(DEFAULT_VOCAB_TREE),
        "--VocabTreeMatching.num_images", str(rs.vocab_num_images),
        "--VocabTreeMatching.match_list_path", str(lst)], resume=True)
    (a.work / "reports" / f"{a.tag}.json").write_text(json.dumps(
        {"videos": [v.name for v in a.videos], "video_ids": vids, "new_images": len(new),
         "seq_pairs": len(pairs)}, indent=1), encoding="utf-8")
    log("done; now rerun the mapper (see module docstring)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
