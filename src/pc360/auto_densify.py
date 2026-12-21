"""Adaptive frame rate before the mapper: find weak links inside each clip and add frames there.

After feature extraction and matching, every pair of images from two frames of the same clip that passed
geometric verification has an inlier count in the database. For each "cut" between two consecutive frames
we sum the inliers of all verified pairs that cross it (frames up to --window positions apart): that is how
strongly the two sides of the cut are tied together. A crawl, a fast turn close to rock or a run of blurred
frames shows up as a cut far weaker than the clip's usual one, and that is where the mapper later breaks.

Weak cuts are widened by --pad seconds, merged, and filled with extra frames (pc360.densify: sharpest frame
per window, blur filter off, every new frame matched with its neighbours). The check is then repeated on the
new frames against the same limit (set in the first round); a span that is still weak gets twice the
frame rate, up to --max-fps.

Usage (on a workspace after matching, before the mapper):
    python -m pc360.auto_densify --work <ws> [--dry-run]
or as part of a run: python -m pc360.reconstruct --work <ws> --auto-densify
Report: reports/auto_densify.json
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

import numpy as np

MAX_ID = 2147483647


def log(msg: str) -> None:
    print(f"[auto_densify] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def _frames(work: Path, vid: str) -> list[tuple[int, float]]:
    from .densify import frames_of
    return frames_of(work, vid)


def cut_scores(work: Path, min_inliers: int = 15, window: int = 10) -> dict[str, dict]:
    """Per video: frame indices, times and, for each cut between consecutive frames, crossing inliers/pairs."""
    con = sqlite3.connect(f"file:{work / 'database.db'}?mode=ro", uri=True)
    img = {}
    for iid, name in con.execute("SELECT image_id, name FROM images"):
        vid, _, f = name.split("/")
        img[iid] = (vid, int(f[6:12]))
    vids = sorted({v for v, _ in img.values()})
    order = {}
    out: dict[str, dict] = {}
    for vid in vids:
        fr = _frames(work, vid)
        order[vid] = {i: p for p, (i, _) in enumerate(fr)}
        n = len(fr)
        out[vid] = {"index": [i for i, _ in fr], "time": [t for _, t in fr],
                    "inliers": np.zeros(max(n - 1, 0)), "pairs": np.zeros(max(n - 1, 0))}
    acc = {v: (np.zeros(len(out[v]["index"]) + 1), np.zeros(len(out[v]["index"]) + 1)) for v in vids}
    for pair_id, rows in con.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows >= ?",
                                     (min_inliers,)):
        a, b = divmod(pair_id, MAX_ID)
        if a not in img or b not in img:
            continue
        (va, fa), (vb, fb) = img[a], img[b]
        if va != vb or fa == fb:
            continue
        pa, pb = order[va].get(fa), order[va].get(fb)
        if pa is None or pb is None:
            continue
        p, q = min(pa, pb), max(pa, pb)
        if q - p > window:
            continue
        w, c = acc[va]
        w[p] += rows
        w[q] -= rows
        c[p] += 1
        c[q] -= 1
    con.close()
    for vid in vids:
        w, c = acc[vid]
        n = len(out[vid]["index"])
        out[vid]["inliers"] = np.cumsum(w)[:max(n - 1, 0)]
        out[vid]["pairs"] = np.cumsum(c)[:max(n - 1, 0)]
    return out


def weak_spans(sc: dict, frac: float = 0.1, pad: float = 3.0, min_score: float = 0.0
               ) -> list[dict]:
    """Cuts weaker than frac x the clip median (or min_score), widened by pad seconds and merged."""
    t = np.asarray(sc["time"])
    s = np.asarray(sc["inliers"], float)
    if len(s) == 0:
        return []
    med = float(np.median(s))
    thr = max(frac * med, min_score)
    weak = np.flatnonzero(s < thr)
    spans: list[dict] = []
    for c in weak:
        a, b = max(0.0, t[c] - pad), t[c + 1] + pad
        cut = {"t": round(float(t[c]), 2), "t_next": round(float(t[c + 1]), 2), "inliers": int(s[c]),
               "pairs": int(sc["pairs"][c])}
        if spans and a <= spans[-1]["to"]:
            spans[-1]["to"] = max(spans[-1]["to"], b)
            spans[-1]["cuts"].append(cut)
        else:
            spans.append({"from": a, "to": b, "cuts": [cut]})
    for sp in spans:
        sp["from"], sp["to"] = round(sp["from"], 2), round(min(sp["to"], float(t[-1]) + pad), 2)
        sp["weakest"] = min(c["inliers"] for c in sp["cuts"])
    return spans


def _video_path(work: Path, vid: str) -> Path:
    man = json.loads((work / "manifests" / f"{vid}.json").read_text())
    p = Path(man["info"]["path"])
    return p if p.is_absolute() else Path.cwd() / p


def run(work: Path, rounds: int = 2, fps: float = 6.0, max_fps: float = 15.0, frac: float = 0.1,
        pad: float = 3.0, window: int = 10, min_inliers: int = 15, neighbours: int = 6,
        max_features: int = 4096, dry_run: bool = False, resume: bool = False) -> dict:
    from .densify import add_frames, extract_new_features, match_pairs, neighbour_pairs

    rep_path = work / "reports" / "auto_densify.json"
    done = work / "logs" / "auto_densify.done"
    if resume and done.exists() and rep_path.exists():
        log("already done (logs/auto_densify.done)")
        return json.loads(rep_path.read_text())
    t0 = time.time()
    report: dict = {"settings": {"rounds": rounds, "fps": fps, "max_fps": max_fps, "frac": frac, "pad": pad,
                                 "window": window, "min_inliers": min_inliers, "neighbours": neighbours},
                    "rounds": []}
    rate: dict[tuple[str, float, float], float] = {}   # densified spans and their fps
    thr: dict[str, float] = {}  # weak-cut limit per clip, fixed in round 1: added frames add crossing pairs,
    #                             so a median taken later would rise and flag spans that were fine
    for r in range(rounds if not dry_run else 1):
        scores = cut_scores(work, min_inliers, window)
        plan = []
        stats = {}
        for vid, sc in scores.items():
            med = float(np.median(sc["inliers"])) if len(sc["inliers"]) else 0.0
            thr.setdefault(vid, frac * med)
            stats[vid] = {"frames": len(sc["index"]), "median_cut_inliers": round(med), "limit": round(thr[vid])}
            for sp in weak_spans(sc, 0.0, pad, thr[vid]):
                prev = max((f for (v, a, b), f in rate.items() if v == vid and a < sp["to"] and sp["from"] < b),
                           default=None)
                want = fps if prev is None else min(prev * 2, max_fps)
                if prev is not None and prev >= max_fps:
                    sp["action"] = f"still weak at {prev:g} fps (max reached)"
                    want = None
                sp.update({"video": vid, "fps": want})
                plan.append(sp)
        log(f"round {r + 1}: " + ", ".join(f"{v}: median cut {s['median_cut_inliers']}, limit {s['limit']} inliers"
                                            for v, s in stats.items()))
        for sp in plan:
            log(f"  {sp['video']} {sp['from']:.1f}-{sp['to']:.1f} s: {len(sp['cuts'])} weak cut(s), weakest "
                f"{sp['weakest']} inliers -> {sp['fps'] or '-'} fps")
        report["rounds"].append({"stats": stats, "spans": plan})
        todo = [sp for sp in plan if sp["fps"]]
        if dry_run or not todo:
            break
        new: list[str] = []
        for sp in todo:
            new += add_frames(_video_path(work, sp["video"]), work, sp["from"], sp["to"], sp["fps"],
                              blur_filter=False)
            rate[(sp["video"], sp["from"], sp["to"])] = sp["fps"]
        if new:
            tag = f"auto{r + 1}"
            extract_new_features(work, new, max_features, tag)
            match_pairs(work, neighbour_pairs(work, new, neighbours), tag)
        report["rounds"][-1]["new_images"] = len(new)
    else:
        if not dry_run:  # spans still weak after the last round
            scores = cut_scores(work, min_inliers, window)
            report["left"] = [dict(sp, video=v) for v, sc in scores.items()
                              for sp in weak_spans(sc, 0.0, pad, thr.get(v, 0.0))]
    report["seconds"] = round(time.time() - t0, 1)
    (work / "reports").mkdir(exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2))
    if not dry_run:
        (work / "logs").mkdir(exist_ok=True)
        done.touch()
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--fps", type=float, default=6.0, help="frame rate for a weak span (first round)")
    p.add_argument("--max-fps", type=float, default=15.0)
    p.add_argument("--frac", type=float, default=0.1, help="weak = cut below frac x clip median")
    p.add_argument("--pad", type=float, default=3.0, help="seconds added on both sides of a weak cut")
    p.add_argument("--window", type=int, default=10, help="pairs up to this many frames apart count")
    p.add_argument("--min-inliers", type=int, default=15)
    p.add_argument("--neighbours", type=int, default=6)
    p.add_argument("--max-features", type=int, default=4096)
    p.add_argument("--dry-run", action="store_true", help="only report the weak spans")
    a = p.parse_args(argv)
    run(a.work, a.rounds, a.fps, a.max_fps, a.frac, a.pad, a.window, a.min_inliers, a.neighbours,
        a.max_features, a.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
