"""Score trail variants (ablations) against a georeferenced cave map.

Every variant is anchored at the same frame (the frame of the reference georef nearest to its anchor), put on
the map with that frame's map position, and rotated about it to fit the map (as pc360.georef). Reported:

* at scale 1 (the variant's own metres): best rotation, share of trail inside mapped passages, mean / p90
  distance outside;
* the jointly best scale and rotation (scale relative to the variant's units: ~1 means the IMU scale agrees
  with the map; for an unscaled variant it is the metres per model unit the map asks for).

<env python> -m pc360.ablation_score --work data/work/<ws> --map "<map.tif>" --ref-georef exports/georef/<name>.json
    --ref ref=exports/metric_0/west_frames.npz+exports/metric_0/east_frames.npz:reports/join_joined.json
    --variant <name>=<npz>[:<join json>][+<npz>...] ... [--fill-rgb ...] [--out reports/ablation/<set>]
Writes <out>.json, <out>.md (table) and <out>_<name>.jpg (trails on the map fill).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .georef import Map, apply


def load(work: Path, spec: str) -> dict:
    """-> {(vid, frame): xyz} from one or more '<npz>[:<join json>]' joined by '+'."""
    out = {}
    for part in spec.split("+"):
        npz, _, js = part.partition(":")
        d = np.load(work / npz)
        X = d["xyz"].astype(np.float64)
        if js:
            T = np.array(json.loads((work / js).read_text())["transform_move_to_base"])
            X = X @ T[:3, :3].T + T[:3, 3]
        for v, f, x in zip(d["vid"], d["frame"], X):
            out[(str(v), int(f))] = x
    return out


def trail_stats(fr: dict) -> dict:
    keys = sorted(fr)
    X = np.array([fr[k] for k in keys])
    same = np.array([a[0] == b[0] for a, b in zip(keys[:-1], keys[1:])])
    seg = np.linalg.norm(np.diff(X, axis=0), axis=1)[same]
    med = np.median(seg)
    return dict(frames=len(X), trail_length=float(seg[seg < 10 * med].sum()), median_step=float(med),
                extent=[round(float(v), 1) for v in np.ptp(X, 0)])


def cost(mp: Map, xy, am, ae, deg, s):
    d = mp.dist_outside(*apply(xy, am, ae, deg, s).T)
    return float(np.nanmean(np.where(np.isnan(d), 50, d))), d


def fit(mp: Map, xy, am, ae, s):
    best = min((cost(mp, xy, am, ae, g, s)[0], g) for g in np.arange(0, 360, 1.0))
    best = min((cost(mp, xy, am, ae, g, s)[0], g) for g in np.arange(best[1] - 1, best[1] + 1, 0.05))
    c, d = cost(mp, xy, am, ae, best[1], s)
    off = np.isnan(d)
    d = np.where(off, 50, d)
    return dict(scale=round(float(s), 4), angle_deg=round(float(best[1]) % 360, 2), mean_out_m=round(c, 3),
                inside=round(float(np.mean(d == 0)), 3), p90_out_m=round(float(np.percentile(d, 90)), 2),
                off_map=round(float(off.mean()), 3))


def picture(path: Path, mp: Map, xy, am, ae, deg, s, title: str):
    en = apply(xy, am, ae, deg, s)
    c, r = mp.en_to_px(en[:, 0], en[:, 1])
    fc, fr = np.nonzero(mp.fill)[1], np.nonzero(mp.fill)[0]
    c0, c1 = int(min(c.min(), fc.min()) - 40), int(max(c.max(), fc.max()) + 40)
    r0, r1 = int(min(r.min(), fr.min()) - 40), int(max(r.max(), fr.max()) + 40)
    H, W = r1 - r0, c1 - c0
    k = 1600 / max(H, W)
    img = np.full((int(H * k) + 1, int(W * k) + 1, 3), 255, np.uint8)
    fill = np.zeros((H, W), np.uint8)
    ys, xs = slice(max(r0, 0), min(r1, mp.fill.shape[0])), slice(max(c0, 0), min(c1, mp.fill.shape[1]))
    fill[ys.start - r0:ys.stop - r0, xs.start - c0:xs.stop - c0] = mp.fill[ys, xs]
    fill = cv2.resize(fill, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA) > 0
    img[fill] = (200, 200, 200)
    pts = np.stack([(c - c0) * k, (r - r0) * k], 1).round().astype(np.int32)
    for p in pts:
        cv2.circle(img, tuple(int(v) for v in p), 1, (0, 0, 220), -1)
    a = np.round([(mp.en_to_px(*ae)[0] - c0) * k, (mp.en_to_px(*ae)[1] - r0) * k]).astype(int)
    cv2.circle(img, tuple(int(v) for v in a), 10, (0, 150, 0), 2)
    cv2.putText(img, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--map", type=Path, required=True)
    ap.add_argument("--ref-georef", required=True, help="georef json of the reference trails (anchor, angle)")
    ap.add_argument("--ref", required=True, help="name=frames spec of the reference (the georef's --frames)")
    ap.add_argument("--variant", action="append", default=[], help="name=frames spec")
    ap.add_argument("--fill-rgb", default="141,106,103")
    ap.add_argument("--fill-tol", type=int, default=60)
    ap.add_argument("--fill-holes", type=int, default=0)
    ap.add_argument("--scale-range", type=float, default=0.4, help="best-scale search: s0 * exp(+-range)")
    ap.add_argument("--out", default="reports/ablation/scores")
    a = ap.parse_args(argv)

    mp = Map(a.map, [tuple(int(x) for x in c.split(",")) for c in a.fill_rgb.split(";") if c], a.fill_tol, a.fill_holes)
    g = json.loads((a.work / a.ref_georef).read_text())
    am0, ae0, deg0 = np.array(g["anchor_model"]), np.array(g["anchor_map_en"]), g["angle_deg"]
    rname, rspec = a.ref.split("=", 1)
    ref = load(a.work, rspec)
    rkeys = list(ref)
    rxy = np.array([ref[k][:2] for k in rkeys])
    akey = rkeys[int(np.argmin(np.linalg.norm(rxy - am0, axis=1)))]
    rstat = trail_stats(ref)
    res = {"map": str(a.map), "anchor_frame": list(akey), "ref_georef": a.ref_georef, "variants": {}}
    out = a.work / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in [a.ref] + a.variant:
        name, sp = spec.split("=", 1)
        fr = ref if name == rname else load(a.work, sp)
        key = akey if akey in fr else min(fr, key=lambda k: (k[0] != akey[0], abs(k[1] - akey[1])))
        ae = apply(ref[key][:2][None], am0, ae0, deg0)[0] if key in ref else ae0
        am = fr[key][:2]
        xy = np.array([v[:2] for v in fr.values()])
        st = trail_stats(fr)
        s0 = rstat["median_step"] / st["median_step"]
        r = dict(stats=st, anchor_key=list(key))
        r["at_scale_1"] = fit(mp, xy, am, ae, 1.0)
        # best scale: coarse log grid around s0, then refine
        grid = s0 * np.exp(np.linspace(-a.scale_range, a.scale_range, 33))
        cs = [(fit(mp, xy, am, ae, s)["mean_out_m"], s) for s in grid]
        sb = min(cs)[1]
        fine = sb * np.exp(np.linspace(-0.03, 0.03, 13))
        best = min((fit(mp, xy, am, ae, s) for s in fine), key=lambda x: x["mean_out_m"])
        r["best"] = best
        res["variants"][name] = r
        b1 = r["at_scale_1"]
        picture(out.parent / f"{out.name}_{name}.jpg", mp, xy, am, ae, b1["angle_deg"], 1.0,
                f"{name}: scale 1, inside {b1['inside'] * 100:.0f}%, mean out {b1['mean_out_m']:.2f} m")
        rows.append((name, st, b1, best))
        print(f"{name:28s} trail {st['trail_length']:7.0f}  s=1: in {b1['inside'] * 100:4.0f}% out {b1['mean_out_m']:6.2f} m"
              f" p90 {b1['p90_out_m']:6.2f} | best s {best['scale']:.3f}: in {best['inside'] * 100:4.0f}%"
              f" out {best['mean_out_m']:6.2f} m", flush=True)
    (out.with_suffix(".json")).write_text(json.dumps(res, indent=1))
    md = ["| variant | trail (units) | extent | inside @1 | mean out @1 (m) | p90 @1 (m) | best scale | inside @best | mean out @best (m) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, st, b1, best in rows:
        md.append(f"| {name} | {st['trail_length']:.0f} | {' x '.join(str(round(v)) for v in st['extent'])} | "
                  f"{b1['inside'] * 100:.0f}% | {b1['mean_out_m']:.2f} | {b1['p90_out_m']:.2f} | {best['scale']:.3f} | "
                  f"{best['inside'] * 100:.0f}% | {best['mean_out_m']:.2f} |")
    (out.with_suffix(".md")).write_text("\n".join(md) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
