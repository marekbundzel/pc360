"""Build the data for the 360 video + map viewer (pc360.viewer).

<env python> -m pc360.viewer_build --work data/work/<ws>
    --frames exports/metric_0/west_frames.npz --frames exports/metric_0/east_frames.npz:reports/join_joined.json
    --georef exports/georef/<name>.json --model sparse/0
    --layer "Survey map=<png or tif>" --layer "Dense cloud top view=<png>" ... --out viewer

Writes <work>/<out>/data.json: per clip the video file, frame times and the camera position (map CRS) and compass
heading of the equirect centre; per map layer a PNG with its north-up bounds. Video proxies go to <out>/video/<vid>.mp4
(make_proxies.sh). Layer images: PNG/JPG with a .pgw/.jgw world file, or a north-up GeoTIFF (tags or .tfw).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from .georef import Map
from .model_io import read_images_bin


def heading(v):
    """compass heading (deg, clockwise from north) of a map-frame vector"""
    return (np.degrees(np.arctan2(v[..., 0], v[..., 1])) + 360) % 360


def layer_image(src: Path, dst: Path):
    """-> bounds dict; copies/converts the image to PNG/JPG next to data.json"""
    suf = src.suffix.lower()
    if suf in (".tif", ".tiff"):
        mp = Map(src)  # north-up GeoTIFF
        img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        if img is None:
            img = cv2.cvtColor(mp.rgb, cv2.COLOR_RGB2BGR)
        res, e0, n0 = mp.res, mp.e0, mp.n0
    else:
        wf = src.with_suffix({".png": ".pgw", ".jpg": ".jgw", ".jpeg": ".jgw"}[suf])
        a, d, b, e, c, f = [float(v) for v in wf.read_text().split()]
        if abs(d) > 1e-9 or abs(b) > 1e-9:
            raise SystemExit(f"{wf}: rotated world file, warp it north-up first")
        img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        res, e0, n0 = a, c, f
    out = dst.with_suffix(".png")
    cv2.imwrite(str(out), img, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    h, w = img.shape[:2]
    # bounds of the outer pixel edges
    return dict(file=out.name, w=w, h=h, west=e0 - res / 2, north=n0 + res / 2, res=res)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--frames", action="append", required=True)
    ap.add_argument("--georef", required=True)
    ap.add_argument("--model", default="sparse/0")
    ap.add_argument("--layer", action="append", default=[], help="Name=path")
    ap.add_argument("--names", default="viewer/clips_src.json", help="vid -> source mp4 (for display names)")
    ap.add_argument("--label", action="append", default=[], help="vid=display name")
    ap.add_argument("--out", default="viewer")
    ap.add_argument("--start", default="", help="video_id the viewer opens first (default: the first clip)")
    a = ap.parse_args()
    ws, out = a.work, a.work / a.out
    out.mkdir(parents=True, exist_ok=True)

    G = json.loads((ws / a.georef).read_text())
    M = np.array(G["transform_model_to_map"])
    imgs = read_images_bin(ws / a.model / "images.bin")
    names = json.loads((ws / a.names).read_text()) if (ws / a.names).exists() else {}

    clips, check = [], []
    for spec in a.frames:
        npz, _, js = spec.partition(":")
        d = np.load(ws / npz)
        # imu_warp: one levelling rotation per group; piece_warp: one rotation per frame ("rot", model -> metric)
        per_frame = "rot" in d.files
        L = None if per_frame else d["level"]
        T = np.eye(4)
        if js:
            T = np.array(json.loads((ws / js).read_text())["transform_move_to_base"])
        A = M @ T  # metric group frame -> map
        for v in np.unique(d["vid"]):
            m = d["vid"] == v
            o = np.argsort(d["frame"][m])
            fr, X = d["frame"][m][o], d["xyz"][m][o]
            Lf = d["rot"][m][o] if per_frame else np.repeat(L[None], len(fr), 0)
            # time in the exported MP4 (imu_warp's "t" is recording time: start-trimmed clips are 89 frames ahead)
            man = ws / "manifests" / f"{v}.json"
            fps = json.loads(man.read_text())["info"]["fps"] if man.exists() else 30000 / 1001
            t = fr / fps
            P = X @ A[:3, :3].T + A[:3, 3]
            hd = np.full(len(fr), np.nan)
            for i, f in enumerate(fr):
                r0 = imgs.get(f"{v}/cam0/frame_{f:06d}.jpg") or imgs.get(f"{v}/cam0/frame_{f}.jpg")
                if r0 is None:
                    continue
                fwd = A[:3, :3] @ (Lf[i] @ (r0[1] @ [0, 0, 1.0]))
                hd[i] = heading(fwd[:2])
                r1 = imgs.get(f"{v}/cam1/frame_{f:06d}.jpg") or imgs.get(f"{v}/cam1/frame_{f}.jpg")
                if r1 is not None:
                    f1 = A[:3, :3] @ (Lf[i] @ (r1[1] @ [0, 0, 1.0]))
                    check.append((heading(f1[:2]) - hd[i] + 540) % 360 - 180)
            ok = ~np.isnan(hd)
            if ok.sum() == 0:
                print("no orientation for", v)
                continue
            # fill gaps by interpolating the unwrapped heading
            u = np.degrees(np.unwrap(np.radians(hd[ok])))
            hd = np.interp(t, t[ok], u) % 360
            src = names.get(str(v), "")
            labels = dict(x.split("=", 1) for x in a.label)
            nm = labels.get(str(v)) or (Path(src).stem if src else str(v))
            clips.append(dict(vid=str(v), name=nm, video=f"video/{v}.mp4",
                              t=np.round(t, 3).tolist(), e=np.round(P[:, 0], 2).tolist(),
                              n=np.round(P[:, 1], 2).tolist(), z=np.round(P[:, 2], 2).tolist(),
                              h=np.round(hd, 1).tolist(), oriented=int(ok.sum())))
            print(f"{v[:60]:60s} {len(fr):4d} frames, {ok.sum():4d} oriented, {t[-1]:6.1f} s")
    if check:
        c = np.array(check)
        print(f"cam1 - cam0 heading: median {np.median(c):.1f} deg (+60 = equirect right is clockwise)")
    sign = 1 if not check or np.median(check) > 0 else -1

    layers = []
    for spec in a.layer:
        nm, _, p = spec.partition("=")
        b = layer_image(Path(p), out / ("layer_" + "".join(ch if ch.isalnum() else "_" for ch in nm.lower())))
        b["name"] = nm
        layers.append(b)
        print("layer", nm, b)
    epsg = int(G.get('epsg') or 0)  # WGS 84 / UTM: 326zz north, 327zz south
    data = dict(crs=f"EPSG:{epsg}", utm_zone=epsg % 100, north=epsg // 100 == 326, yaw_sign=sign,
                anchor=G["anchor_map_en"], clips=sorted(clips, key=lambda c: c["name"].lower()), layers=layers)
    data["start"] = a.start
    (out / "data.json").write_text(json.dumps(data))
    print("wrote", out / "data.json", f"({len(clips)} clips, {len(layers)} layers)")


if __name__ == "__main__":
    main()
