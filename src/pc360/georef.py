"""Georeference a metric cloud to a georeferenced cave map: anchor point + rotation, NO scaling.

<env python> -m pc360.georef --work data/work/<ws> --cloud exports/metric_0/dense_joined.ply
    --frames exports/metric_0/west_frames.npz --frames exports/metric_0/east_frames.npz:reports/join_joined.json
    --map <map.tif> --anchor-model=X,Y --anchor-map=COL,ROW
    [--fit-vids vid_a,vid_b --fit-radius 52] [--angle DEG] [--z0 Z] --out exports/georef/<name>

The map is a north-up GeoTIFF (pixel scale + tiepoint tags, or a .tfw world file) with its EPSG code in the
GeoTIFF keys. The rotation is fitted so that the camera trails (all, or of --fit-vids within --fit-radius m of the anchor) lie inside
the map's passage fill (min mean distance outside), unless --angle is given. Z: model z - z0 (z0 = anchor height,
so Z = 0 at the anchor). Writes:
    <out>.ply            cloud in map coordinates (double x/y/z, colour) - CloudCompare asks for a global shift
    <out>_overlay.png    north-up raster of the cloud (+ .pgw world file + .prj) for QGIS, transparent background
    <out>_trails.geojson camera trails per clip (map CRS)
    <out>.json           transform (4x4, model -> map), fit and comparison stats
    <out>_compare.jpg    map with the cloud footprint and trails drawn on top
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .flythrough import load_frames
from .topview import read_cloud

Image.MAX_IMAGE_PIXELS = None

def utm_prj(epsg: int) -> str | None:
    """ESRI .prj text for WGS 84 / UTM (EPSG 326zz north, 327zz south); None for other CRSs."""
    if epsg // 100 not in (326, 327):
        return None
    zone, south = epsg % 100, epsg // 100 == 327
    return (f'PROJCS["WGS 84 / UTM zone {zone}{"S" if south else "N"}",GEOGCS["WGS 84",DATUM["WGS_1984",'
            'SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
            'PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],'
            f'PARAMETER["central_meridian",{6 * zone - 183}],PARAMETER["scale_factor",0.9996],'
            f'PARAMETER["false_easting",500000],PARAMETER["false_northing",{10000000 if south else 0}],'
            f'UNIT["metre",1],AUTHORITY["EPSG","{epsg}"]]')


class Map:
    def __init__(self, tif: Path, fill_rgb=((141, 106, 103),), tol=60, holes_px=0):
        im = Image.open(tif)
        self.rgb = np.array(im.convert("RGB"))
        tags = im.tag_v2 if hasattr(im, "tag_v2") else {}
        keys = tags.get(34735)
        if tags.get(33550) and tags.get(33922):  # GeoTIFF pixel scale + tiepoint (PixelIsArea: pixel corner)
            sx, sy = tags[33550][:2]; tp = tags[33922]
            if tp[0] or tp[1]:
                raise SystemExit("GeoTIFF tiepoint not at pixel 0,0: not supported")
            area = not keys or 1025 not in keys[4::4] or keys[4:][list(keys[4::4]).index(1025) * 4 + 3] == 1
            self.res = (sx + sy) / 2
            self.e0, self.n0 = tp[3] + (self.res / 2 if area else 0), tp[4] - (self.res / 2 if area else 0)
        else:
            tfw = [float(v) for v in tif.with_suffix(".tfw").read_text().split()]
            if abs(tfw[1]) > 1e-9 or abs(tfw[2]) > 1e-9 or abs(tfw[0] + tfw[3]) > 1e-6:
                raise SystemExit("map world file has rotation or non-square pixels: not supported")
            self.res, self.e0, self.n0 = tfw[0], tfw[4], tfw[5]  # centre of the top-left pixel
        self.epsg = None
        if keys:
            k = list(keys)
            for i in range(4, len(k), 4):
                if k[i] in (3072, 2048):  # ProjectedCSTypeGeoKey / GeographicTypeGeoKey
                    self.epsg = k[i + 3]
        fill = np.zeros(self.rgb.shape[:2], bool)
        for c in fill_rgb:   # passage fill colour(s); symbols inside passages in another colour can be listed too
            fill |= np.abs(self.rgb.astype(int) - list(c)).sum(2) < tol
        self.fill = cv2.morphologyEx(fill.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # rubble symbols count
        if holes_px:   # small enclosed holes (boulder symbols drawn inside a passage) count as passage
            n, lab, st, _ = cv2.connectedComponentsWithStats(1 - self.fill, connectivity=4)
            small = np.zeros(n, bool); small[1:] = st[1:, cv2.CC_STAT_AREA] < holes_px
            border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
            small[border] = False
            self.fill[small[lab]] = 1
        self.outside = cv2.distanceTransform(1 - self.fill, cv2.DIST_L2, 5) * self.res  # m to nearest passage

    def px_to_en(self, col, row):
        return self.e0 + np.asarray(col) * self.res, self.n0 - np.asarray(row) * self.res

    def en_to_px(self, e, n):
        return (np.asarray(e) - self.e0) / self.res, (self.n0 - np.asarray(n)) / self.res

    def dist_outside(self, e, n):
        c, r = self.en_to_px(e, n)
        ok = (c >= 0) & (c < self.fill.shape[1] - 1) & (r >= 0) & (r < self.fill.shape[0] - 1)
        d = np.full(len(c), np.nan)
        d[ok] = self.outside[r[ok].astype(int), c[ok].astype(int)]
        return d


def rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def apply(xy, anchor_m, anchor_en, deg, s=1.0):
    return anchor_en + s * (xy - anchor_m) @ rot(deg).T


def fit_angle(mp, pts, anchor_m, anchor_en, lo=0, hi=360, step=0.25):
    best = None
    for deg in np.arange(lo, hi, step):
        en = apply(pts, anchor_m, anchor_en, deg)
        d = mp.dist_outside(en[:, 0], en[:, 1])
        c = np.nanmean(np.where(np.isnan(d), 50, d))
        if best is None or c < best[1]:
            best = (float(deg), float(c))
    return best


def write_ply_double(path: Path, xyz, rgb):
    rec = np.empty(len(xyz), [("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec["x"], rec["y"], rec["z"] = xyz.T
    rec["red"], rec["green"], rec["blue"] = rgb.T
    hdr = ("ply\nformat binary_little_endian 1.0\n" f"element vertex {len(xyz)}\n"
           "property double x\nproperty double y\nproperty double z\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as f:
        f.write(hdr.encode()); f.write(rec.tobytes())


def overlay_png(path: Path, en, rgb, res, epsg):
    e0, n1 = np.floor(en[:, 0].min()) - 2, np.ceil(en[:, 1].max()) + 2
    W = int(np.ceil((en[:, 0].max() + 2 - e0) / res)); H = int(np.ceil((n1 - en[:, 1].min() + 2) / res))
    col = ((en[:, 0] - e0) / res).astype(np.int64); row = ((n1 - en[:, 1]) / res).astype(np.int64)
    k = row * W + col
    cnt = np.bincount(k, minlength=W * H).astype(np.float32)
    img = np.zeros((W * H, 4), np.float32)
    for c in range(3):
        img[:, c] = np.bincount(k, rgb[:, c].astype(np.float32), minlength=W * H)
    m = cnt > 0
    img[m, :3] /= cnt[m, None]
    d = np.sqrt(cnt); d = np.clip(d / max(np.percentile(d[m], 95), 1e-6), 0, 1)
    img[:, :3] *= (0.4 + 0.6 * d)[:, None]
    img[:, 3] = np.where(m, 120 + 135 * d, 0)
    cv2.imwrite(str(path), cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8).reshape(H, W, 4), cv2.COLOR_RGBA2BGRA))
    path.with_suffix(".pgw").write_text(f"{res}\n0\n0\n{-res}\n{e0 + res / 2:.4f}\n{n1 - res / 2:.4f}\n")
    if utm_prj(epsg):
        path.with_suffix(".prj").write_text(utm_prj(epsg))
    return W, H


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--cloud", required=True)
    ap.add_argument("--frames", action="append", required=True)
    ap.add_argument("--map", required=True, type=Path)
    ap.add_argument("--anchor-model", required=True, help="x,y in model metres")
    ap.add_argument("--anchor-map", required=True, help="col,row in map pixels")
    ap.add_argument("--fit-vids", default="", help="comma list of clip ids whose trails define the rotation")
    ap.add_argument("--fit-radius", type=float, default=50)
    ap.add_argument("--angle", type=float, help="rotation, deg counter-clockwise (skips the fit)")
    ap.add_argument("--z0", type=float, default=0.0)
    ap.add_argument("--overlay-res", type=float, default=0.1)
    ap.add_argument("--out", default="exports/georef/cloud")
    ap.add_argument("--fill-rgb", default="141,106,103", help="passage fill colour(s) of the map, 'r,g,b;r,g,b'")
    ap.add_argument("--fill-tol", type=int, default=60, help="colour tolerance (sum of |dR|+|dG|+|dB|)")
    ap.add_argument("--crop", type=float, help="drop cloud points farther than this (m) outside the trails' bounding box")
    ap.add_argument("--fill-holes", type=int, default=0, help="enclosed holes smaller than this (map px) count as passage")
    a = ap.parse_args()

    mp = Map(a.map, [tuple(int(x) for x in c.split(",")) for c in a.fill_rgb.split(";") if c], a.fill_tol, a.fill_holes)
    am = np.array([float(v) for v in a.anchor_model.split(",")])
    ae = np.array(mp.px_to_en(*[float(v) for v in a.anchor_map.split(",")]))
    trails = load_frames(a.work, a.frames)
    rep = dict(map=str(a.map), epsg=mp.epsg, fill_rgb=a.fill_rgb, anchor_model=am.tolist(), anchor_map_en=ae.tolist(), z0=a.z0, scale=1.0)

    allp = np.vstack(list(trails.values()))[:, :2]
    if a.angle is None:
        if a.fit_vids:
            sel = np.vstack([trails[v][:, :2] for v in a.fit_vids.split(",") if v])
            sel = sel[np.linalg.norm(sel - am, axis=1) < a.fit_radius]
        else:  # whole cave: every trail point counts
            sel = allp
        deg, c = fit_angle(mp, sel, am, ae)
        deg, c = fit_angle(mp, sel, am, ae, deg - 1, deg + 1, 0.05)
        rep.update(fit_vids=a.fit_vids or "all", fit_radius=a.fit_radius if a.fit_vids else None, fit_points=len(sel), fit_mean_outside_m=round(c, 3))
    else:
        deg = a.angle
    gdeg, gc = fit_angle(mp, allp, am, ae)
    gdeg, gc = fit_angle(mp, allp, am, ae, gdeg - 1, gdeg + 1, 0.05)
    rep.update(angle_deg=round(deg, 2), whole_cave_best_angle_deg=round(gdeg, 2))
    # informational only: which scale would fit the whole map best (not applied)
    sbest = min(((s, np.nanmean(np.nan_to_num(mp.dist_outside(*apply(allp, am, ae, gdeg, s).T), nan=50)))
                 for s in np.arange(0.85, 1.25, 0.01)), key=lambda x: x[1])
    rep["whole_cave_best_scale_info"] = round(float(sbest[0]), 2)

    R = rot(deg)
    M = np.eye(4); M[:2, :2] = R; M[:2, 3] = ae - R @ am; M[2, 3] = -a.z0
    rep["transform_model_to_map"] = M.tolist()

    # comparison: per clip, how far the trail lies outside the mapped passages
    stats = {}
    for v, p in trails.items():
        d = mp.dist_outside(*apply(p[:, :2], am, ae, deg).T)
        stats[v] = dict(n=len(p), inside=round(float(np.mean(d == 0)), 3), mean_out_m=round(float(np.nanmean(d)), 2),
                        max_out_m=round(float(np.nanmax(d)), 1))
    d = mp.dist_outside(*apply(allp, am, ae, deg).T)
    rep["all_trails"] = dict(inside=round(float(np.mean(d == 0)), 3), mean_out_m=round(float(np.nanmean(d)), 2),
                             p90_out_m=round(float(np.nanpercentile(d, 90)), 2), max_out_m=round(float(np.nanmax(d)), 1))
    rep["clips"] = stats

    out = a.work / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out.parent / (out.name + "_mapfill.png")), mp.fill * 255)   # what counted as mapped passage
    xyz, rgb = read_cloud(a.work / a.cloud)
    if a.crop is not None:
        alltr = np.vstack(list(trails.values()))
        lo, hi = alltr.min(0) - a.crop, alltr.max(0) + a.crop
        keep = np.all((xyz >= lo) & (xyz <= hi), 1)
        xyz, rgb = xyz[keep], rgb[keep]
        rep["crop_m"] = a.crop; rep["cropped_points"] = int((~keep).sum())
    rgb = rgb.astype(np.uint8)
    g = np.empty_like(xyz); g[:, :2] = apply(xyz[:, :2], am, ae, deg); g[:, 2] = xyz[:, 2] - a.z0
    write_ply_double(out.with_suffix(".ply"), g, rgb)
    rep["overlay_px"] = overlay_png(out.parent / (out.name + "_overlay.png"), g[:, :2], rgb, a.overlay_res, mp.epsg)

    feats = []
    for v, p in trails.items():
        en = apply(p[:, :2], am, ae, deg)
        feats.append(dict(type="Feature", properties=dict(clip=v),
                          geometry=dict(type="LineString", coordinates=[[round(x, 3), round(y, 3), round(z - a.z0, 2)]
                                                                        for (x, y), z in zip(en, p[:, 2])])))
    gj = dict(type="FeatureCollection", features=feats,
              crs=dict(type="name", properties=dict(name=f"urn:ogc:def:crs:EPSG::{mp.epsg}")))
    (out.parent / (out.name + "_trails.geojson")).write_text(json.dumps(gj))

    # comparison picture on the map
    c, r = mp.en_to_px(g[:, 0], g[:, 1])
    c0, c1 = int(max(c.min() - 60, 0)), int(min(c.max() + 60, mp.rgb.shape[1]))
    r0, r1 = int(max(r.min() - 60, 0)), int(min(r.max() + 60, mp.rgb.shape[0]))
    S = 2
    base = cv2.resize(mp.rgb[r0:r1, c0:c1, ::-1], None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
    base = (0.55 * base + 0.45 * 255).astype(np.uint8)
    foot = np.zeros(base.shape[:2], np.float32)
    ci = ((c - c0) * S).astype(int); ri = ((r - r0) * S).astype(int)
    ok = (ci >= 0) & (ci < base.shape[1]) & (ri >= 0) & (ri < base.shape[0])
    np.add.at(foot, (ri[ok], ci[ok]), 1)
    foot = cv2.GaussianBlur(foot, (0, 0), 1.0) > 0.3
    base[foot] = (0.5 * base[foot] + 0.5 * np.array([255, 200, 0])).astype(np.uint8)
    for v, p in trails.items():
        en = apply(p[:, :2], am, ae, deg)
        pc, pr = mp.en_to_px(en[:, 0], en[:, 1])
        pts = np.stack([(pc - c0) * S, (pr - r0) * S], 1).round().astype(np.int32)
        cv2.polylines(base, [pts], False, (0, 0, 230), 2, cv2.LINE_AA)
    ac, ar = mp.en_to_px(*ae)
    cv2.circle(base, (int((ac - c0) * S), int((ar - r0) * S)), 14, (0, 140, 0), 3, cv2.LINE_AA)
    txt = (f"Cloud (cyan) and camera trails (red) on the map. Rotation {deg:.2f} deg, scale 1 (not rescaled). "
           f"Trails inside mapped passages: {rep['all_trails']['inside'] * 100:.0f}%. Green circle: anchor (entrance).")
    bar = np.full((44, base.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(out.parent / (out.name + "_compare.jpg")), np.vstack([bar, base]), [cv2.IMWRITE_JPEG_QUALITY, 90])

    (out.with_suffix(".json")).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("clips", "transform_model_to_map")}, indent=1))
    for v, s in sorted(stats.items(), key=lambda x: -x[1]["mean_out_m"]):
        print(f"  {v[:60]:60s} inside {s['inside'] * 100:4.0f}%  mean out {s['mean_out_m']:.2f} m  max {s['max_out_m']} m")


if __name__ == "__main__":
    main()
