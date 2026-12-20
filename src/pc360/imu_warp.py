"""Level and metrically scale a sparse model with a scale that may vary along the route.

The global mapper's scale drifts along long cave passages (pc360.imu_scale showed 7-21 m/unit
inside one model), so a single factor is not enough. Per group of clips:

1. Level: rotate so the mean frame image-up (= gravity, Studio horizon-levelled exports) is +Z.
2. Local scale per kept frame: IMU fit (pc360.imu_scale.fit_clip) in sliding time windows,
   interpolated over time; clips without an .insv get the group median.
3. Warp the camera trail: unknown metric centres c'_k, least squares on
       c'_j - c'_i = s_ij * (c_j - c_i)
   for consecutive frames of a clip and for nearby frames of different clips (same place seen
   twice), first frame anchored. Solved with conjugate gradients on the graph Laplacian.
4. Each 3D point moves with the frame that observes it most:  p' = c'_f + s_f (p - c_f).

Usage:
    python -m pc360.imu_warp --work data/work/<ws> --model 0 --insv data/clips/<cave>/INSV
        [--group name=vid,vid ...]  (default: one group "all" with every clip in the model)
Output: exports/metric_<model>/<group>.ply, <group>_trail.ply, reports/imu_warp_<group>.json.
Coordinates are metres, Z up, origin at the group's first frame; heading is arbitrary.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

from .imu_scale import fit_clip, load_imu, read_frames
from .level import rotation_to_z
from .preprocess import video_id_from_path
from .split_export import PALETTE, write_ply


def window_scales(frames: dict, fps: float, offset: int, t_imu, acc, window=60.0, step=30.0):
    """Return (times, scales, corrs) of sliding-window IMU fits for one clip."""
    ks = sorted(frames)
    t = (np.array(ks) + offset) / fps
    out = []
    for t0 in np.arange(t[0], max(t[0] + 1e-3, t[-1] - window / 2), step):
        sub = {k: frames[k] for k, x in zip(ks, t) if t0 <= x < t0 + window}
        if len(sub) < 40:
            continue
        r = fit_clip(sub, fps, offset, t_imu, acc, lags=[0.0])
        if r and r["corr"] >= 0.7 and r["scale_m_per_unit"] > 0:
            out.append((t0 + window / 2, r["scale_m_per_unit"], r["corr"]))
    return np.array(out).reshape(-1, 3)


def cg_solve(n, ei, ej, w, rhs, anchor, iters=20000, tol=1e-12, x0=None, precond=True, info=None):
    """Solve min sum w (x_j - x_i - d)^2 with x[anchor] fixed: Laplacian system via Jacobi-preconditioned CG.

    Long chains are badly conditioned (~n^2), so plain CG stops early with a smoothed-out trail;
    start from x0 (e.g. the trail integrated along each clip) and stop on the relative residual.
    precond=False gives plain CG (ablation); `info` (dict) receives iterations and the final relative residual.
    """
    deg = np.bincount(ei, w, n) + np.bincount(ej, w, n)
    deg[anchor] += 1e6
    inv = 1.0 / deg if precond else np.ones(n)

    def L(x):
        y = deg[:, None] * x
        np.subtract.at(y, ei, w[:, None] * x[ej])
        np.subtract.at(y, ej, w[:, None] * x[ei])
        return y

    x = np.zeros((n, 3)) if x0 is None else x0.astype(float).copy()
    r = rhs - L(x)
    z = inv[:, None] * r
    p = z.copy()
    rz = (r * z).sum(0)
    stop = tol * max((rhs * rhs).sum(), 1e-300)
    it = 0
    for it in range(iters):
        if (r * r).sum() < stop:
            break
        Ap = L(p)
        a = rz / np.maximum((p * Ap).sum(0), 1e-300)
        x += a * p
        r -= a * Ap
        z = inv[:, None] * r
        rzn = (r * z).sum(0)
        p = z + (rzn / np.maximum(rz, 1e-300)) * p
        rz = rzn
    if info is not None:
        info.update(iterations=int(it), rel_residual=float(np.sqrt((r * r).sum() / max((rhs * rhs).sum(), 1e-300))))
    return x


def apply_scale_mode(S: np.ndarray, mode: str, value: float | None = None) -> np.ndarray:
    """Ablation: 'window' keeps the per-frame IMU scale, 'global' uses its median everywhere, 'none' = model units;
    a given value overrides all."""
    if value is not None:
        return np.full_like(S, value)
    if mode == "global":
        return np.full_like(S, np.median(S))
    if mode == "none":
        return np.ones_like(S)
    return S


def dominant_frames(points_bin: Path, image_frame: np.ndarray, min_track=2):
    """For each point: xyz, rgb, index of the frame that observes it most."""
    buf = points_bin.read_bytes()
    (n,) = struct.unpack_from("<Q", buf, 0)
    off = 8
    xyz = np.empty((n, 3)); rgb = np.empty((n, 3), np.uint8); fr = np.full(n, -1, np.int64)
    head = struct.Struct("<Q3d3BdQ")
    for i in range(n):
        _pid, x, y, z, r, g, b, _err, tl = head.unpack_from(buf, off)
        off += head.size
        ids = np.frombuffer(buf, np.uint32, 2 * tl, off)[0::2]
        off += 8 * tl
        if tl < min_track:
            continue
        f = image_frame[ids]
        f = f[f >= 0]
        if len(f) == 0:
            continue
        u, c = np.unique(f, return_counts=True)
        xyz[i] = (x, y, z); rgb[i] = (r, g, b); fr[i] = u[c.argmax()]
    k = fr >= 0
    return xyz[k], rgb[k], fr[k]


def image_frame_index(images_bin: Path, key_to_idx: dict) -> np.ndarray:
    ids, idx = [], []
    with open(images_bin, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            iid = struct.unpack("<I7dI", f.read(64))[0]
            name = bytearray()
            while (c := f.read(1)) != b"\0":
                name += c
            (npt,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * npt, 1)
            vid, _cam, fn = name.decode().split("/")
            ids.append(iid)
            idx.append(key_to_idx.get((vid, int(fn.rsplit("_", 1)[1].split(".")[0])), -1))
    out = np.full(max(ids) + 1, -1, np.int64)
    out[ids] = idx
    return out


def drop_detours(fr: dict, step: float, jump=20.0, max_len=80, ratio=3.0, min_trusted=10):
    """Drop short runs of frames that the mapper put far off the route (crawls, rope climbs).

    The clip is split where consecutive frames are more than `jump` median steps apart. A run of at
    most `max_len` frames is dropped if going through it is a big detour compared with going
    straight between the nearest trusted runs (>= `min_trusted` frames) before and after it, or if
    it is shorter than `min_trusted` and far from both. Returns (clean dict, dropped frames).
    """
    ks = sorted(fr)
    p = np.array([fr[k][0] for k in ks])
    cut = np.flatnonzero(np.linalg.norm(np.diff(p, axis=0), axis=1) > jump * step) + 1
    runs = np.split(np.arange(len(ks)), cut)
    trusted = [len(r) >= min_trusted for r in runs]
    keep = [True] * len(runs)
    if any(trusted):
        for i, r in enumerate(runs):
            if trusted[i] or len(r) > max_len:
                continue
            prv = next((runs[j] for j in range(i - 1, -1, -1) if trusted[j]), None)
            nxt = next((runs[j] for j in range(i + 1, len(runs)) if trusted[j]), None)
            a = p[prv[-1]] if prv is not None else p[nxt[0]]
            b = p[nxt[0]] if nxt is not None else p[prv[-1]]
            far = min(np.linalg.norm(p[r] - a, axis=1).min(), np.linalg.norm(p[r] - b, axis=1).min())
            detour = np.linalg.norm(p[r[0]] - a) + np.linalg.norm(p[r[-1]] - b)
            if detour > ratio * np.linalg.norm(b - a) + jump * step or far > jump * step and len(r) < min_trusted:
                keep[i] = False
    kept = {ks[j]: fr[ks[j]] for r, k in zip(runs, keep) if k for j in r}
    return kept, [ks[j] for r, k in zip(runs, keep) if not k for j in r]


def warp_group(work: Path, model: str, name: str, vids: list[str], frames_all: dict, match: dict,
               insv_dir: Path, window: float, link_steps: float, chain: bool = False,
               break_steps: float = 20.0, break_weight: float = 0.01, scale_mode: str = "window",
               precond: bool = True, x0_mode: str = "clip", out_name: str | None = None,
               points: bool = True, scale_value: float | None = None) -> dict:
    out_name = out_name or name
    rep = {"group": name, "clips": {}, "dropped_frames": {}, "scale_mode": scale_mode,
           "precond": precond, "x0": x0_mode}
    # --- drop frames the mapper put off the route
    st = []
    for vid in vids:
        p = np.array([frames_all[vid][k][0] for k in sorted(frames_all[vid])])
        st.append(np.linalg.norm(np.diff(p, axis=0), axis=1))
    step = float(np.median(np.concatenate(st)))
    frames_all = dict(frames_all)
    for vid in vids:
        frames_all[vid], dropped = drop_detours(frames_all[vid], step)
        if dropped:
            rep["dropped_frames"][vid] = dropped
    # --- frames of this group, in clip order given
    keys, C, U, T, clip_of = [], [], [], [], []
    for ci, vid in enumerate(vids):
        fr = frames_all[vid]
        man = json.loads((work / "manifests" / f"{vid}.json").read_text(encoding="utf-8"))
        fps = man["info"]["fps"]
        m = match.get(vid)
        off = m["offset_frames"] if m else 0
        for k in sorted(fr):
            keys.append((vid, k)); C.append(fr[k][0]); U.append(fr[k][1]); T.append((k + off) / fps)
            clip_of.append(ci)
    C, T, clip_of = np.array(C), np.array(T), np.array(clip_of)
    ups = np.array([u for u in U if u is not None])
    up = ups.mean(0); up /= np.linalg.norm(up)
    R = rotation_to_z(up)
    C = C @ R.T

    # --- local scale per frame
    S = np.full(len(C), np.nan)
    for ci, vid in enumerate(vids):
        m = match.get(vid)
        sel = clip_of == ci
        info = {"frames": int(sel.sum())}
        if m and m.get("insv"):
            fps = json.loads((work / "manifests" / f"{vid}.json").read_text(encoding="utf-8"))["info"]["fps"]
            t_imu, acc = load_imu([insv_dir / p for p in m["insv"]])
            ws = window_scales(frames_all[vid], fps, m["offset_frames"], t_imu, acc, window, window / 2)
            if len(ws) == 0:
                r = fit_clip(frames_all[vid], fps, m["offset_frames"], t_imu, acc, lags=[0.0])
                if r and r["corr"] >= 0.7:
                    ws = np.array([[T[sel].mean(), r["scale_m_per_unit"], r["corr"]]])
            if len(ws):
                S[sel] = np.interp(T[sel], ws[:, 0], ws[:, 1])
                info.update(windows=[[round(a, 1), round(b, 3), round(c, 2)] for a, b, c in ws])
        rep["clips"][vid] = info
    if np.all(np.isnan(S)):
        raise RuntimeError(f"group {name}: no clip has usable IMU data")
    S[np.isnan(S)] = np.nanmedian(S)
    S = apply_scale_mode(S, scale_mode, scale_value)

    # --- edges: consecutive frames per clip (+ clip ends if chained) + nearby frames of other clips
    ei, ej = [], []
    for ci in range(len(vids)):
        idx = np.flatnonzero(clip_of == ci)
        ei += list(idx[:-1]); ej += list(idx[1:])
    if chain:
        for ci in range(len(vids) - 1):
            ei.append(np.flatnonzero(clip_of == ci)[-1]); ej.append(np.flatnonzero(clip_of == ci + 1)[0])
    ei, ej = np.array(ei), np.array(ej)
    steps = np.linalg.norm(C[ej] - C[ei], axis=1)
    med_step = np.median(steps)
    # a break: the mapper put consecutive frames far apart (lost tracking, weak clip junction);
    # the model offset there is arbitrary, so only a weak "about the same place" link is kept
    brk = steps > break_steps * med_step
    radius = link_steps * med_step
    n_cross = 0
    xi, xj = [], []
    for a in range(0, len(C), 500):
        dd = np.linalg.norm(C[a:a + 500, None, :] - C[None, :, :], axis=2)
        dd[clip_of[a:a + 500, None] == clip_of[None, :]] = np.inf
        ii, jj = np.nonzero(dd < radius)
        ii += a
        keep = ii < jj
        xi += list(ii[keep]); xj += list(jj[keep]); n_cross += int(keep.sum())
    ei, ej = np.r_[ei, xi].astype(int), np.r_[ej, xj].astype(int)
    brk = np.r_[brk, np.zeros(len(xi), bool)]
    w = np.where(brk, break_weight, 1.0)
    s_e = (S[ei] + S[ej]) / 2
    d = s_e[:, None] * (C[ej] - C[ei])
    d[brk] = 0
    rep["breaks"] = [{"from": f"{keys[i][0]} frame {keys[i][1]}", "to": f"{keys[j][0]} frame {keys[j][1]}",
                      "seconds": round(float(T[j] - T[i]), 1) if clip_of[i] == clip_of[j] else None,
                      "model_gap_steps": round(float(steps[k] / med_step))}
                     for k, (i, j) in enumerate(zip(ei[:len(steps)], ej[:len(steps)])) if brk[k]]
    rhs = np.zeros((len(C), 3))
    np.add.at(rhs, ej, w[:, None] * d)
    np.subtract.at(rhs, ei, w[:, None] * d)
    # start from the trail integrated along each clip (clip starts placed by the median scale)
    x0 = np.median(S) * (C - C[0])
    for ci in range(len(vids)):
        idx = np.flatnonzero(clip_of == ci)
        sd = ((S[idx[1:]] + S[idx[:-1]]) / 2)[:, None] * np.diff(C[idx], axis=0)
        sd[np.linalg.norm(np.diff(C[idx], axis=0), axis=1) > break_steps * med_step] = 0
        x0[idx] = x0[idx[0]] + np.r_[np.zeros((1, 3)), np.cumsum(sd, 0)]
    if x0_mode == "zero":
        x0 = np.zeros_like(x0)
    cg = {}
    Cm = cg_solve(len(C), ei, ej, w, rhs, 0, x0=x0, precond=precond, info=cg)
    rep["cg"] = cg
    Cm -= Cm[0]
    resid = np.linalg.norm(Cm[ej] - Cm[ei] - d, axis=1)[~brk]

    # --- points
    key_to_idx = {k: i for i, k in enumerate(keys)}
    sp = work / "sparse" / model
    img_fr = image_frame_index(sp / "images.bin", key_to_idx)
    out = work / "exports" / f"metric_{model}"
    P = np.zeros((0, 3))
    if points:
        xyz, rgb, f = dominant_frames(sp / "points3D.bin", img_fr)
        P = Cm[f] + S[f, None] * (xyz @ R.T - C[f])
        write_ply(out / f"{out_name}.ply", P, rgb)
    write_ply(out / f"{out_name}_trail.ply", Cm, np.array([PALETTE[c % len(PALETTE)] for c in clip_of], np.uint8))
    np.savez(out / f"{out_name}_frames.npz", vid=np.array([k[0] for k in keys]), frame=np.array([k[1] for k in keys]),
             t=T, xyz=Cm, scale=S, clip=clip_of, model_xyz=C, level=R)
    # metric frame centres (join_halves); model_xyz = levelled model centres, so any model point p maps as
    # Cm[f] + S[f] * (R @ p - model_xyz[f])  (pc360.dense_merge)
    seg = np.linalg.norm(np.diff(Cm, axis=0), axis=1)
    seg[np.diff(clip_of) != 0] = 0
    seg[seg > 10 * np.median(seg)] = 0  # do not count jumps across breaks
    rep.update(points=int(len(P)), frames=int(len(C)), cross_links=n_cross,
               scale_min=float(S.min()), scale_median=float(np.median(S)), scale_max=float(S.max()),
               trail_length_m=float(seg.sum()), extent_m=[float(x) for x in np.ptp(Cm, 0)],
               edge_residual_m_median=float(np.median(resid)), edge_residual_m_p99=float(np.percentile(resid, 99)),
               level_rotation=R.tolist())
    (work / "reports").mkdir(exist_ok=True)
    (work / "reports" / f"imu_warp_{out_name}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--model", default="0")
    ap.add_argument("--insv", type=Path, required=True)
    ap.add_argument("--match", type=Path)
    ap.add_argument("--group", action="append", help="name=video_id,video_id,... (default: all)")
    ap.add_argument("--window", type=float, default=60.0, help="IMU scale window, seconds")
    ap.add_argument("--link-steps", type=float, default=3.0,
                    help="cross-clip link radius in median frame steps")
    ap.add_argument("--chain", action="store_true",
                    help="clips are one pass in the given order: link each clip's end to the next start")
    ap.add_argument("--scale-mode", choices=["window", "global", "none"], default="window",
                    help="ablation: per-window IMU scale (default), one median scale, or none (model units)")
    ap.add_argument("--scale-value", type=float, help="ablation: this one scale (m/unit) for every frame")
    ap.add_argument("--plain-cg", action="store_true", help="ablation: CG without the Jacobi preconditioner")
    ap.add_argument("--x0", choices=["clip", "zero"], default="clip", help="ablation: CG start")
    ap.add_argument("--suffix", default="", help="appended to the output names (ablation runs)")
    ap.add_argument("--no-points", action="store_true", help="trail and frames only, no point cloud (faster)")
    a = ap.parse_args(argv)
    match_list = json.loads((a.match or a.work / "insv_match.json").read_text(encoding="utf-8"))
    for m in match_list:  # older match files store one .insv as a string
        if isinstance(m.get("insv"), str):
            m["insv"] = [m["insv"]]
    match = {video_id_from_path(Path(m["mp4"])): m for m in match_list}
    frames = read_frames(a.work / "sparse" / a.model / "images.bin")
    groups = {}
    for g in a.group or [f"all={','.join(sorted(frames))}"]:
        n, v = g.split("=", 1)
        groups[n] = [x for x in v.split(",") if x in frames]
    for n, vids in groups.items():
        r = warp_group(a.work, a.model, n, vids, frames, match, a.insv, a.window, a.link_steps, a.chain,
                       scale_mode=a.scale_mode, precond=not a.plain_cg, x0_mode=a.x0, out_name=n + a.suffix,
                       points=not a.no_points, scale_value=a.scale_value)
        print(f"{n}: {r['frames']} frames, {r['points']} points, scale {r['scale_min']:.2f}-{r['scale_max']:.2f}"
              f" m/unit, trail {r['trail_length_m']:.0f} m, extent {[round(x) for x in r['extent_m']]} m,"
              f" link residual median {r['edge_residual_m_median']:.3f} m, {r['cross_links']} cross links,"
              f" dropped {sum(map(len, r['dropped_frames'].values()))} off-route frames, {len(r['breaks'])} breaks")
        for b in r["breaks"]:
            print(f"   break: {b['from']} -> {b['to']}  ({b['seconds']} s, model gap {b['model_gap_steps']} steps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
