"""Level, scale and re-join a sparse model that the mapper broke into pieces (pc360.imu_warp, plus pieces).

imu_warp keeps the mapper's rotation of every piece and levels the whole group with one up vector,
so pieces that the mapper placed at an arbitrary angle (after a crawl, at a clip junction) stay
twisted. Here every piece gets its own rotation first:

* In-clip breaks: Insta360 Studio exports are horizon-levelled and heading-locked (the equirect frame
  turns < 1 deg in 7 s, measured on our test cave), so the camera frame just before and just after the break
  has the same world orientation. That fixes the rotation of the next piece (all 3 axes). The unseen
  movement across the gap is the mean of the metric velocities just before and after it times the gap
  (test on cut-out gaps: median error 0.15 m for 1 s, 0.4 m for 3 s, 0.85 m for 7 s).
* Clip junctions with a bridge model (a small COLMAP model of the end of clip A and the start of clip B,
  images <a|b>_t<sec>_v<k>.jpg made by pc360.bridge): rotation and offset come from it.
* --orb vid=<trajectory>: an ORB-SLAM3 mono-inertial track of the same recording (metric from its own IMU
  fusion) sets the scale of the clip's pieces shorter than --window and the offset across its in-clip gaps. Needed where the
  mapper gives a short piece its own scale that the IMU windows cannot resolve (seen in a test cave: a 5 s piece between
  two breaks ran at 4 m/s, i.e. ~18 m too long).
* Other breaks keep a weak "same place" link; their components are only levelled on their own.
* Hidden breaks (--break-deg): the positions stay connected but the camera frame jumps between consecutive frames of
  a clip (the mapper bent the model at a weak joint; seen in an auto-densified crawl clip of a test cave, 62 deg in 1 s). Joined as above.

Then, as imu_warp: local IMU scale per frame, least squares on frame-to-frame offsets, points follow
the frame that observes them most.

Usage:
    python -m pc360.piece_warp --work data/work/<ws> --insv data/clips/<cave>/INSV
        [--bridge <vidA>=<vidB>:data/work/<ws>/gap_a_b ...] [--out pieces]
Output: exports/metric_<m>/<out>.ply, <out>_trail.ply, <out>_frames.npz, reports/piece_warp_<out>.json
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

from .imu_scale import fit_clip, load_imu, qrot
from .imu_warp import apply_scale_mode, cg_solve, dominant_frames, drop_detours, image_frame_index, window_scales
from .level import rotation_to_z
from .preprocess import video_id_from_path
from .split_export import PALETTE, write_ply

# view directions of the bridge views (pc360.bridge ring layout): 4 pitch rings x 12 yaws + zenith
BRIDGE_DIRS = [(y, p) for p in (-35, 0, 30, 60) for y in range(0, 360, 30)] + [(0, 90)]


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def mean_rot(Rs) -> np.ndarray:
    u, _, vt = np.linalg.svd(np.sum(Rs, axis=0))
    R = u @ vt
    if np.linalg.det(R) < 0:
        R = u @ np.diag([1, 1, -1]) @ vt
    return R


def read_images(path: Path, cam: str | None = "cam0"):
    """Yield (name, cam_from_world R, centre) from a COLMAP images.bin (only `cam` views of rigs)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            _iid, qw, qx, qy, qz, tx, ty, tz, _cid = struct.unpack("<I7dI", f.read(64))
            name = bytearray()
            while (c := f.read(1)) != b"\0":
                name += c
            (npt,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * npt, 1)
            name = name.decode()
            if cam and f"/{cam}/" not in name:
                continue
            R = qrot(qw, qx, qy, qz)
            yield name, R, -R.T @ np.array([tx, ty, tz])


def model_frames(work: Path, model: str) -> dict:
    """{vid: {frame: (centre, world_from_equirect)}} from cam0 (= equirect frame); cached as npz."""
    cache = work / "exports" / f"metric_{model}" / "poses_cam0.npz"
    src = work / "sparse" / model / "images.bin"
    if not cache.exists() or cache.stat().st_mtime < src.stat().st_mtime:
        V, F, Rs, Cs = [], [], [], []
        for name, R, c in read_images(src):
            vid, _cam, fn = name.split("/")
            V.append(vid); F.append(int(fn.rsplit("_", 1)[1].split(".")[0])); Rs.append(R.T); Cs.append(c)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, vid=np.array(V), frame=np.array(F), W=np.array(Rs), C=np.array(Cs))
    z = np.load(cache)
    out: dict = {}
    for v, f, W, c in zip(z["vid"], z["frame"], z["W"], z["C"]):
        out.setdefault(str(v), {})[int(f)] = (c, W)
    return out


def bridge_model(gap_dir: Path):
    """Pick the bridge model holding most of both sides; return {(side, sec): (centre, world_from_equirect)}."""
    dirs, tdiv = BRIDGE_DIRS, 1.0
    if (gap_dir / "dirs.json").exists():  # aimed views: own direction table, times in 1/tdiv s
        spec = json.loads((gap_dir / "dirs.json").read_text())
        dirs, tdiv = [tuple(d) for d in spec["dirs"]], float(spec.get("tdiv", 1))
    best = None
    for m in sorted((gap_dir / "sp").iterdir()):
        if not (m / "images.bin").exists():
            continue
        per: dict = {}
        for name, R, c in read_images(m / "images.bin", cam=None):
            g = re.match(r"([ab])_t(\d+)_v(\d+)", Path(name).stem)
            if not g:
                continue
            yaw, pitch = dirs[int(g.group(3))]
            M = rot_y(np.radians(yaw)) @ rot_x(np.radians(pitch))  # equirect_from_view
            per.setdefault((g.group(1), float(g.group(2)) / tdiv), []).append((c, R.T @ M.T))
        na = len({k for k in per if k[0] == "a"}); nb = len({k for k in per if k[0] == "b"})
        if na and nb and (best is None or min(na, nb) > best[0]):
            best = (min(na, nb), m, per)
    if best is None:
        return None, None
    per = best[2]
    return best[1], {k: (np.mean([c for c, _ in v], 0), mean_rot([W for _, W in v])) for k, v in per.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--model", default="0")
    ap.add_argument("--insv", type=Path, required=True)
    ap.add_argument("--match", type=Path)
    ap.add_argument("--bridge", action="append", default=[], help="vidA=vidB:<gap dir with sp/<k> models>")
    ap.add_argument("--window", type=float, default=60.0)
    ap.add_argument("--link-steps", type=float, default=3.0)
    ap.add_argument("--break-steps", type=float, default=20.0)
    ap.add_argument("--break-deg", type=float, default=5.0,
                    help="in-clip break also where the camera frame turns more than this between consecutive frames "
                         "(exports are heading-locked: a jump means the mapper bent the model at a weak joint); 0 = off")
    ap.add_argument("--out", default="pieces")
    ap.add_argument("--scale-mode", choices=["window", "global", "none"], default="window",
                    help="ablation: per-window IMU scale (default), one median scale, or none (model units)")
    ap.add_argument("--scale-value", type=float, help="ablation: this one scale (m/unit) for every frame")
    ap.add_argument("--scale-per-piece", action="store_true",
                    help="fit the IMU scale windows separately in each piece of a clip (no window across a break)")
    ap.add_argument("--no-inclip-join", action="store_true",
                    help="ablation: in-clip breaks get only the weak 'same place' link (no heading-lock join)")
    ap.add_argument("--plain-cg", action="store_true", help="ablation: CG without the Jacobi preconditioner")
    ap.add_argument("--x0", choices=["clip", "zero"], default="clip", help="ablation: CG start")
    ap.add_argument("--orb", action="append", default=[],
                    help="vid=<ORB-SLAM3 EuRoC trajectory of that clip's recording>: per-piece scale and in-clip gap "
                         "offsets from it (papers/ablation_scripts/orbslam_baseline.py)")
    ap.add_argument("--orb-min-secs", type=float, default=1.5)
    ap.add_argument("--orb-all-pieces", action="store_true", help="ORB scale also for pieces longer than --window")
    ap.add_argument("--no-points", action="store_true", help="trail and frames only, no point cloud (faster)")
    a = ap.parse_args(argv)
    work = a.work
    match_list = json.loads((a.match or work / "insv_match.json").read_text(encoding="utf-8"))
    match = {video_id_from_path(Path(m["mp4"])): m for m in match_list}
    for m in match.values():
        if isinstance(m.get("insv"), str):
            m["insv"] = [m["insv"]]
    frames = model_frames(work, a.model)
    vids = sorted(frames)
    rep: dict = {"clips": {}, "dropped_frames": {}, "breaks": [], "bridges": {}, "args": {k: str(v) for k, v in vars(a).items()}}

    # --- frames, off-route runs dropped (as imu_warp)
    st = [np.linalg.norm(np.diff(np.array([frames[v][k][0] for k in sorted(frames[v])]), axis=0), axis=1) for v in vids]
    step = float(np.median(np.concatenate(st)))
    keys, C, W, T, clip_of = [], [], [], [], []
    fps_of = {}
    for ci, vid in enumerate(vids):
        fr, dropped = drop_detours(frames[vid], step)
        if dropped:
            rep["dropped_frames"][vid] = dropped
        fps = json.loads((work / "manifests" / f"{vid}.json").read_text(encoding="utf-8"))["info"]["fps"]
        fps_of[vid] = fps
        off = match.get(vid, {}).get("offset_frames", 0)
        for k in sorted(fr):
            keys.append((vid, k)); C.append(fr[k][0]); W.append(fr[k][1]); T.append((k + off) / fps); clip_of.append(ci)
    C, W, T, clip_of = np.array(C), np.array(W), np.array(T), np.array(clip_of)
    n = len(C)
    key_to_idx = {k: i for i, k in enumerate(keys)}

    # --- consecutive edges (clips chained in name order), breaks, pieces
    ei, ej = [], []
    for ci in range(len(vids)):
        idx = np.flatnonzero(clip_of == ci)
        ei += list(idx[:-1]); ej += list(idx[1:])
        if ci + 1 < len(vids):
            ei.append(idx[-1]); ej.append(np.flatnonzero(clip_of == ci + 1)[0])
    ei, ej = np.array(ei), np.array(ej)
    steps = np.linalg.norm(C[ej] - C[ei], axis=1)
    med = np.median(steps)
    brk = steps > a.break_steps * med
    # hidden breaks: the positions stay connected but the model is bent (rotation jump between consecutive frames)
    turn = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", W[ei], W[ej]) - 1) / 2, -1, 1)))
    rot_brk = (clip_of[ei] == clip_of[ej]) & (turn > a.break_deg) & ~brk if a.break_deg > 0 else np.zeros_like(brk)
    brk = brk | rot_brk
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i, j in zip(ei[~brk], ej[~brk]):
        parent[find(i)] = find(j)
    piece = np.array([find(i) for i in range(n)])

    def side_frames(idx, before: bool, secs=1.0):
        """Indices of the same piece within `secs` before (or after) frame idx, including idx."""
        same = np.flatnonzero((piece == piece[idx]) & (clip_of == clip_of[idx]))
        dt = T[same] - T[idx]
        return same[(dt <= 0) & (dt >= -secs)] if before else same[(dt >= 0) & (dt <= secs)]

    # --- piece rotations: relations G_q = G_p @ Q
    rel = {}  # (p, q) -> Q, with extra translation edges collected later
    extra = []  # (i, j, d_function, weight, label)
    bridges = {}
    for spec in a.bridge:
        pair, gdir = spec.split(":", 1)
        va, vb = pair.split("=")
        bridges[(va, vb)] = Path(gdir)
    for e in np.flatnonzero(brk):
        i, j = ei[e], ej[e]
        same_clip = clip_of[i] == clip_of[j]
        info = {"from": f"{keys[i][0]} frame {keys[i][1]}", "to": f"{keys[j][0]} frame {keys[j][1]}",
                "seconds": round(float(T[j] - T[i]), 2) if same_clip else None,
                "model_gap_steps": round(float(steps[e] / med))}
        if rot_brk[e]:
            info["turn_deg"] = round(float(turn[e]), 1)
        if same_clip and not a.no_inclip_join:
            A, B = side_frames(i, True), side_frames(j, False)
            Q = mean_rot(W[A]) @ mean_rot(W[B]).T            # world_from_eq same on both sides
            rel[(piece[i], piece[j])] = Q
            extra.append(("imu", i, j))
            info["joined_by"] = "heading lock + velocity"
        elif (keys[i][0], keys[j][0]) in bridges:
            mdir, br = bridge_model(bridges[(keys[i][0], keys[j][0])])
            info["bridge_model"] = str(mdir)
            if br is None:
                info["joined_by"] = "weak (bridge model failed)"
                extra.append(("weak", i, j))
            else:
                # main frames near bridge times on each side
                near = lambda vid, sec: min((abs(T[x] - sec), x) for x in np.flatnonzero(clip_of == vids.index(vid)))
                ma = [(near(keys[i][0], s), s) for (sd, s) in br if sd == "a"]
                mb = [(near(keys[j][0], s), s) for (sd, s) in br if sd == "b"]
                ma = [(x, s) for (dt, x), s in ma if dt < 0.3]
                mb = [(x, s) for (dt, x), s in mb if dt < 0.3]
                if not ma or not mb:
                    info["joined_by"] = "weak (no model frames near bridge times)"
                    extra.append(("weak", i, j))
                else:
                    pa = {piece[x] for x, _ in ma}; pb = {piece[x] for x, _ in mb}
                    # use the piece that holds most matched frames on each side
                    PA = max(pa, key=lambda p: sum(piece[x] == p for x, _ in ma))
                    PB = max(pb, key=lambda p: sum(piece[x] == p for x, _ in mb))
                    ma = [(x, s) for x, s in ma if piece[x] == PA]; mb = [(x, s) for x, s in mb if piece[x] == PB]
                    # model_from_bridge rotation per side
                    RA = mean_rot([W[x] @ br[("a", s)][1].T for x, s in ma])
                    RB = mean_rot([W[x] @ br[("b", s)][1].T for x, s in mb])
                    rel[(PA, PB)] = RA @ RB.T
                    bridges[(keys[i][0], keys[j][0])] = (PA, PB, RA, ma, mb, br)
                    extra.append(("bridge", i, j))
                    info["joined_by"] = f"bridge ({len(ma)} + {len(mb)} frames)"
        else:
            extra.append(("weak", i, j))
            info["joined_by"] = "weak (in-clip join off)" if same_clip else "weak (no bridge)"
        rep["breaks"].append(info)

    # BFS over pieces from the first frame's piece; G maps piece model coords -> common model coords
    pieces = sorted(set(piece))
    adj: dict = {p: [] for p in pieces}
    for (p, q), Q in rel.items():
        if p != q:
            adj[p].append((q, Q)); adj[q].append((p, Q.T))
    G, comp = {}, {}
    for root in [piece[0]] + pieces:
        if root in G:
            continue
        G[root] = np.eye(3); comp[root] = root
        todo = [root]
        while todo:
            p = todo.pop()
            for q, Q in adj[p]:
                if q not in G:
                    G[q] = G[p] @ Q; comp[q] = root; todo.append(q)
    # level each component on its own (image up = -y of the equirect frame)
    up_of = (W @ np.array([0.0, -1.0, 0.0]))
    Rfin = {}
    for root in set(comp.values()):
        ps = [p for p in pieces if comp[p] == root]
        ups = np.concatenate([up_of[piece == p] @ G[p].T for p in ps])
        L = rotation_to_z(ups.mean(0))
        for p in ps:
            Rfin[p] = L @ G[p]
    Rf = np.array([Rfin[p] for p in piece])                      # per frame
    Cl = np.einsum("nij,nj->ni", Rf, C)                          # rotated model centres
    spread = np.degrees(np.arccos(np.clip(np.einsum("nij,nj->ni", Rf, up_of)[:, 2], -1, 1)))
    rep["pieces"] = len(pieces)
    rep["components"] = len(set(comp.values()))
    rep["frame_up_spread_deg_median"] = float(np.median(spread))

    # positions for the IMU scale fit: levelled, with the jumps at breaks taken out
    Cfit = Cl.copy()
    for e in np.flatnonzero(brk):
        i, j = ei[e], ej[e]
        if clip_of[i] == clip_of[j]:
            Cfit[j:np.flatnonzero(clip_of == clip_of[i])[-1] + 1] -= Cfit[j] - Cfit[i]
    # --- IMU scale per frame
    S = np.full(n, np.nan)
    for ci, vid in enumerate(vids):
        m = match.get(vid); sel = clip_of == ci
        info = {"frames": int(sel.sum())}
        if m and m.get("insv"):
            t_imu, acc = load_imu([a.insv / p for p in m["insv"]])
            fr = {keys[x][1]: (Cfit[x], np.array([0.0, 0.0, 1.0])) for x in np.flatnonzero(sel)}
            ws = window_scales(fr, fps_of[vid], m["offset_frames"], t_imu, acc, a.window, a.window / 2)
            if len(ws) == 0:
                r = fit_clip(fr, fps_of[vid], m["offset_frames"], t_imu, acc, lags=[0.0])
                if r and r["corr"] >= 0.7:
                    ws = np.array([[T[sel].mean(), r["scale_m_per_unit"], r["corr"]]])
            if len(ws):
                S[sel] = np.interp(T[sel], ws[:, 0], ws[:, 1])
                info["windows"] = [[round(x, 1), round(y, 3), round(z, 2)] for x, y, z in ws]
            if a.scale_per_piece:
                # the mapper's scale can jump at a break, so a window must not straddle one: refit each
                # in-clip segment (run of one piece) on its own; too short or poor fit -> keep the clip value
                idx = np.flatnonzero(sel)
                cuts = np.flatnonzero(np.diff(piece[idx]) != 0) + 1
                segs = []
                for sg in np.split(idx, cuts):
                    sf = {keys[x][1]: (Cfit[x], np.array([0.0, 0.0, 1.0])) for x in sg}
                    wsg = window_scales(sf, fps_of[vid], m["offset_frames"], t_imu, acc, a.window, a.window / 2) \
                        if len(sg) >= 40 else np.zeros((0, 3))
                    if len(wsg) == 0 and len(sg) >= 40:
                        r = fit_clip(sf, fps_of[vid], m["offset_frames"], t_imu, acc, lags=[0.0])
                        if r and r["corr"] >= 0.7 and r["scale_m_per_unit"] > 0:
                            wsg = np.array([[T[sg].mean(), r["scale_m_per_unit"], r["corr"]]])
                    if len(wsg):
                        S[sg] = np.interp(T[sg], wsg[:, 0], wsg[:, 1])
                    segs.append({"frames": int(len(sg)), "piece": int(piece[sg[0]]), "fitted": bool(len(wsg)),
                                 "scale_median": round(float(np.nanmedian(S[sg])), 3) if np.any(~np.isnan(S[sg])) else None})
                info["segments"] = segs
        rep["clips"][vid] = info
    S[np.isnan(S)] = np.nanmedian(S)
    S = apply_scale_mode(S, a.scale_mode, a.scale_value)

    # --- ORB-SLAM3 tracks: per-piece metric scale, rotation into the common frame for gap offsets
    orb = {}
    for spec in a.orb:
        vid, path = spec.split("=", 1)
        if vid not in vids:
            continue
        Tr = np.loadtxt(path, ndmin=2)
        ot, oP = (Tr[:, 0] - 1e15) / 1e9, Tr[:, 1:4]
        ci = vids.index(vid)
        idx = np.flatnonzero(clip_of == ci)
        cover = (T[idx] >= ot.min()) & (T[idx] <= ot.max())
        Q = np.full((len(idx), 3), np.nan)
        Q[cover] = np.stack([np.interp(T[idx][cover], ot, oP[:, k]) for k in range(3)], 1)
        segs = []
        cuts = np.flatnonzero(np.diff(piece[idx]) != 0) + 1
        for sg, qg in zip(np.split(idx, cuts), np.split(Q, cuts)):
            ok = ~np.isnan(qg[:, 0])
            if ok.sum() < 2 or np.ptp(T[sg][ok]) < a.orb_min_secs:
                segs.append({"frames": int(len(sg)), "piece": int(piece[sg[0]]), "orb_scale": None}); continue
            A_, B_ = Cl[sg][ok], qg[ok]
            a0, b0 = A_ - A_.mean(0), B_ - B_.mean(0)
            k = float(np.sqrt((b0 ** 2).sum() / max((a0 ** 2).sum(), 1e-12)))   # metres per model unit
            old = float(np.median(S[sg]))
            used = a.orb_all_pieces or np.ptp(T[sg]) < a.window   # long pieces keep the drift-following IMU windows
            if used:
                S[sg] = k
            segs.append({"frames": int(len(sg)), "piece": int(piece[sg[0]]), "seconds": round(float(np.ptp(T[sg])), 1),
                         "imu_window_scale": round(old, 3), "orb_scale": round(k, 3), "orb_scale_used": bool(used)})
        # common_from_orb rotation: Kabsch on the whole clip, each piece centred on its own
        Ys, Qs = [], []
        for sg, qg in zip(np.split(idx, cuts), np.split(Q, cuts)):
            ok = ~np.isnan(qg[:, 0])
            if ok.sum() >= 3:
                Y = S[sg][ok, None] * Cl[sg][ok]
                Ys.append(Y - Y.mean(0)); Qs.append(qg[ok] - qg[ok].mean(0))
        H = np.concatenate(Qs).T @ np.concatenate(Ys)
        U, _, Vt = np.linalg.svd(H)
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        Rco = Vt.T @ D @ U.T
        orb[vid] = (ot, oP, Rco)
        rep["clips"][vid]["orb_segments"] = segs

    # --- edges with metric offsets
    E_i, E_j, E_d, E_w = [], [], [], []
    for e in np.flatnonzero(~brk):
        i, j = ei[e], ej[e]
        E_i.append(i); E_j.append(j); E_d.append((S[i] + S[j]) / 2 * (Cl[j] - Cl[i])); E_w.append(1.0)

    def vel(idx, before):
        sf = side_frames(idx, before)
        if len(sf) < 2:
            return np.zeros(3)
        a_, b_ = (sf[0], idx) if before else (idx, sf[-1])
        if T[b_] - T[a_] < 0.2:
            return np.zeros(3)
        return S[idx] * (Cl[b_] - Cl[a_]) / (T[b_] - T[a_])

    for kind, i, j in extra:
        if kind == "imu":
            d = (vel(i, True) + vel(j, False)) / 2 * (T[j] - T[i])
            ov = orb.get(keys[i][0])
            if ov is not None and ov[0].min() <= T[i] and T[j] <= ov[0].max():
                ot, oP, Rco = ov
                q = lambda tt: np.array([np.interp(tt, ot, oP[:, k]) for k in range(3)])
                d_orb = Rco @ (q(T[j]) - q(T[i]))
                for b in rep["breaks"]:
                    if b["from"] == f"{keys[i][0]} frame {keys[i][1]}":
                        b["joined_by"] = "ORB-SLAM3 track"
                        b["offset_velocity_m"] = [round(float(x), 2) for x in d]
                        b["offset_orb_m"] = [round(float(x), 2) for x in d_orb]
                d = d_orb
            E_i.append(i); E_j.append(j); E_d.append(d); E_w.append(1.0)
        elif kind == "weak":
            E_i.append(i); E_j.append(j); E_d.append(np.zeros(3)); E_w.append(0.01)
        else:
            PA, PB, RA, ma, mb, br = bridges[(keys[i][0], keys[j][0])]
            # bridge scale (m per bridge unit) from distances between frames of the same side
            ratios = []
            for side, mm in (("a", ma), ("b", mb)):
                for u in range(len(mm)):
                    for v in range(u + 1, len(mm)):
                        x, s1 = mm[u]; y, s2 = mm[v]
                        db = np.linalg.norm(br[(side, s1)][0] - br[(side, s2)][0])
                        dm = (S[x] + S[y]) / 2 * np.linalg.norm(C[x] - C[y])
                        if db > 1e-6 and dm > 0.2:
                            ratios.append(dm / db)
            sb = float(np.median(ratios)) if ratios else float("nan")
            Rc = Rfin[PA] @ RA                                      # common_from_bridge
            n_pairs = len(ma) * len(mb)
            for x, s1 in ma:
                for y, s2 in mb:
                    d = sb * Rc @ (br[("b", s2)][0] - br[("a", s1)][0])
                    E_i.append(x); E_j.append(y); E_d.append(d); E_w.append(5.0 / n_pairs)
            rep["bridges"][f"{keys[i][0]}->{keys[j][0]}"] = {"scale_m_per_bridge_unit": sb, "pairs_for_scale": len(ratios),
                                                            "frames_a": len(ma), "frames_b": len(mb)}
    # cross links: frames of different clips near each other, inside the same piece only
    radius = a.link_steps * med
    nx = 0
    for s0 in range(0, n, 500):
        dd = np.linalg.norm(C[s0:s0 + 500, None, :] - C[None, :, :], axis=2)
        dd[clip_of[s0:s0 + 500, None] == clip_of[None, :]] = np.inf
        dd[piece[s0:s0 + 500, None] != piece[None, :]] = np.inf
        ii, jj = np.nonzero(dd < radius)
        ii += s0
        keep = ii < jj
        for i, j in zip(ii[keep], jj[keep]):
            E_i.append(i); E_j.append(j); E_d.append((S[i] + S[j]) / 2 * (Cl[j] - Cl[i])); E_w.append(1.0)
            nx += 1
    E_i, E_j, E_d, E_w = np.array(E_i), np.array(E_j), np.array(E_d), np.array(E_w)
    rhs = np.zeros((n, 3))
    np.add.at(rhs, E_j, E_w[:, None] * E_d)
    np.subtract.at(rhs, E_i, E_w[:, None] * E_d)
    # start: integrate consecutive offsets along the clip order
    seq = {(int(i), int(j)): d for i, j, d, w in zip(E_i, E_j, E_d, E_w) if w >= 1.0}
    x0 = np.zeros((n, 3))
    for u in range(1, n):
        x0[u] = x0[u - 1] + seq.get((u - 1, u), 0)
    if a.x0 == "zero":
        x0 = np.zeros_like(x0)
    cg = {}
    Cm = cg_solve(n, E_i, E_j, E_w, rhs, 0, x0=x0, precond=not a.plain_cg, info=cg)
    rep["cg"] = cg
    Cm -= Cm[0]
    resid = np.linalg.norm(Cm[E_j] - Cm[E_i] - E_d, axis=1)

    # --- points
    sp = work / "sparse" / a.model
    img_fr = image_frame_index(sp / "images.bin", key_to_idx)
    out = work / "exports" / f"metric_{a.model}"
    P = np.zeros((0, 3))
    if not a.no_points:
        xyz, rgb, f = dominant_frames(sp / "points3D.bin", img_fr)
        P = Cm[f] + S[f, None] * (np.einsum("nij,nj->ni", Rf[f], xyz) - Cl[f])
        write_ply(out / f"{a.out}.ply", P, rgb)
    write_ply(out / f"{a.out}_trail.ply", Cm, np.array([PALETTE[c % len(PALETTE)] for c in clip_of], np.uint8))
    np.savez(out / f"{a.out}_frames.npz", vid=np.array([k[0] for k in keys]), frame=np.array([k[1] for k in keys]),
             t=T, xyz=Cm, scale=S, clip=clip_of, model_xyz=Cl, rot=Rf, piece=piece)
    seg = np.linalg.norm(np.diff(Cm, axis=0), axis=1)
    seg[np.diff(clip_of) != 0] = 0
    rep.update(points=int(len(P)), frames=n, cross_links=nx, scale_min=float(S.min()),
               scale_median=float(np.median(S)), scale_max=float(S.max()), trail_length_m=float(seg.sum()),
               extent_m=[float(x) for x in np.ptp(Cm, 0)],
               edge_residual_m_median=float(np.median(resid)), edge_residual_m_p99=float(np.percentile(resid, 99)))
    (work / "reports").mkdir(exist_ok=True)
    (work / "reports" / f"piece_warp_{a.out}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"{n} frames in {rep['pieces']} pieces / {rep['components']} components, up spread "
          f"{rep['frame_up_spread_deg_median']:.2f} deg, trail {rep['trail_length_m']:.0f} m, extent "
          f"{[round(x) for x in rep['extent_m']]} m, residual median {rep['edge_residual_m_median']:.3f} m")
    for b in rep["breaks"]:
        print(f"  {b['from']} -> {b['to']}: {b['joined_by']}")
    for k, v in rep["bridges"].items():
        print(f"  bridge {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
