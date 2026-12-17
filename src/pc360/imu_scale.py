"""Metric scale of a sparse model from the camera's own accelerometer (Insta360 .insv IMU).

Idea: for three consecutive kept frames t0 < t1 < t2 of one clip, the change of mean vertical
velocity in the model,
    dv = (z2 - z1) / (t2 - t1) - (z1 - z0) / (t1 - t0)      (model units / s)
equals the integral of the true vertical acceleration with a tent kernel k(t) that rises 0->1 on
[t0, t1] and falls 1->0 on [t1, t2]. The IMU samples at ~1 kHz, so that integral is computed
exactly from the data, whatever the frame spacing (no aliasing at 2 fps).
Vertical linear acceleration ~= |a| - g (orientation free; error ~ a_horiz^2 / 2g, mostly bias).
Then   scale * dv = I - bias * (t2 - t0) / 2   is solved by robust least squares per clip;
scale = metres per model unit. A time lag between video and IMU is searched as well.

z comes from the model: the up direction is the mean of the frames' image-up vectors (Studio
exports are horizon-levelled, so image up = gravity up).

Usage:
    python -m pc360.imu_scale --work data/work/<ws> --model 0 --insv data/clips/INSV
        [--match data/work/cave/insv_match.json]
Writes reports/imu_scale.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import struct
import sys
from pathlib import Path

import numpy as np

from .preprocess import video_id_from_path as make_video_id


def qrot(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def read_frames(images_bin: Path):
    """Return {video_id: {frame: (centre, image_up)}} using one view per frame (cam0 preferred)."""
    out = collections.defaultdict(dict)
    with open(images_bin, "rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            _, qw, qx, qy, qz, tx, ty, tz, _ = struct.unpack("<I7dI", f.read(64))
            name = bytearray()
            while (c := f.read(1)) != b"\0":
                name += c
            npt, = struct.unpack("<Q", f.read(8))
            f.seek(24 * npt, 1)
            vid, cam, fn = name.decode().split("/")
            fr = int(fn.rsplit("_", 1)[1].split(".")[0])
            if fr in out[vid] and cam != "cam0":
                continue
            R = qrot(qw, qx, qy, qz)
            out[vid][fr] = (-R.T @ np.array([tx, ty, tz]), -R[1] if cam == "cam0" else None)
    return out


def load_imu(paths: list[Path]):
    import telemetry_parser
    ts, acc = [], []
    t_off = 0.0
    for p in paths:
        imu = telemetry_parser.Parser(str(p)).normalized_imu()
        t = np.array([d["timestamp_ms"] for d in imu]) / 1000.0
        a = np.array([d["accl"] for d in imu], float)
        ts.append(t + t_off)
        acc.append(a)
        t_off = ts[-1][-1]
    return np.concatenate(ts), np.concatenate(acc)


def tent_integrals(t_imu, a_vert, triples):
    """Integral of a_vert * tent kernel for each (t0, t1, t2) via cumulative sums."""
    dt = np.gradient(t_imu)
    c0 = np.concatenate([[0], np.cumsum(a_vert * dt)])
    c1 = np.concatenate([[0], np.cumsum(a_vert * t_imu * dt)])

    def seg(lo, hi):  # (sum a dt, sum a t dt) over [lo, hi)
        i, j = np.searchsorted(t_imu, lo), np.searchsorted(t_imu, hi)
        return c0[j] - c0[i], c1[j] - c1[i]

    out = []
    for t0, t1, t2 in triples:
        s0, s1 = seg(t0, t1)
        r0, r1 = seg(t1, t2)
        out.append((s1 - t0 * s0) / (t1 - t0) + (t2 * r0 - r1) / (t2 - t1))
    return np.array(out)


def fit_clip(frames: dict, fps: float, offset_frames: int, t_imu, acc, max_gap=1.6,
             lags=np.arange(-0.5, 0.501, 0.01)):
    ks = sorted(frames)
    ups = np.array([u for _, u in frames.values() if u is not None])
    up = ups.mean(0)
    up /= np.linalg.norm(up)
    t = (np.array(ks) + offset_frames) / fps
    z = np.array([frames[k][0] @ up for k in ks])
    tri, dv = [], []
    for i in range(1, len(ks) - 1):
        t0, t1, t2 = t[i - 1], t[i], t[i + 1]
        if t2 - t0 > 2 * max_gap or t1 - t0 > max_gap or t2 - t1 > max_gap or t1 - t0 < 0.05 or t2 - t1 < 0.05:
            continue
        tri.append((t0, t1, t2))
        dv.append((z[i + 1] - z[i]) / (t2 - t1) - (z[i] - z[i - 1]) / (t1 - t0))
    tri, dv = np.array(tri), np.array(dv)
    if len(tri) < 30:
        return None
    anorm = np.linalg.norm(acc, axis=1)
    a_vert = anorm - np.median(anorm)
    w = (tri[:, 2] - tri[:, 0]) / 2
    best = None
    for lag in lags:
        I = tent_integrals(t_imu, a_vert, tri + lag)
        r = np.corrcoef(dv, I)[0, 1]
        if best is None or r > best[1]:
            best = (lag, r, I)
    lag, r, I = best
    # robust LSQ: s*dv + b*w = I  (Huber via IRLS)
    A = np.stack([dv, w], 1)
    wt = np.ones(len(I))
    for _ in range(20):
        sol = np.linalg.lstsq(A * wt[:, None], I * wt, rcond=None)[0]
        res = I - A @ sol
        mad = 1.4826 * np.median(np.abs(res)) + 1e-12
        u = np.abs(res) / (1.345 * mad)
        wt = np.sqrt(np.where(u <= 1, 1, 1 / u))
    s, b = sol
    # bootstrap spread of s
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(200):
        idx = rng.integers(0, len(I), len(I))
        bs.append(np.linalg.lstsq(A[idx] * wt[idx, None], I[idx] * wt[idx], rcond=None)[0][0])
    return {"scale_m_per_unit": float(s), "scale_std": float(np.std(bs)), "bias": float(b),
            "lag_s": float(round(lag, 3)), "corr": float(r), "n_triples": int(len(tri)),
            "frames": int(len(ks)),
            "up_spread_deg": float(np.median(np.degrees(np.arccos(np.clip(ups @ up, -1, 1)))))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--model", default="0")
    ap.add_argument("--insv", type=Path, required=True)
    ap.add_argument("--match", type=Path, help="insv_match.json (default <work>/insv_match.json)")
    a = ap.parse_args(argv)
    match = json.loads((a.match or a.work / "insv_match.json").read_text(encoding="utf-8"))
    for m in match:  # older match files store one .insv as a string
        if isinstance(m.get("insv"), str):
            m["insv"] = [m["insv"]]
    frames = read_frames(a.work / "sparse" / a.model / "images.bin")
    results = {}
    for m in match:
        vid = make_video_id(Path(m["mp4"]))
        if not m.get("insv") or vid not in frames:
            print(f"skip {m['mp4']} (no original or not in model)")
            continue
        man = json.loads((a.work / "manifests" / f"{vid}.json").read_text(encoding="utf-8"))
        fps = man["info"]["fps"]
        t_imu, acc = load_imu([a.insv / p for p in m["insv"]])
        r = fit_clip(frames[vid], fps, m["offset_frames"], t_imu, acc)
        results[vid] = r
        if r:
            print(f"{vid[:55]:55s} scale {r['scale_m_per_unit']:.4f} +- {r['scale_std']:.4f} m/unit"
                  f"  corr {r['corr']:.2f}  lag {r['lag_s']:+.2f}s  n {r['n_triples']}")
        sys.stdout.flush()
    out = a.work / "reports" / "imu_scale.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
