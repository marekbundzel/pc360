"""Check the X5's IMU against the camera: gyro rates vs. visual rotation of one raw fisheye lens.

Reads one lens track of an original .insv (rig camera 0 = video track 1), tracks features from frame to
frame (KLT), unprojects them with the factory lens model (unified sphere + radial/tangential distortion,
Lens.Data), and estimates each frame-to-frame rotation from the essential matrix. The angular velocities
are compared with the gyro (telemetry-parser normalized_imu, deg/s, time relative to the first frame):
  1. time offset: cross-correlation of |w| (independent of the axes), refined to 1 ms;
  2. rotation lens <- IMU: robust Kabsch fit of the paired angular-velocity vectors (sign checked);
  3. residuals and the gyro scale (ratio of |w|).
Also gyro/accelerometer noise from the stillest stretch of the recording (moving std over 1 s).

    python -m pc360.calib_gyro --insv <file.insv> --calib data/work/calib/insv_calib_raw.json
        --start 20 --dur 60 [--track 1] [--width 960] --out data/work/calib/gyro_<id>
-> <out>.json (+ <out>_rates.npz with both rate series)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "TBB")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

# ffmpeg of the running env (conda puts it in Library/bin on Windows), else the one on PATH
FFMPEG = Path(sys.prefix) / "Library" / "bin" / "ffmpeg.exe"
if not FFMPEG.exists():
    FFMPEG = Path(shutil.which("ffmpeg") or "ffmpeg")


# --------------------------------------------------------------------------------------- lens model
def unproject(u, v, K, k, iters=20):
    """Pixels -> unit rays (x right, y down, z along the lens axis) for the insta360 model."""
    k1, k2, k3, p1, p2, xi = k
    xd = (u - K[0, 2]) / K[0, 0]; yd = (v - K[1, 2]) / K[1, 1]
    x, y = xd.copy(), yd.copy()
    for _ in range(iters):
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = 2 * p2 * x * y + p1 * (r2 + 2 * y * y)
        x = (xd - dx) / rad; y = (yd - dy) / rad
    r2 = x * x + y * y
    f = (xi + np.sqrt(np.maximum(1 + (1 - xi * xi) * r2, 0))) / (r2 + 1)
    X = np.stack([f * x, f * y, f - xi], -1)
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def rotvec(R):
    return cv2.Rodrigues(R)[0].ravel()


# --------------------------------------------------------------------------------------- visual
def visual_rates(insv, track, start, dur, width, K, k, max_deg=70.0):
    fps = 30000 / 1001
    cmd = [str(FFMPEG), "-v", "error", "-ss", f"{start}", "-i", str(insv), "-map", f"0:v:{track}", "-t", f"{dur}",
           "-vf", f"scale={width}:{width},format=gray", "-f", "rawvideo", "-"]
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    s = width / 3840.0
    Ks = K.copy(); Ks[:2] *= s
    yy, xx = np.mgrid[0:width, 0:width]
    ray = unproject(xx.astype(float) + 0.5, yy.astype(float) + 0.5, Ks, k)
    mask = (np.degrees(np.arccos(np.clip(ray[..., 2], -1, 1))) < max_deg).astype(np.uint8) * 255
    prev, i, out = None, 0, []
    clahe = cv2.createCLAHE(2.0, (8, 8))
    while True:
        buf = pr.stdout.read(width * width)
        if len(buf) < width * width:
            break
        img = clahe.apply(np.frombuffer(buf, np.uint8).reshape(width, width))
        if prev is not None:
            p0 = cv2.goodFeaturesToTrack(prev, 800, 0.01, width / 60, mask=mask)
            if p0 is not None and len(p0) >= 30:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, img, p0, None, winSize=(21, 21), maxLevel=3)
                pb, st2, _ = cv2.calcOpticalFlowPyrLK(img, prev, p1, None, winSize=(21, 21), maxLevel=3)
                ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((pb - p0).reshape(-1, 2), axis=1) < 0.5)
                a, b = p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]
                ra = unproject(a[:, 0], a[:, 1], Ks, k); rb = unproject(b[:, 0], b[:, 1], Ks, k)
                fr = (ra[:, 2] > 0.3) & (rb[:, 2] > 0.3)
                if fr.sum() >= 30:
                    na = ra[fr, :2] / ra[fr, 2:]; nb = rb[fr, :2] / rb[fr, 2:]
                    try:
                        E, inl = cv2.findEssentialMat(na, nb, np.eye(3), cv2.RANSAC, 0.999, 1.0 / Ks[0, 0])
                    except cv2.error:
                        E = None
                    if E is not None and E.shape == (3, 3):
                        n, R, t, _ = cv2.recoverPose(E, na, nb, np.eye(3), mask=inl)
                        # points: X_b = R X_a + t  ->  camera turned by R^T; rate in camera frame
                        w = -rotvec(R) * fps
                        out.append((start + (i - 0.5) / fps, *np.degrees(w), int(n)))
        prev = img
        i += 1
    pr.wait()
    return np.array(out)


# --------------------------------------------------------------------------------------- fitting
def kabsch(A, B, w=None):
    """R minimising sum w |R A - B|^2 (rows are vectors)."""
    w = np.ones(len(A)) if w is None else w
    H = (A * w[:, None]).T @ B
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    return Vt.T @ D @ U.T


def robust_rot(A, B, iters=6):
    w = np.ones(len(A))
    for _ in range(iters):
        R = kabsch(A, B, w)
        r = np.linalg.norm(A @ R.T - B, axis=1)
        c = 3 * np.median(r) + 1e-9
        w = np.clip(1 - (r / c) ** 2, 0, None) ** 2
    return R, r


def gyro_at(tg, g, t):
    return np.stack([np.interp(t, tg, g[:, j]) for j in range(3)], 1)


def gyro_window_mean(tg, g, t0, t1):
    """Mean gyro rate over [t0, t1] per interval (the frame-to-frame visual rate is an average)."""
    c = np.r_[np.zeros((1, 3)), np.cumsum((g[1:] + g[:-1]) / 2 * np.diff(tg)[:, None], 0)]
    I = lambda t: np.stack([np.interp(t, tg, c[:, j]) for j in range(3)], 1)  # noqa: E731
    return (I(t1) - I(t0)) / (t1 - t0)[:, None]


def ypr(R):
    """yaw (z), pitch (y), roll (x) in degrees, R = Rz Ry Rx."""
    return [float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), float(np.degrees(-np.arcsin(np.clip(R[2, 0], -1, 1)))),
            float(np.degrees(np.arctan2(R[2, 1], R[2, 2])))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--insv", type=Path, required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--track", type=int, default=1, help="video track (1 = rig camera 0)")
    ap.add_argument("--start", type=float, default=20)
    ap.add_argument("--dur", type=float, default=60)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    cal = next(iter(json.loads(a.calib.read_text()).values()))
    fp = cal["lens"]["Data"]["fisheye_params"]
    K = np.array(fp["camera_matrix"], float); k = fp["distortion_coeffs"]

    import telemetry_parser
    imu = telemetry_parser.Parser(str(a.insv)).normalized_imu()
    tg = np.array([d["timestamp_ms"] for d in imu]) / 1000.0
    g = np.array([d["gyro"] for d in imu], float)
    acc = np.array([d["accl"] for d in imu], float)

    vis = visual_rates(a.insv, a.track, a.start, a.dur, a.width, K, k)
    tv, wv, ninl = vis[:, 0], vis[:, 1:4], vis[:, 4]
    good = ninl >= 40
    tv, wv = tv[good], wv[good]
    dt = 1001 / 30000

    # 1. time offset from |w| (axes-free), coarse 5 ms then fine 1 ms
    def corr(off):
        gm = gyro_window_mean(tg, g, tv - dt / 2 + off, tv + dt / 2 + off)
        x, y = np.linalg.norm(gm, axis=1), np.linalg.norm(wv, axis=1)
        return np.corrcoef(x, y)[0, 1]
    offs = np.arange(-0.3, 0.3001, 0.005)
    c = [corr(o) for o in offs]
    o0 = offs[int(np.argmax(c))]
    fine = np.arange(o0 - 0.006, o0 + 0.0061, 0.001)
    cf = [corr(o) for o in fine]
    off = float(fine[int(np.argmax(cf))])

    # 2. rotation lens <- IMU (+ sign check)
    gm = gyro_window_mean(tg, g, tv - dt / 2 + off, tv + dt / 2 + off)
    res = {}
    for sign in (1, -1):
        R, r = robust_rot(gm, sign * wv)
        res[sign] = (R, r, float(np.median(r)))
    sign = min(res, key=lambda s: res[s][2])
    R, r, _ = res[sign]
    pred = gm @ R.T
    scale = float(np.sum(np.linalg.norm(sign * wv, axis=1)) / np.sum(np.linalg.norm(pred, axis=1)))
    big = np.linalg.norm(pred, axis=1) > 10
    ang_err = np.degrees(np.arccos(np.clip(np.sum(pred[big] * sign * wv[big], 1) /
                                           (np.linalg.norm(pred[big], axis=1) * np.linalg.norm(wv[big], axis=1)), -1, 1)))

    # 3. noise from the stillest 1 s windows (moving std of gyro / accel)
    win = int(round(1.0 / np.median(np.diff(tg))))
    nw = len(g) // win
    gs = g[:nw * win].reshape(nw, win, 3); as_ = acc[:nw * win].reshape(nw, win, 3)
    act = np.linalg.norm(gs.std(1), axis=1)
    still = np.argsort(act)[:max(3, nw // 50)]
    rate = 1.0 / np.median(np.diff(tg))
    # white noise per sample from first differences (motion is smooth at 1 kHz): std(diff)/sqrt(2)
    gyro_std = np.diff(gs[still], axis=1).std(1).mean(0) / np.sqrt(2)   # deg/s per sample
    acc_std = np.diff(as_[still], axis=1).std(1).mean(0) / np.sqrt(2)   # m/s^2 per sample
    gyro_std_all = np.diff(g, axis=0).std(0) / np.sqrt(2)
    rep = {
        "insv": a.insv.name, "track": a.track, "window_s": [a.start, a.start + a.dur],
        "visual_pairs": int(len(tv)), "median_inliers": float(np.median(ninl[good])),
        "time_offset_s": off, "time_offset_note": "gyro time = video time + offset (normalized_imu clock)",
        "corr_abs_rate": float(max(cf)), "corr_curve": {f"{o:.3f}": round(float(v), 3) for o, v in zip(offs, c)},
        "sign": sign, "R_lens_from_imu": R.tolist(), "R_lens_from_imu_ypr_deg": ypr(R),
        "fit_residual_deg_s_median": float(np.median(r)), "fit_residual_deg_s_p90": float(np.percentile(r, 90)),
        "axis_angle_error_deg_median_over_10dps": float(np.median(ang_err)),
        "visual_over_gyro_rate": scale,
        "imu_rate_hz": float(rate),
        "still_windows": int(len(still)), "still_window_gyro_activity_deg_s": float(act[still].max()),
        "noise_method": "std of first differences / sqrt(2), in the 2% least active 1 s windows",
        "gyro_noise_std_deg_s": gyro_std.tolist(), "gyro_noise_std_deg_s_whole_clip": gyro_std_all.tolist(),
        "gyro_noise_density_rad_s_sqrtHz": (np.radians(gyro_std) / np.sqrt(rate / 2)).tolist(),
        "acc_noise_std_m_s2": acc_std.tolist(),
        "acc_noise_density_m_s2_sqrtHz": (acc_std / np.sqrt(rate / 2)).tolist(),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(rep, indent=1))
    np.savez(a.out + "_rates.npz", t=tv, visual=wv, gyro_in_lens=pred * sign)
    print(json.dumps({k_: v for k_, v in rep.items() if k_ != "corr_curve"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
