"""Export one raw X5 lens + IMU stretch to ORB-SLAM3's EuRoC layout (baseline runs; ORB-SLAM3 is GPLv3 and lives
outside this project in ~/Tools/orbslam3, it is only called as an external program).

    python -m pc360.orbslam_export --insv <file.insv> --calib data/work/calib/insv_calib_raw.json
        --start 20 --dur 60 [--width 960] [--track 1] [--time-offset -0.018] [--no-clahe]
        --out data/work/orbslam/<name>
-> <out>/mav0/cam0/data/<ns>.png, <out>/times.txt, <out>/mav0/imu0/data.csv (EuRoC: ns, w [rad/s], a [m/s^2]),
   <out>/x5_kb8.yaml (KannalaBrandt8 from the factory lens model, IMU.T_b_c1 from pc360.calib_gyro).

Time base: frame k of the stream has video time t = start + k / fps; IMU samples get t = t_gyro - time_offset
(gyro time = video time + offset, see docs/x5_calibration.md). Timestamps are written as ns + 1e15 (no negatives).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "TBB")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from .calib_gyro import FFMPEG  # noqa: E402

FPS = 30000 / 1001
BASE_NS = 10 ** 15
# measured 2026-12-19 (docs/x5_calibration.md): lens 0 (x right, y down, z lens axis) <- normalized_imu frame
R_LENS_FROM_IMU = np.array([[0.00319, 0.99995, 0.00952],
                            [-0.99984, 0.00302, 0.01787],
                            [0.01784, -0.00958, 0.99980]])
KB8 = dict(f=1034.1, k=[0.01874, 0.02401, -0.00928, 0.00053])  # fit at 3840 px, 0-100 deg


def ortho(R):
    U, _, Vt = np.linalg.svd(R)
    return U @ Vt


def settings_yaml(width: int, cx: float, cy: float, nfeat: int) -> str:
    s = width / 3840.0
    Rbc = ortho(R_LENS_FROM_IMU).T
    T = np.eye(4); T[:3, :3] = Rbc
    data = ", ".join(f"{v:.8f}" for v in T.ravel())
    return f"""%YAML:1.0
File.version: "1.0"
# Insta360 X5 lens 0, factory model refitted as KannalaBrandt8 (docs/x5_calibration.md), scaled to {width} px
Camera.type: "KannalaBrandt8"
Camera1.fx: {KB8['f'] * s:.4f}
Camera1.fy: {KB8['f'] * s:.4f}
Camera1.cx: {cx * s:.4f}
Camera1.cy: {cy * s:.4f}
Camera1.k1: {KB8['k'][0]}
Camera1.k2: {KB8['k'][1]}
Camera1.k3: {KB8['k'][2]}
Camera1.k4: {KB8['k'][3]}
Camera.width: {width}
Camera.height: {width}
Camera.fps: 30
Camera.RGB: 0
# body (IMU, telemetry-parser normalized_imu axes) <- camera; translation unknown (a few cm), set to 0
IMU.T_b_c1: !!opencv-matrix
   rows: 4
   cols: 4
   dt: f
   data: [{data}]
# white noise from docs/x5_calibration.md (about 2x the measured values); random walks: EuRoC values
IMU.NoiseGyro: 0.0002
IMU.NoiseAcc: 0.002
IMU.GyroWalk: 0.000019
IMU.AccWalk: 0.003
IMU.Frequency: 1000.0
ORBextractor.nFeatures: {nfeat}
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -3.5
Viewer.ViewpointF: 500.0
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--insv", type=Path, required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--track", type=int, default=1)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--dur", type=float, default=60)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--time-offset", type=float, default=None,
                    help="gyro - video time (s); default: measure with pc360.calib_gyro first")
    ap.add_argument("--nfeatures", type=int, default=2000)
    ap.add_argument("--no-clahe", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.time_offset is None:
        raise SystemExit("--time-offset is required (measure it per recording with pc360.calib_gyro)")

    cal = next(iter(json.loads(a.calib.read_text()).values()))
    K = np.array(cal["lens"]["Data"]["fisheye_params"]["camera_matrix"], float)
    img_dir = a.out / "mav0" / "cam0" / "data"
    img_dir.mkdir(parents=True, exist_ok=True)
    (a.out / "mav0" / "imu0").mkdir(parents=True, exist_ok=True)

    W = a.width
    cmd = [str(FFMPEG), "-v", "error", "-ss", f"{a.start}", "-i", str(a.insv), "-map", f"0:v:{a.track}", "-t", f"{a.dur}",
           "-vf", f"scale={W}:{W},format=gray", "-f", "rawvideo", "-"]
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    times, k = [], 0
    while True:
        buf = pr.stdout.read(W * W)
        if len(buf) < W * W:
            break
        img = np.frombuffer(buf, np.uint8).reshape(W, W)
        if not a.no_clahe:
            img = clahe.apply(img)
        ns = BASE_NS + int(round((a.start + k / FPS) * 1e9))
        cv2.imwrite(str(img_dir / f"{ns}.png"), img)
        times.append(ns)
        k += 1
    pr.wait()
    (a.out / "times.txt").write_text("\n".join(str(t) for t in times) + "\n")

    import telemetry_parser
    imu = telemetry_parser.Parser(str(a.insv)).normalized_imu()
    tg = np.array([d["timestamp_ms"] for d in imu]) / 1000.0 - a.time_offset
    g = np.radians(np.array([d["gyro"] for d in imu], float))
    acc = np.array([d["accl"] for d in imu], float)
    sel = (tg >= a.start - 1.0) & (tg <= a.start + a.dur + 1.0)
    with open(a.out / "mav0" / "imu0" / "data.csv", "w") as f:
        f.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
                "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
        for t, w, ac in zip(tg[sel], g[sel], acc[sel]):
            f.write(f"{BASE_NS + int(round(t * 1e9))},{w[0]:.6f},{w[1]:.6f},{w[2]:.6f},{ac[0]:.5f},{ac[1]:.5f},{ac[2]:.5f}\n")
    (a.out / "x5_kb8.yaml").write_text(settings_yaml(W, K[0, 2], K[1, 2], a.nfeatures))
    (a.out / "export.json").write_text(json.dumps({"insv": a.insv.name, "start": a.start, "dur": a.dur, "width": W,
                                                   "frames": len(times), "imu_samples": int(sel.sum()),
                                                   "time_offset": a.time_offset, "base_ns": BASE_NS}, indent=1))
    print(f"[orbslam_export] {len(times)} frames, {int(sel.sum())} IMU samples -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
