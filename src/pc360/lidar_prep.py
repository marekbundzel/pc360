"""Thin a lidar LAS/LAZ export into the metric PLY that pc360.lidar_score reads.

    python -m pc360.lidar_prep --in <scan.laz> [<more.laz> ...] --out <work>/lidar/scan_2cm.ply
        [--cell 0.02] [--pdal C:/OSGeo4W/bin/pdal.exe] [--info]

Runs PDAL as an external program (OSGeo4W): readers.las (LAZ through LASzip) -> filters.voxeldownsize
(first point per cell, streamable, so a scan of billions of points does not have to fit in RAM) ->
filters.merge -> writers.ply (binary, X/Y/Z double + RGB when present). Prints the scan's CRS, bounds and
point count first (pdal info --summary) and writes <out>.json with them, so the scorer's initial transform
can be checked: lidar_score --init-georef needs the scan in the georef's CRS (UTM); a scan in a local
frame needs --init or the FPFH fallback.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

OSGEO = Path(os.environ.get("OSGEO4W_ROOT", r"C:\OSGeo4W"))


def run_pdal(args: list[str], pdal: Path) -> str:
    bat = OSGEO / "bin" / "o4w_env.bat"
    if bat.exists():  # OSGeo4W needs its environment (GDAL_DATA, PROJ_DATA, plugin paths)
        with tempfile.NamedTemporaryFile("w", suffix=".bat", delete=False) as tb:
            tb.write(f'@echo off\r\ncall "{bat}" >nul\r\n"{pdal}" ' + " ".join(f'"{x}"' for x in args) + "\r\n")
        r = subprocess.run(["cmd", "/c", tb.name], capture_output=True, text=True)
        os.unlink(tb.name)
    else:
        r = subprocess.run([str(pdal), *args], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"pdal {' '.join(args[:2])} failed:\n{r.stdout}\n{r.stderr}")
    return r.stdout


def summary(f: Path, pdal: Path) -> dict:
    s = json.loads(run_pdal(["info", "--summary", str(f)], pdal)).get("summary", {})
    srs = s.get("srs", {}) or {}
    crs = srs.get("json", {}).get("id", {}) if isinstance(srs.get("json"), dict) else {}
    return {"file": str(f), "points": s.get("num_points"), "bounds": s.get("bounds"),
            "dims": s.get("dimensions"), "crs": f"{crs.get('authority', '')}:{crs.get('code', '')}".strip(":") or None,
            "wkt_head": (srs.get("wkt") or "")[:120]}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inp", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cell", type=float, default=0.02, help="voxel cell in metres (first point per cell)")
    p.add_argument("--pdal", type=Path, default=OSGEO / "bin" / "pdal.exe")
    p.add_argument("--info", action="store_true", help="only print the summaries")
    a = p.parse_args()

    infos = []
    for f in a.inp:
        s = summary(f.resolve(), a.pdal)
        infos.append(s)
        b = s["bounds"] or {}
        print(f"[lidar_prep] {f.name}: {s['points']} pts, CRS {s['crs']}, "
              f"x {b.get('minx')}..{b.get('maxx')}, y {b.get('miny')}..{b.get('maxy')}, z {b.get('minz')}..{b.get('maxz')}",
              flush=True)
        dims = s.get("dims") or ""
        dims = dims if isinstance(dims, str) else ",".join(dims)
    if a.info:
        return 0
    has_rgb = all("Red" in ((s.get("dims") or "") if isinstance(s.get("dims"), str) else ",".join(s.get("dims") or []))
                  for s in infos)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    stages: list = [{"type": "readers.las", "filename": str(f.resolve()).replace("\\", "/"), "tag": f"r{i}"}
                    for i, f in enumerate(a.inp)]
    thin = [{"type": "filters.voxeldownsize", "cell": a.cell, "mode": "first", "inputs": [f"r{i}"], "tag": f"t{i}"}
            for i in range(len(a.inp))]
    stages += thin
    if len(a.inp) > 1:
        stages.append({"type": "filters.merge", "inputs": [t["tag"] for t in thin]})
    stages.append({"type": "writers.ply", "filename": str(a.out.resolve()).replace("\\", "/"), "storage_mode": "little endian",
                   "dims": "X=double,Y=double,Z=double" + (",Red=uint16,Green=uint16,Blue=uint16" if has_rgb else "")})
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump({"pipeline": stages}, tf)
    t0 = time.time()
    run_pdal(["pipeline", tf.name], a.pdal)
    os.unlink(tf.name)
    out = summary(a.out.resolve(), a.pdal)
    meta = {"inputs": infos, "cell_m": a.cell, "output": out, "seconds": round(time.time() - t0)}
    a.out.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"[lidar_prep] -> {a.out}: {out['points']} pts at {a.cell} m ({meta['seconds']} s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
