"""Portable bundle of the 360 video + map viewer for Mac and Windows (no Python needed on the target).

<env python> -m pc360.viewer_bundle --work data/work/<ws> [--name "Cave Viewer"] [--zip]

Builds the Go server (src/pc360/viewer_server) for macOS (universal: Apple silicon + Intel) and Windows with the Go
toolchain in ~/Tools/go, then assembles <work>/exports/<name>/:
  Start <name> (Mac)            universal Mach-O; double-click in Finder opens Terminal and runs it
  Start <name> (Windows).exe
  READ ME.txt
  files/app/   (pc360/viewer_app)   files/data/  (data.json, layer PNGs, video/*.mp4: hard links, no extra disk)
With --zip also writes <work>/exports/<name>.zip (videos stored, Unix exec bit set on the Mac program so it survives
unzipping with Finder's Archive Utility).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
GO = Path.home() / "Tools" / "go" / "bin" / "go.exe"

README = """{name}: 360 cave video with the position on the map
{line}

Start on a Mac (macOS 13 Ventura or newer)
  1. Unzip the download (double-click the .zip) and keep the "{name}" folder together.
  2. Double-click "Start {name} (Mac)". A Terminal window opens and the viewer opens in your browser.
  3. Keep the Terminal window open while you use the viewer. Close it when you are done.

  The first time, macOS will say it cannot check the program for malware ("Apple could not verify ...").
  This is expected: the program is not registered with Apple. To allow it, once:
    - Click "Done" in that message.
    - Open System Settings > Privacy & Security, scroll down to "Security", and click "Open Anyway"
      next to "Start {name} (Mac)". Confirm with your password or Touch ID.
    - Double-click "Start {name} (Mac)" again and choose "Open Anyway".
  Alternative (Terminal): xattr -dr com.apple.quarantine <drag the {name} folder here>   then press Enter.

Start on Windows
  Double-click "Start {name} (Windows).exe". Keep its black window open while you use the viewer.

Using the viewer
  - Pick a clip at the top left, play it with the space bar. Drag the video (or two-finger swipe) to look around,
    pinch or mouse wheel to zoom.
  - The map on the right shows where the camera is. Click a trail on the map to jump the video to that spot.
  - Switch the map at the top: satellite (needs internet), old cave map, point cloud top view, lidar top view.
  - "Look ahead" turns the view to the walking direction; "Follow" keeps the map centred on the camera.
  - Press ? or the help button in the viewer for all keys.
  Safari and Chrome both work. If the video stays black, try Chrome.
"""


def build(goos: str, goarch: str, out: Path) -> None:
    env = dict(os.environ, GOOS=goos, GOARCH=goarch, CGO_ENABLED="0",
               GOPATH=str(Path.home() / "Tools" / "gopath"), GOCACHE=str(Path.home() / "Tools" / "gopath" / "cache"),
               GOTELEMETRY="off", GOTOOLCHAIN="local")
    subprocess.run([str(GO), "build", "-trimpath", "-ldflags", "-s -w", "-o", str(out.resolve()), "main.go"],
                   cwd=HERE / "viewer_server", env=env, check=True)


def fat_macho(slices: list[Path], out: Path) -> None:
    """Universal (fat) Mach-O from thin 64-bit slices, like lipo -create (slices 16 KiB aligned)."""
    A = 1 << 14
    blobs = [p.read_bytes() for p in slices]
    head, body, off = struct.pack(">II", 0xCAFEBABE, len(blobs)), b"", A
    for b in blobs:
        magic, cpu, sub = struct.unpack("<IiI", b[:12])
        assert magic == 0xFEEDFACF, "not a 64-bit Mach-O"
        head += struct.pack(">iIIII", cpu, sub & 0x00FFFFFF, off, len(b), 14)
        padded = b + b"\0" * ((-len(b)) % A)
        body += padded
        off += len(padded)
    out.write_bytes(head + b"\0" * (A - len(head)) + body)


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--data", default="viewer")
    ap.add_argument("--name", default="Cave Viewer")
    ap.add_argument("--zip", action="store_true")
    a = ap.parse_args()
    src = a.work / a.data
    out = a.work / "exports" / a.name
    if out.exists():
        shutil.rmtree(out)
    (out / "files").mkdir(parents=True)

    tmp = a.work / "exports" / "_viewer_build"
    tmp.mkdir(exist_ok=True)
    for goarch in ("arm64", "amd64"):
        build("darwin", goarch, tmp / f"mac_{goarch}")
    mac = out / f"Start {a.name} (Mac)"
    fat_macho([tmp / "mac_arm64", tmp / "mac_amd64"], mac)
    build("windows", "amd64", out / f"Start {a.name} (Windows).exe")
    shutil.rmtree(tmp)

    shutil.copytree(HERE / "viewer_app", out / "files" / "app")
    d = json.loads((src / "data.json").read_text(encoding="utf-8"))
    files = ["data.json"] + [l["file"] for l in d["layers"]] + [c["video"] for c in d["clips"]]
    for f in files:
        link_or_copy(src / f, out / "files" / "data" / f)
    (out / "READ ME.txt").write_text(README.format(name=a.name, line="=" * (len(a.name) + 49)).replace("\n", "\r\n"),
                                     encoding="utf-8")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"bundle: {out} ({size / 1e9:.2f} GB, {len(files)} data files)")

    if a.zip:
        zp = out.with_suffix(".zip")
        with zipfile.ZipFile(zp, "w", allowZip64=True) as z:
            for p in sorted(out.rglob("*")):
                rel = Path(a.name) / p.relative_to(out)
                zi = zipfile.ZipInfo.from_file(p, rel.as_posix())
                zi.create_system = 3  # Unix, so the mode bits are honoured on the Mac
                if p.is_dir():
                    zi.external_attr = (0o40755 << 16) | 0x10
                    z.writestr(zi, b"")
                    continue
                zi.external_attr = ((0o100755 if p == mac else 0o100644) << 16)
                small = p.suffix.lower() in (".js", ".css", ".html", ".json", ".txt")
                zi.compress_type = zipfile.ZIP_DEFLATED if small else zipfile.ZIP_STORED
                with open(p, "rb") as fsrc, z.open(zi, "w", force_zip64=p.stat().st_size > 1 << 31) as fdst:
                    shutil.copyfileobj(fsrc, fdst, 1 << 22)
        print(f"zip: {zp} ({zp.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
