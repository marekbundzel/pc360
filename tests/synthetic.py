"""Render a synthetic equirect video: camera moving through a textured box room."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np


def _hash(ix, iy, face, scale):
    h = (ix * 73856093) ^ (iy * 19349663) ^ (face * 83492791) ^ (scale * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFF).astype(np.float32) / 65535.0


def render_equirect(cam: np.ndarray, width: int, height: int, half: np.ndarray) -> np.ndarray:
    """Grey equirect image seen from `cam` inside box [-half, half] (x right, y down, z forward)."""
    j, i = np.meshgrid(np.arange(width), np.arange(height))
    lon = ((j + 0.5) / width - 0.5) * 2 * np.pi
    lat = (0.5 - (i + 0.5) / height) * np.pi
    d = np.stack([np.cos(lat) * np.sin(lon), -np.sin(lat), np.cos(lat) * np.cos(lon)], -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d > 0, (half - cam) / d, np.where(d < 0, (-half - cam) / d, np.inf))
    axis = np.argmin(t, -1)
    tmin = np.take_along_axis(t, axis[..., None], -1)[..., 0]
    p = cam + d * tmin[..., None]
    sign = np.take_along_axis(np.sign(d), axis[..., None], -1)[..., 0]
    face = (axis * 2 + (sign > 0)).astype(np.int64)
    a = np.where(axis == 0, p[..., 1], p[..., 0])
    b = np.where(axis == 2, p[..., 1], p[..., 2])
    val = np.zeros(a.shape, np.float32)
    for k, s in enumerate((2.0, 5.0, 13.0)):
        val += _hash(np.floor(a * s).astype(np.int64), np.floor(b * s).astype(np.int64), face, k + 1) / (k + 1)
    val = val / val.max()
    return (40 + 200 * val).astype(np.uint8)


def write_room_video(path: Path, n_frames: int = 24, fps: int = 8, width: int = 2048) -> list[np.ndarray]:
    """Camera moves 2 m along z (with a little x drift) in a 8 x 3 x 10 m room. Returns camera centres."""
    height = width // 2
    half = np.array([4.0, 1.5, 5.0])
    centres = [np.array([0.3 * np.sin(k / n_frames * np.pi), 0.0, -1.0 + 2.0 * k / (n_frames - 1)])
               for k in range(n_frames)]
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
                             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                             "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(path)],
                            stdin=subprocess.PIPE)
    for c in centres:
        proc.stdin.write(render_equirect(c, width, height, half).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg encode failed")
    return centres
