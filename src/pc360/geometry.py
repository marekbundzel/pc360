"""Equirectangular -> perspective view geometry.

Conventions (same as COLMAP cameras): x right, y down, z forward.
The rig frame is the frame of view 0 (yaw 0, pitch 0 = centre of the equirect image).
A view with yaw > 0 looks to the right, pitch > 0 looks up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class View:
    name: str
    yaw_deg: float
    pitch_deg: float
    fov_deg: float
    size: int  # square image, pixels

    @property
    def focal(self) -> float:
        return (self.size / 2.0) / math.tan(math.radians(self.fov_deg) / 2.0)

    @property
    def pinhole_params(self) -> list[float]:
        """COLMAP PINHOLE params fx, fy, cx, cy."""
        f = self.focal
        c = self.size / 2.0
        return [f, f, c, c]

    def rig_from_cam(self) -> np.ndarray:
        return rot_y(math.radians(self.yaw_deg)) @ rot_x(math.radians(self.pitch_deg))

    def cam_from_rig(self) -> np.ndarray:
        return self.rig_from_cam().T


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def default_views(n_horizontal: int = 6, fov_deg: float = 90.0, size: int = 1920,
                  up: bool = True, down: bool = True) -> list[View]:
    """Ring of horizontal views plus optional up/down views (6-8 views total by default)."""
    views = [View(f"cam{i}", 360.0 * i / n_horizontal, 0.0, fov_deg, size) for i in range(n_horizontal)]
    k = n_horizontal
    if up:
        views.append(View(f"cam{k}", 0.0, 90.0, fov_deg, size))
        k += 1
    if down:
        views.append(View(f"cam{k}", 0.0, -90.0, fov_deg, size))
    return views


def quat_wxyz(r: np.ndarray) -> list[float]:
    """Rotation matrix -> unit quaternion [w, x, y, z] (COLMAP order), w >= 0."""
    m = r
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z])
    q /= np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return [float(v) for v in q]


def rays_to_equirect(rays: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Rig-frame rays (..., 3) -> equirect pixel coords (u, v), pixel centres at integer values."""
    x, y, z = rays[..., 0], rays[..., 1], rays[..., 2]
    lon = np.arctan2(x, z)
    lat = np.arctan2(-y, np.hypot(x, z))
    u = (lon / (2 * np.pi) + 0.5) * width - 0.5
    v = (0.5 - lat / np.pi) * height - 0.5
    return u, v


def view_rays(view: View) -> np.ndarray:
    """Rig-frame unit rays for every pixel of a view, shape (size, size, 3)."""
    s = view.size
    f = view.focal
    j, i = np.meshgrid(np.arange(s, dtype=np.float64), np.arange(s, dtype=np.float64))
    d = np.stack([(j + 0.5 - s / 2) / f, (i + 0.5 - s / 2) / f, np.ones_like(i)], axis=-1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return d @ view.rig_from_cam().T


def remap_tables(view: View, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """float32 maps for cv2.remap from an equirect image of width x height into the view."""
    u, v = rays_to_equirect(view_rays(view), width, height)
    u = np.mod(u, width)
    v = np.clip(v, 0, height - 1)
    return u.astype(np.float32), v.astype(np.float32)


def equirect_latitudes(height: int) -> np.ndarray:
    """Latitude in degrees of each equirect row centre (top row ~ +90)."""
    return 90.0 - (np.arange(height) + 0.5) * 180.0 / height
