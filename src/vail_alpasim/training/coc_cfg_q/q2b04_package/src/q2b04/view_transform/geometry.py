"""Vectorized PAI f-theta and Waymo Brown-Conrady projection."""

from __future__ import annotations

import numpy as np


def pai_pixel_to_ray(pixels: np.ndarray, cx: float, cy: float, coeffs: list[float]) -> np.ndarray:
    centered = pixels - np.asarray([cx, cy], dtype=np.float64)
    radius = np.linalg.norm(centered, axis=-1)
    theta = np.polynomial.Polynomial(coeffs)(radius)
    safe_radius = np.where(radius > 1e-9, radius, 1.0)
    rays = np.stack(
        [
            np.where(radius > 1e-9, np.sin(theta) * centered[..., 0] / safe_radius, 0.0),
            np.where(radius > 1e-9, np.sin(theta) * centered[..., 1] / safe_radius, 0.0),
            np.cos(theta),
        ],
        axis=-1,
    )
    return rays / np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-12)


def waymo_project(rays: np.ndarray, intrinsic: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    fu, fv, cu, cv, k1, k2, p1, p2, k3 = intrinsic
    optical = rays[..., 0]
    valid = optical > 1e-3
    safe = np.where(valid, optical, 1.0)
    x = -rays[..., 1] / safe
    y = -rays[..., 2] / safe
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    u = fu * xd + cu
    v = fv * yd + cv
    valid &= (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return np.stack([u, v], axis=-1), valid
