"""Build and apply the final four-camera lookup tables."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from scipy.ndimage import minimum_filter1d

from .calibrations import PAI_CALIB, PAI_CAM_NAMES, WAYMO_CALIB, WAYMO_SOURCES
from .geometry import pai_pixel_to_ray, waymo_project


def _single_lut(pai_name: str) -> tuple[np.ndarray, tuple[str, ...], dict[str, tuple[np.ndarray, np.ndarray]]]:
    pai = PAI_CALIB[pai_name]
    uu, vv = np.meshgrid(np.arange(pai["width"], dtype=np.float64), np.arange(pai["height"], dtype=np.float64))
    rays_pai = pai_pixel_to_ray(np.stack([uu, vv], axis=-1), pai["cx"], pai["cy"], pai["r2th_coef"])
    rays_vehicle = rays_pai @ pai["R_c2v"].T
    sources = WAYMO_SOURCES[pai_name]
    selected = np.full(uu.shape, -1, dtype=np.int8)
    best_cosine = np.full(uu.shape, -np.inf, dtype=np.float64)
    maps: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for index, source_name in enumerate(sources):
        source = WAYMO_CALIB[source_name]
        rays_source = rays_vehicle @ source["R_c2v"]
        pixels, valid = waymo_project(rays_source, source["intrinsic"], source["width"], source["height"])
        better = valid & (rays_source[..., 0] > best_cosine)
        selected = np.where(better, np.int8(index), selected)
        best_cosine = np.where(better, rays_source[..., 0], best_cosine)
        maps[source_name] = (pixels[..., 0].astype(np.float32), pixels[..., 1].astype(np.float32))
    return selected, sources, maps


@lru_cache(maxsize=1)
def build_waymo_luts() -> dict[str, tuple[np.ndarray, tuple[str, ...], dict[str, tuple[np.ndarray, np.ndarray]]]]:
    return {name: _single_lut(name) for name in PAI_CAM_NAMES}


def coverage(luts: dict | None = None) -> dict[str, float]:
    source = luts or build_waymo_luts()
    return {name: float(100.0 * np.mean(value[0] >= 0)) for name, value in source.items()}


def _remap(images: dict[str, np.ndarray], selected: np.ndarray, sources: tuple[str, ...], maps: dict) -> np.ndarray:
    height, width = selected.shape
    result = np.zeros((height, width, 3), dtype=np.uint8)
    for index, source_name in enumerate(sources):
        if source_name not in images:
            continue
        map_x, map_y = maps[source_name]
        warped = cv2.remap(images[source_name], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        result[selected == index] = warped[selected == index]
    valid = selected >= 0
    bottom = np.full(width, height - 1, dtype=np.int32)
    for column in range(width):
        rows = np.flatnonzero(valid[:, column])
        if rows.size:
            bottom[column] = int(rows[-1])
    smoothed = minimum_filter1d(bottom, size=300)
    for column, cut in enumerate(smoothed):
        if cut < height - 1:
            result[int(cut) :, column] = 0
    return result


def apply_luts(source_images: dict[str, np.ndarray], luts: dict | None = None) -> dict[str, np.ndarray]:
    source = luts or build_waymo_luts()
    return {name: _remap(source_images, *value) for name, value in source.items()}
