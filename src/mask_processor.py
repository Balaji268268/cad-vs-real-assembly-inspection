"""Stencil mask cleaning, anti-aliasing border filtering, and support-surface extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import InspectionConfig
from .io_loader import PartSpec


@dataclass
class PartRegion:
    """Cleaned geometric representation of a single CAD part in working resolution."""

    spec: PartSpec
    family: str
    visible_in_cad: bool
    raw_px: int
    clean_px: int
    mask: Optional[np.ndarray]  # uint8 0/1 mask at working resolution
    bbox_xyxy: Optional[Tuple[int, int, int, int]]
    centroid_xy: Optional[Tuple[float, float]]
    diameter: float
    is_panel: bool
    support_stencil: int
    exterior_contact_frac: float


def normalize_part_family(name: str) -> str:
    """Group repeated fasteners/washers while preserving size tags (M8 vs M10, large vs small)."""
    s = re.sub(r"[._-]\d+$", "", name.strip())
    s = re.sub(r"\s+\d+$", "", s)
    return s.lower()


def clean_and_extract_regions(
    full_mask: np.ndarray,
    specs: List[PartSpec],
    work_shape_hw: Tuple[int, int],
    cfg: InspectionConfig,
) -> Tuple[Dict[int, PartRegion], np.ndarray]:
    """Filter anti-aliased edge artifacts from the stencil mask and compute part geometry.

    CAD renderers frequently blend foreground stencil values with background (0), creating
    1-pixel border lines with intermediate IDs that collide with occluded back-face parts.
    A 3x3 morphological opening plus connected-component area thresholding isolates only
    genuinely observable CAD parts.
    """
    fh, fw = full_mask.shape
    wh, ww = work_shape_hw
    min_area_full = max(cfg.min_cc_area_px, int(cfg.min_cc_area_frac * fh * fw))
    k3 = np.ones((3, 3), np.uint8)

    clean_full = np.zeros((fh, fw), dtype=np.int32)
    raw_counts: Dict[int, int] = {}
    clean_counts: Dict[int, int] = {}

    for spec in specs:
        sv = spec.stencil_value
        raw = (full_mask == sv).astype(np.uint8)
        raw_px = int(raw.sum())
        raw_counts[sv] = raw_px
        if raw_px < min_area_full:
            clean_counts[sv] = 0
            continue

        opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k3)
        num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
        kept = np.zeros_like(raw)
        kept_px = 0
        for cid in range(1, num_cc):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area >= min_area_full:
                kept[labels == cid] = 1
                kept_px += area

        if kept_px >= min_area_full:
            # Recover 1-pixel eroded rim inside the original raw region where connected
            clean_full[(kept > 0) | ((cv2.dilate(kept, k3) > 0) & (raw > 0))] = sv
            clean_counts[sv] = int((clean_full == sv).sum())
        else:
            clean_counts[sv] = 0

    clean_work = cv2.resize(
        clean_full.astype(np.float32), (ww, wh), interpolation=cv2.INTER_NEAREST
    ).astype(np.int32)

    fg_work = (clean_work > 0).astype(np.uint8)
    total_fg_px = max(int(fg_work.sum()), 1)

    regions: Dict[int, PartRegion] = {}
    k9 = np.ones((9, 9), np.uint8)

    for spec in specs:
        sv = spec.stencil_value
        fam = normalize_part_family(spec.name)
        m_w = (clean_work == sv).astype(np.uint8)
        w_area = int(m_w.sum())

        if clean_counts[sv] == 0 or w_area < 20:
            regions[sv] = PartRegion(
                spec=spec,
                family=fam,
                visible_in_cad=False,
                raw_px=raw_counts[sv],
                clean_px=0,
                mask=None,
                bbox_xyxy=None,
                centroid_xy=None,
                diameter=0.0,
                is_panel=False,
                support_stencil=0,
                exterior_contact_frac=0.0,
            )
            continue

        ys, xs = np.where(m_w > 0)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        cx, cy = float(xs.mean()), float(ys.mean())
        diam = float(np.sqrt(4.0 * w_area / np.pi))

        ring = (cv2.dilate(m_w, k9) > 0) & (m_w == 0)
        ext_frac = float((fg_work[ring] == 0).mean()) if ring.any() else 0.0
        ring_vals = clean_work[ring]
        ring_vals = ring_vals[ring_vals > 0]
        if ring_vals.size > 0:
            uvals, ucnts = np.unique(ring_vals, return_counts=True)
            sup_sv = int(uvals[np.argmax(ucnts)])
        else:
            sup_sv = 0

        regions[sv] = PartRegion(
            spec=spec,
            family=fam,
            visible_in_cad=True,
            raw_px=raw_counts[sv],
            clean_px=clean_counts[sv],
            mask=m_w,
            bbox_xyxy=(x1, y1, x2, y2),
            centroid_xy=(cx, cy),
            diameter=diam,
            is_panel=(w_area / float(total_fg_px)) >= cfg.panel_area_frac,
            support_stencil=sup_sv,
            exterior_contact_frac=ext_frac,
        )

    return regions, clean_work


def warp_regions(
    regions: Dict[int, PartRegion],
    clean_work: np.ndarray,
    affine_2x3: np.ndarray,
) -> Tuple[Dict[int, PartRegion], np.ndarray]:
    """Warp cleaned working-resolution masks with nearest-neighbor interpolation."""
    wh, ww = clean_work.shape
    warped_stencil = cv2.warpAffine(
        clean_work.astype(np.float32), affine_2x3, (ww, wh), flags=cv2.INTER_NEAREST
    ).astype(np.int32)

    fg_work = (warped_stencil > 0).astype(np.uint8)
    total_fg_px = max(int(fg_work.sum()), 1)
    k9 = np.ones((9, 9), np.uint8)

    warped_regions: Dict[int, PartRegion] = {}
    for sv, reg in regions.items():
        if not reg.visible_in_cad or reg.mask is None:
            warped_regions[sv] = reg
            continue

        m_w = (warped_stencil == sv).astype(np.uint8)
        w_area = int(m_w.sum())
        if w_area < 20:
            warped_regions[sv] = PartRegion(
                spec=reg.spec,
                family=reg.family,
                visible_in_cad=False,
                raw_px=reg.raw_px,
                clean_px=0,
                mask=None,
                bbox_xyxy=None,
                centroid_xy=None,
                diameter=0.0,
                is_panel=False,
                support_stencil=0,
                exterior_contact_frac=0.0,
            )
            continue

        ys, xs = np.where(m_w > 0)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        ring = (cv2.dilate(m_w, k9) > 0) & (m_w == 0)
        ext_frac = float((fg_work[ring] == 0).mean()) if ring.any() else 0.0

        warped_regions[sv] = PartRegion(
            spec=reg.spec,
            family=reg.family,
            visible_in_cad=True,
            raw_px=reg.raw_px,
            clean_px=reg.clean_px,
            mask=m_w,
            bbox_xyxy=(x1, y1, x2, y2),
            centroid_xy=(float(xs.mean()), float(ys.mean())),
            diameter=float(np.sqrt(4.0 * w_area / np.pi)),
            is_panel=(w_area / float(total_fg_px)) >= 0.05,
            support_stencil=reg.support_stencil,
            exterior_contact_frac=ext_frac,
        )

    return warped_regions, warped_stencil
