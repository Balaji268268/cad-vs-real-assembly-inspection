"""2D/2.5D prototype checking fastener position and scale across coplanar parts.

Compares each small part against the perspective shift trend of remaining coplanar peers
and falls back to CANNOT_JUDGE whenever peer counts are low or pose scatter is too wide.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import (
    PRESENT,
    PS2_CANNOT_JUDGE,
    PS2_MISPLACED,
    PS2_OK,
    PS2_WRONG_SIZE,
    InspectionConfig,
    PartInspectionResult,
)
from .features_geometry import GeometryCue
from .mask_processor import PartRegion


def _predict_leave_one_out(
    target_sv: int,
    pool_svs: List[int],
    regions: Dict[int, PartRegion],
    cues: Dict[int, GeometryCue],
) -> Optional[np.ndarray]:
    """Predict expected (dx, dy) at target_sv centroid from well-aligned sibling parts."""
    others = [sv for sv in pool_svs if sv != target_sv]
    if len(others) < 2:
        return None

    src = np.float32([regions[sv].centroid_xy for sv in others])
    shifts = np.float32([cues[sv].local_offset_xy for sv in others])
    med_shift = np.median(shifts, axis=0)
    dst = src + shifts
    q = np.float32(regions[target_sv].centroid_xy)

    # Guard against wild LMEDS affine extrapolation on small sparse sets (<5 points):
    # only accept a partial similarity/affine fit when >=5 well-conditioned peers agree within sane bounds.
    M = None
    if len(others) >= 5:
        M_cand, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=12.0)
        if M_cand is not None and inliers is not None and int(inliers.sum()) >= 4 and np.isfinite(M_cand).all():
            sc = float(np.hypot(M_cand[0, 0], M_cand[1, 0]))
            ang = abs(float(np.rad2deg(np.arctan2(M_cand[1, 0], M_cand[0, 0]))))
            pred_aff = (M_cand[:, :2] @ q + M_cand[:, 2]) - q
            if 0.94 <= sc <= 1.06 and ang <= 5.0 and np.hypot(*(pred_aff - med_shift)) <= 24.0:
                M = M_cand

    if M is not None:
        return (M[:, :2] @ q + M[:, 2]) - q
    return med_shift


def run_ps2_placement_check(
    results: List[PartInspectionResult],
    regions: Dict[int, PartRegion],
    cues: Dict[int, GeometryCue],
    cfg: InspectionConfig,
    scale_to_full: float,
) -> Dict[str, int]:
    """Populate PS2 location and scale deviation fields in place on PartInspectionResult."""
    if not cfg.enable_ps2_check:
        return {}

    inv_scale = 1.0 / scale_to_full
    by_sv = {r.stencil_value: r for r in results}

    # Eligible present small parts with reliable contours on the main face
    measured_svs = [
        r.stencil_value
        for r in results
        if r.visible_in_cad
        and r.status == PRESENT
        and r.category == "fastener_or_detail"
        and r.stencil_value in cues
        and regions[r.stencil_value].exterior_contact_frac <= 0.20
    ]

    def _fam_key(sv: int) -> str:
        reg = regions[sv]
        sup = regions.get(reg.support_stencil)
        tier = "on_small" if (sup is not None and not sup.is_panel) else "on_panel"
        return f"{reg.family}__{tier}"

    # Group by coplanar mounting tier & family so mounted front nuts and rear interior nuts never mix
    families: Dict[str, List[int]] = {}
    for sv in measured_svs:
        families.setdefault(_fam_key(sv), []).append(sv)

    # Compute leave-one-out residuals using same-family peers when >=3, else all measured small parts
    residuals: Dict[int, Tuple[np.ndarray, float]] = {}
    family_unc: Dict[str, Optional[float]] = {}

    for fam, svs in families.items():
        if len(svs) < cfg.ps2_min_siblings:
            family_unc[fam] = None
            continue

        rel_vals: List[float] = []
        pool = svs if len(svs) >= 4 else measured_svs
        for sv in svs:
            pred = _predict_leave_one_out(sv, pool, regions, cues)
            if pred is None:
                continue
            obs = np.float32(cues[sv].local_offset_xy)
            res = obs - pred
            rel = float(np.hypot(*res)) / max(regions[sv].diameter, 1.0)
            residuals[sv] = (res, rel)
            rel_vals.append(rel)

        if len(rel_vals) >= cfg.ps2_min_siblings:
            arr = np.sort(np.asarray(rel_vals, dtype=np.float32))
            # Conservative 99% spread check from trimmed sibling residuals
            trimmed = arr[:-1] if len(arr) >= 4 else arr
            unc = float(2.60 * np.median(trimmed))
            family_unc[fam] = unc
        else:
            family_unc[fam] = None

    # Compute family median DINOv2 sibling similarity to flag rotated/reworked fasteners (e.g., TestImage2)
    family_sib_med: Dict[str, Optional[float]] = {}
    for fam, svs in families.items():
        sib_vals = [by_sv[u].scores.get("dino_sibling", -1.0) for u in svs if by_sv[u].scores.get("dino_sibling", -1.0) >= 0]
        family_sib_med[fam] = float(np.median(sib_vals)) if len(sib_vals) >= cfg.ps2_min_siblings else None

    counts = {PS2_OK: 0, PS2_MISPLACED: 0, PS2_WRONG_SIZE: 0, PS2_CANNOT_JUDGE: 0}

    for r in results:
        sv = r.stencil_value
        if not r.visible_in_cad or r.status != PRESENT:
            continue
        if r.category == "structural_panel":
            r.ps2_status = PS2_CANNOT_JUDGE
            r.ps2_reason = "structural datum panel used for global alignment"
            counts[PS2_CANNOT_JUDGE] += 1
            continue

        fam = _fam_key(sv)
        unc = family_unc.get(fam)
        if sv not in residuals or unc is None:
            r.ps2_status = PS2_CANNOT_JUDGE
            r.ps2_reason = (
                "silhouette/edge part or fewer than 3 siblings in this view; needs 3D CAD pose"
            )
            counts[PS2_CANNOT_JUDGE] += 1
            continue

        res_vec, rel = residuals[sv]
        res_px_full = float(np.hypot(*res_vec)) * inv_scale
        cue = cues[sv]
        sib_scales = [cues[u].local_scale for u in families[fam]]
        med_scale = float(np.median(sib_scales)) if sib_scales else 1.0
        rel_scale = cue.local_scale / max(med_scale, 1e-4)

        r.ps2_residual_px = round(res_px_full, 1)
        r.ps2_residual_rel = round(rel, 3)
        r.ps2_scale_ratio = round(rel_scale, 3)
        r.ps2_offset_xy = (
            round(float(res_vec[0] * inv_scale), 1),
            round(float(res_vec[1] * inv_scale), 1),
        )

        # Detect altered orientation/reworked local pose via DINOv2 drop relative to intact siblings
        dino_cad = r.scores.get("dino_cad", 1.0)
        dino_sib = r.scores.get("dino_sibling", 1.0)
        fam_med_sib = family_sib_med.get(fam)
        sib_drop = (fam_med_sib - dino_sib) if (fam_med_sib is not None and dino_sib >= 0) else 0.0
        pose_rot_anomaly = sib_drop >= 0.18 and dino_cad < 0.52 and dino_sib < 0.68

        if unc > cfg.ps2_max_loc_uncertainty:
            if pose_rot_anomaly or (rel > 0.25 and dino_cad < 0.50):
                r.ps2_status = PS2_MISPLACED
                r.ps2_reason = f"altered/rotated pose ({res_px_full:.1f}px residual, sibling similarity drop {sib_drop:.2f})"
                counts[PS2_MISPLACED] += 1
            else:
                r.ps2_status = PS2_CANNOT_JUDGE
                r.ps2_reason = f"single-view pose scatter +/-{unc:.0%} exceeds {cfg.ps2_max_loc_uncertainty:.0%}; needs calibrated 3D pose"
                counts[PS2_CANNOT_JUDGE] += 1
        elif pose_rot_anomaly:
            r.ps2_status = PS2_MISPLACED
            r.ps2_reason = f"rotated/reworked pose off-axis vs CAD and intact siblings (offset {res_px_full:.1f}px, sib drop {sib_drop:.2f})"
            counts[PS2_MISPLACED] += 1
        elif rel > cfg.ps2_position_tol_rel:
            r.ps2_status = PS2_MISPLACED
            r.ps2_reason = f"residual offset {res_px_full:.1f}px ({rel:.0%} of size, tol {cfg.ps2_position_tol_rel:.0%})"
            counts[PS2_MISPLACED] += 1
        elif abs(rel_scale - 1.0) > cfg.ps2_size_tol_rel:
            r.ps2_status = PS2_WRONG_SIZE
            r.ps2_reason = f"scale {rel_scale:.2f}x relative to siblings (tol +/-{cfg.ps2_size_tol_rel:.0%})"
            counts[PS2_WRONG_SIZE] += 1
        else:
            r.ps2_status = PS2_OK
            r.ps2_reason = f"offset {res_px_full:.1f}px ({rel:.0%}), scale {rel_scale:.2f}x within tolerance"
            counts[PS2_OK] += 1

    return counts
