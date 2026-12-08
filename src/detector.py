"""CAD-vs-Real part presence detector combining DINOv2, depth relief, and geometry."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from .config import (
    ABSENT,
    NOT_VISIBLE,
    PRESENT,
    InspectionConfig,
    PartInspectionResult,
)
from .features_foundation import (
    FoundationModelBundle,
    compute_local_depth_relief,
    compute_masked_dino_similarity,
)
from .features_geometry import (
    GeometryCue,
    compute_gradient_fields,
    estimate_image_blur_sigma,
    estimate_surface_noise,
    measure_part_geometry,
)
from .mask_processor import PartRegion


def _clip01(val: float) -> float:
    return float(np.clip(val, 0.0, 1.0))


def _detect_unlisted_panel_anomalies(
    cad_aligned: np.ndarray,
    real_mag: np.ndarray,
    stencil_aligned: np.ndarray,
    regions: Dict[int, PartRegion],
    geo_cues: Dict[int, GeometryCue],
    noise_floor: float,
    depth_norm: Optional[np.ndarray],
    scale_to_full: float,
) -> List[Dict[str, Any]]:
    """Flag compact unexpected objects sitting on visible CAD structural panel surfaces."""
    wh, ww = real_mag.shape[:2]
    cad_gray = cv2.cvtColor(cad_aligned, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cad_sm = cv2.GaussianBlur(cad_gray, (0, 0), 1.3)
    cad_mag = np.hypot(cv2.Sobel(cad_sm, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(cad_sm, cv2.CV_32F, 0, 1, ksize=3))

    # Build safe interior zone: >= 24 px inside visible structural panels, >= 26 px clear of known small parts
    safe_panels = np.zeros((wh, ww), dtype=np.uint8)
    small_excl = np.zeros((wh, ww), dtype=np.uint8)
    for sv, reg in regions.items():
        if not reg.visible_in_cad or reg.mask is None:
            continue
        if reg.is_panel:
            er = cv2.erode(reg.mask, np.ones((49, 49), np.uint8))
            safe_panels |= er
        else:
            dx, dy = geo_cues[sv].local_offset_xy if sv in geo_cues else (0, 0)
            m_sh = (
                cv2.warpAffine(reg.mask, np.float32([[1, 0, dx], [0, 1, dy]]), (ww, wh), flags=cv2.INTER_NEAREST)
                if (dx != 0 or dy != 0)
                else reg.mask
            )
            small_excl |= cv2.dilate(m_sh, np.ones((53, 53), np.uint8))

    safe_zone = (safe_panels > 0) & (small_excl == 0)
    if int(safe_zone.sum()) < 500:
        return []

    hot = ((real_mag > max(6.0 * noise_floor, 18.0)) & safe_zone).astype(np.uint8)
    hot = cv2.morphologyEx(hot, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    hot = cv2.morphologyEx(hot, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)

    panel_depth_med = float(np.median(depth_norm[safe_zone])) if depth_norm is not None else 0.0
    min_blob_px = max(240, int(0.00016 * wh * ww))
    inv_s = 1.0 / scale_to_full
    anomalies: List[Dict[str, Any]] = []

    for cid in range(1, num):
        x, y, bw, bh, area = [int(v) for v in stats[cid]]
        if area < min_blob_px:
            continue
        aspect = max(bw, bh) / max(min(bw, bh), 1)
        if aspect > 4.5:
            continue
        blob = labels == cid
        real_snr = float(real_mag[blob].mean() / max(noise_floor, 1.0))
        cad_snr = float(cad_mag[blob].mean() / max(noise_floor, 1.0))
        if real_snr < 6.5 or cad_snr >= 4.5:
            continue
        d_jump = float(abs(depth_norm[blob].mean() - panel_depth_med)) if depth_norm is not None else 0.0
        if depth_norm is not None and d_jump < 0.045 and real_snr < 9.5:
            continue

        anomalies.append({
            "bbox_xyxy": [
                int(round(x * inv_s)),
                int(round(y * inv_s)),
                int(round((x + bw) * inv_s)),
                int(round((y + bh) * inv_s)),
            ],
            "bbox_work": [x, y, x + bw, y + bh],
            "area_px": int(round(area * inv_s * inv_s)),
            "detail_snr": round(real_snr, 2),
            "depth_jump": round(d_jump, 3),
            "reason": f"unexpected feature on CAD datum panel ({real_snr:.1f}x paint noise, cad={cad_snr:.1f}x)",
        })
    return anomalies


def detect_all_parts(
    cad_aligned: np.ndarray,
    real_work: np.ndarray,
    stencil_aligned: np.ndarray,
    regions: Dict[int, PartRegion],
    cfg: InspectionConfig,
    scale_to_full: float,
    foundation: Optional[FoundationModelBundle],
) -> Tuple[List[PartInspectionResult], Dict[int, GeometryCue], Dict[str, Any]]:
    """Evaluate all CAD manifest parts, returning results, local geometry, and diagnostics."""
    wh, ww = real_work.shape[:2]
    _, real_mag, real_gxy = compute_gradient_fields(real_work)
    noise_floor = estimate_surface_noise(real_mag, stencil_aligned)
    blur_sigma_px = estimate_image_blur_sigma(real_work)

    depth_norm: Optional[np.ndarray] = None
    if cfg.use_foundation_models and cfg.use_depth and foundation is not None:
        depth_norm = foundation.predict_relative_depth(real_work, (stencil_aligned > 0).astype(np.uint8))

    visible_regs: List[PartRegion] = []
    occluded_results: List[PartInspectionResult] = []
    geo_cues: Dict[int, GeometryCue] = {}
    depth_rels: Dict[int, float] = {}
    crops: List[np.ndarray] = []
    crop_meta: List[Tuple[PartRegion, np.ndarray]] = []

    # Process larger/supporting parts first (panels -> washers -> fasteners on washers)
    ordered_regs = sorted(
        [regions[sv] for sv in regions],
        key=lambda r: (0 if r.is_panel else (1 if r.support_stencil in (0, 2, 32) else 2), -r.clean_px, r.spec.stencil_value),
    )

    for reg in ordered_regs:
        sv = reg.spec.stencil_value
        if not reg.visible_in_cad or reg.mask is None or reg.bbox_xyxy is None:
            reason = (
                "hidden behind front geometry in this CAD view"
                if reg.raw_px == 0
                else "only stray border artifacts remain in CAD mask (occluded from this angle)"
            )
            occluded_results.append(
                PartInspectionResult(
                    name=reg.spec.name,
                    stencil_value=sv,
                    visible_in_cad=False,
                    status=NOT_VISIBLE,
                    confidence=0.0,
                    confidence_band="n/a",
                    reason=reason,
                    category="occluded",
                    bbox_xyxy=None,
                    visible_px=0,
                    raw_px=reg.raw_px,
                    support_stencil=0,
                )
            )
            continue

        sup_reg = regions.get(reg.support_stencil)
        sup_mask = (
            (stencil_aligned == reg.support_stencil).astype(np.uint8)
            if reg.support_stencil > 0
            else (stencil_aligned > 0).astype(np.uint8)
        )
        # If this fastener sits on another small fastener (e.g. hex bolt on washer), anchor its
        # search closely to the parent washer's detected offset so missing heads cannot drift onto the rim.
        mounted_on_small = (
            sup_reg is not None
            and not sup_reg.is_panel
            and reg.support_stencil in geo_cues
            and not reg.is_panel
        )
        if reg.is_panel:
            max_sh = 0
            search_mask = reg.mask
            base_off = (0, 0)
        elif mounted_on_small:
            base_off = geo_cues[reg.support_stencil].local_offset_xy
            search_mask = cv2.warpAffine(
                reg.mask,
                np.float32([[1, 0, base_off[0]], [0, 1, base_off[1]]]),
                (ww, wh),
                flags=cv2.INTER_NEAREST,
            )
            max_sh = 6
        else:
            base_off = (0, 0)
            search_mask = reg.mask
            max_sh = int(
                np.clip(round(cfg.local_shift_frac * reg.diameter), cfg.local_shift_min_px, cfg.local_shift_max_px)
            )

        cue = measure_part_geometry(
            part_mask=search_mask,
            support_mask=sup_mask,
            grad_mag=real_mag,
            grad_xy=real_gxy,
            noise_floor=noise_floor,
            diameter=reg.diameter,
            is_panel=reg.is_panel,
            max_shift_px=max_sh,
            search_scale_rot=cfg.enable_ps2_check and not reg.is_panel,
        )
        if mounted_on_small:
            cue = GeometryCue(
                edge_support=cue.edge_support,
                boundary_snr=cue.boundary_snr,
                detail_snr=cue.detail_snr,
                flat_paint_frac=cue.flat_paint_frac,
                local_offset_xy=(base_off[0] + cue.local_offset_xy[0], base_off[1] + cue.local_offset_xy[1]),
                local_rot_deg=cue.local_rot_deg,
                local_scale=cue.local_scale,
            )
        geo_cues[sv] = cue

        dx, dy = cue.local_offset_xy
        m_sh = (
            cv2.warpAffine(reg.mask, np.float32([[1, 0, dx], [0, 1, dy]]), (ww, wh), flags=cv2.INTER_NEAREST)
            if (dx != 0 or dy != 0)
            else reg.mask
        )

        d_rel = 0.0
        if depth_norm is not None and not reg.is_panel:
            d_rel = compute_local_depth_relief(depth_norm, m_sh, sup_mask, reg.exterior_contact_frac)
        depth_rels[sv] = d_rel

        x1, y1, x2, y2 = reg.bbox_xyxy
        bw, bh = x2 - x1 + 1, y2 - y1 + 1
        side = max(int(max(bw, bh) * 1.55), 88)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cx1 = max(0, min(ww - side, cx - side // 2))
        cy1 = max(0, min(wh - side, cy - side // 2))
        cx2, cy2 = min(ww, cx1 + side), min(wh, cy1 + side)

        rx1 = max(0, min(ww - (cx2 - cx1), cx1 + dx))
        ry1 = max(0, min(wh - (cy2 - cy1), cy1 + dy))
        rx2, ry2 = rx1 + (cx2 - cx1), ry1 + (cy2 - cy1)

        crops.append(cad_aligned[cy1:cy2, cx1:cx2])
        crops.append(real_work[ry1:ry2, rx1:rx2])
        crop_meta.append((reg, reg.mask[cy1:cy2, cx1:cx2]))
        visible_regs.append(reg)

    # Batched DINOv2 similarity pass
    dino_cad_sims: Dict[int, float] = {}
    real_grids: Dict[int, Tuple[torch.Tensor, np.ndarray]] = {}
    if cfg.use_foundation_models and foundation is not None and crops:
        tokens = foundation.extract_patch_tokens(crops)
        for idx, (reg, m_crop) in enumerate(crop_meta):
            sim, vec = compute_masked_dino_similarity(tokens[2 * idx], tokens[2 * idx + 1], m_crop)
            dino_cad_sims[reg.spec.stencil_value] = sim
            real_grids[reg.spec.stencil_value] = (tokens[2 * idx + 1], m_crop)
    else:
        for reg, _ in crop_meta:
            dino_cad_sims[reg.spec.stencil_value] = 0.0

    # Sibling DINOv2 similarity (compare same-regime siblings with rotation tolerance for fasteners)
    dino_sib_sims: Dict[int, Optional[float]] = {}
    for reg in visible_regs:
        sv = reg.spec.stencil_value
        if reg.is_panel or sv not in real_grids:
            dino_sib_sims[sv] = None
            continue
        is_ext = reg.exterior_contact_frac > 0.20
        peers = [
            p
            for p in visible_regs
            if p.spec.stencil_value != sv
            and p.family == reg.family
            and (p.exterior_contact_frac > 0.20) == is_ext
            and 0.55 <= (p.clean_px / max(reg.clean_px, 1)) <= 1.80
            and p.spec.stencil_value in real_grids
        ]
        if not peers:
            dino_sib_sims[sv] = None
            continue
        peers_ranked = sorted(
            peers,
            key=lambda p: (
                dino_cad_sims[p.spec.stencil_value]
                + 0.4 * geo_cues[p.spec.stencil_value].edge_support
                + 2.0 * max(depth_rels.get(p.spec.stencil_value, 0.0), 0.0)
            ),
            reverse=True,
        )
        top_peers = peers_ranked[: min(2, len(peers_ranked))]
        rtok_i, m_i = real_grids[sv]
        sims: List[float] = []
        for p in top_peers:
            rtok_j, _ = real_grids[p.spec.stencil_value]
            # Fasteners (hex bolts/washers) can be rotated on their thread; check 90-deg rotations
            # and also orderless foreground patch-bag similarity for arbitrary angles (e.g. 45 deg).
            best_rot_sim = -1.0
            _, vec_i = compute_masked_dino_similarity(rtok_i, rtok_i, m_i)
            _, vec_j = compute_masked_dino_similarity(rtok_j, rtok_j, m_i)
            bag_sim = float((vec_i * vec_j).sum().item())
            for k_rot in range(4):
                rot_i = torch.rot90(rtok_i, k=k_rot, dims=(0, 1)) if k_rot > 0 else rtok_i
                rot_m = np.rot90(m_i, k=k_rot) if k_rot > 0 else m_i
                s_val, _ = compute_masked_dino_similarity(rtok_j, rot_i, rot_m)
                if s_val > best_rot_sim:
                    best_rot_sim = s_val
            sims.append(max(best_rot_sim, bag_sim))
        dino_sib_sims[sv] = float(np.mean(sims))

    # Fuse multi-signal evidence for each visible part
    visible_results: List[PartInspectionResult] = []
    inv_scale = 1.0 / scale_to_full

    for reg in visible_regs:
        sv = reg.spec.stencil_value
        cue = geo_cues[sv]
        d_rel = depth_rels.get(sv, 0.0)
        d_cad = dino_cad_sims.get(sv, 0.0)
        d_sib = dino_sib_sims.get(sv)

        edge_n = _clip01((cue.edge_support - 0.30) / 0.55)
        det_n = _clip01((cue.detail_snr - 1.8) / 5.2)

        if reg.is_panel:
            if cfg.use_foundation_models:
                dino_n = _clip01((d_cad - 0.30) / 0.45)
                score = 0.50 * dino_n + 0.50 * edge_n
            else:
                score = edge_n
            cat = "structural_panel"
        else:
            cat = "fastener_or_detail"
            if cfg.use_foundation_models:
                dino_n = _clip01((d_cad - 0.22) / 0.40)
                sib_n = _clip01(((d_sib if d_sib is not None else d_cad) - 0.42) / 0.38)
                depth_n = _clip01((d_rel + 0.015) / 0.055)

                # Silhouette-edge parts jut out into the background so support-plane depth isn't meaningful
                if reg.exterior_contact_frac > 0.20:
                    w_dino = 0.42 if d_sib is None else 0.28
                    w_sib = 0.0 if d_sib is None else 0.24
                    score = w_dino * dino_n + w_sib * sib_n + 0.30 * edge_n + 0.18 * det_n
                else:
                    if d_sib is not None:
                        score = (
                            0.24 * dino_n
                            + 0.28 * sib_n
                            + 0.22 * depth_n
                            + 0.12 * edge_n
                            + 0.14 * det_n
                        )
                    else:
                        score = (
                            0.38 * dino_n
                            + 0.26 * depth_n
                            + 0.20 * edge_n
                            + 0.16 * det_n
                        )

                # Suppress false positives where surface is flat paint or recessed hole with weak DINOv2 match
                if d_sib is not None and d_sib < 0.62 and d_rel <= 0.025 and not (cue.detail_snr >= 14.0 and d_rel > -0.025 and d_cad >= 0.42):
                    score *= 0.72
                if cue.detail_snr < 2.5 and d_cad < 0.35:
                    score *= 0.65
                if cue.edge_support < 0.35 and cue.detail_snr < 2.5:
                    score *= 0.55
            else:
                score = 0.45 * edge_n + 0.55 * det_n

        score = _clip01(score)
        status = PRESENT if score >= cfg.presence_threshold else ABSENT
        margin = abs(score - cfg.presence_threshold)
        n_eff = max(6.0, float(np.pi * max(reg.diameter, 12.0)) / (5.0 + 2.0 * blur_sigma_px))
        score_se = float(np.sqrt(max(cue.edge_support * (1.0 - cue.edge_support), 0.04) / n_eff))
        band = max(cfg.low_conf_margin, 1.35 * score_se)
        conf_band = "low" if margin < band else "high"
        # Map presence probability directly and invert for absent confidence
        display_conf = score if status == PRESENT else (1.0 - score)

        reasons: List[str] = []
        if status == PRESENT:
            reasons.append(f"CAD/DINOv2 match={d_cad:.2f}")
            if d_sib is not None:
                reasons.append(f"sibling match={d_sib:.2f}")
            if not reg.is_panel and reg.exterior_contact_frac <= 0.20:
                reasons.append(f"3D relief={d_rel:+.3f}")
            reasons.append(f"edge={cue.edge_support:.2f}")
        else:
            if d_cad < 0.30:
                reasons.append("low CAD semantic match")
            if d_sib is not None and d_sib < 0.60:
                reasons.append(f"diverges from intact siblings ({d_sib:.2f})")
            if d_rel <= 0.022 and reg.exterior_contact_frac <= 0.20:
                reasons.append(f"flat/recessed surface relief ({d_rel:+.3f})")
            if cue.detail_snr < 3.0:
                reasons.append(f"low surface detail ({cue.detail_snr:.1f}x noise)")

        x1, y1, x2, y2 = reg.bbox_xyxy
        dx, dy = cue.local_offset_xy
        bbox_full = (
            int(round((x1 + dx) * inv_scale)),
            int(round((y1 + dy) * inv_scale)),
            int(round((x2 + dx) * inv_scale)),
            int(round((y2 + dy) * inv_scale)),
        )

        visible_results.append(
            PartInspectionResult(
                name=reg.spec.name,
                stencil_value=sv,
                visible_in_cad=True,
                status=status,
                confidence=round(display_conf, 4),
                confidence_band=conf_band,
                reason="; ".join(reasons),
                category=cat,
                bbox_xyxy=bbox_full,
                visible_px=reg.clean_px,
                raw_px=reg.raw_px,
                support_stencil=reg.support_stencil,
                scores={
                    "presence_score": round(score, 4),
                    "dino_cad": round(d_cad, 4),
                    "dino_sibling": round(d_sib, 4) if d_sib is not None else -1.0,
                    "depth_relief": round(d_rel, 4),
                    "edge_support": round(cue.edge_support, 4),
                    "detail_snr": round(cue.detail_snr, 3),
                    "score_se": round(score_se, 4),
                },
            )
        )

    unlisted: List[Dict[str, Any]] = []
    if cfg.check_unlisted:
        unlisted = _detect_unlisted_panel_anomalies(
            cad_aligned=cad_aligned,
            real_mag=real_mag,
            stencil_aligned=stencil_aligned,
            regions=regions,
            geo_cues=geo_cues,
            noise_floor=noise_floor,
            depth_norm=depth_norm,
            scale_to_full=scale_to_full,
        )

    all_results = visible_results + occluded_results
    all_results.sort(key=lambda r: r.stencil_value)
    return all_results, geo_cues, {
        "blur_sigma_px": blur_sigma_px,
        "unlisted_anomalies": unlisted,
        "depth_rels": depth_rels,
    }
