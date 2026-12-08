"""Color-invariant geometric cues: oriented edge ridge support and relative surface detail."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class GeometryCue:
    """Local geometric measurements for one CAD part in the real photograph."""

    edge_support: float  # Fraction of CAD outline backed by matching real edge [0, 1]
    boundary_snr: float  # Median gradient SNR perpendicular to CAD boundary
    detail_snr: float  # Interior gradient energy relative to body paint noise
    flat_paint_frac: float  # Fraction of interior pixels resembling flat uniform paint
    local_offset_xy: Tuple[int, int]  # Refined local (dx, dy) in working pixels
    local_rot_deg: float  # Best local in-plane angle (deg)
    local_scale: float  # Best local scale ratio


def compute_gradient_fields(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return smoothed grayscale, Sobel gradient magnitude, and (gx, gy) on BGR image."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.3)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    return gray, mag, np.stack([gx, gy], axis=-1)


def estimate_image_blur_sigma(bgr: np.ndarray) -> float:
    """Estimate directional edge blur width (px) from worst-axis gradient attenuation."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx0 = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy0 = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    reblur = cv2.GaussianBlur(gray, (0, 0), 2.0)
    gx1 = np.abs(cv2.Sobel(reblur, cv2.CV_32F, 1, 0, ksize=3))
    gy1 = np.abs(cv2.Sobel(reblur, cv2.CV_32F, 0, 1, ksize=3))
    ratios = []
    for g0, g1 in ((gx0, gx1), (gy0, gy1)):
        thresh = float(np.percentile(g0, 96))
        strong = g0 > max(thresh, 10.0)
        if int(strong.sum()) >= 50:
            ratios.append(float(np.median(g1[strong] / (g0[strong] + 1e-3))))
    if not ratios:
        return 0.8
    # Sharp step edge drops sharply upon sigma=2 reblur (ratio ~0.25 -> blur~0.5px); blurry edges stay high (ratio ~0.8 -> blur~2.5px)
    worst_ratio = max(ratios)
    return round(float(np.clip((worst_ratio - 0.18) * 3.8, 0.4, 4.0)), 2)


def estimate_surface_noise(grad_mag: np.ndarray, stencil_work: np.ndarray) -> float:
    """Calibrate background gradient noise on the largest structural assembly panel."""
    vals, counts = np.unique(stencil_work, return_counts=True)
    valid = vals > 0
    if not valid.any():
        return max(float(np.median(grad_mag)), 1.0)
    vals, counts = vals[valid], counts[valid]
    panel_sv = int(vals[np.argmax(counts)])
    panel_inner = cv2.erode((stencil_work == panel_sv).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    samples = grad_mag[panel_inner] if panel_inner.any() else grad_mag[stencil_work > 0]
    return max(float(np.median(samples)) if samples.size > 0 else 1.5, 1.0)


def measure_part_geometry(
    part_mask: np.ndarray,
    support_mask: np.ndarray,
    grad_mag: np.ndarray,
    grad_xy: np.ndarray,
    noise_floor: float,
    diameter: float,
    is_panel: bool,
    max_shift_px: int = 28,
    search_scale_rot: bool = False,
) -> GeometryCue:
    """Measure oriented CAD boundary alignment and interior surface detail locally."""
    h, w = part_mask.shape
    ys, xs = np.where(part_mask > 0)
    if len(xs) < 16:
        return GeometryCue(0.0, 0.0, 0.0, 1.0, (0, 0), 0.0, 1.0)

    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    margin = max_shift_px + 14
    rx1, ry1 = max(0, x1 - margin), max(0, y1 - margin)
    rx2, ry2 = min(w, x2 + margin + 1), min(h, y2 + margin + 1)

    m_roi = part_mask[ry1:ry2, rx1:rx2].astype(np.float32)
    sup_roi = support_mask[ry1:ry2, rx1:rx2]
    gmag_roi = grad_mag[ry1:ry2, rx1:rx2]
    gx_roi = grad_xy[ry1:ry2, rx1:rx2, 0]
    gy_roi = grad_xy[ry1:ry2, rx1:rx2, 1]
    rh, rw = m_roi.shape

    # Compute outward boundary normals on smoothed CAD mask
    ms = cv2.GaussianBlur(m_roi, (0, 0), 1.8)
    nx_map = cv2.Sobel(ms, cv2.CV_32F, 1, 0, ksize=3)
    ny_map = cv2.Sobel(ms, cv2.CV_32F, 0, 1, ksize=3)
    nn = np.hypot(nx_map, ny_map) + 1e-6
    nx_map /= nn
    ny_map /= nn

    perim = (m_roi > 0) & (cv2.erode(m_roi.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
    perim_sup = perim & (cv2.dilate(sup_roi.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    if int(perim_sup.sum()) >= 25:
        perim = perim_sup

    eys, exs = np.where(perim)
    if len(exs) < 12:
        return GeometryCue(0.0, 0.0, 0.0, 1.0, (0, 0), 0.0, 1.0)
    if len(exs) > 360:
        idx = np.linspace(0, len(exs) - 1, 360, dtype=int)
        eys, exs = eys[idx], exs[idx]

    cx_local = (x1 + x2) / 2.0 - rx1
    cy_local = (y1 + y2) / 2.0 - ry1
    px_rel = exs.astype(np.float32) - cx_local
    py_rel = eys.astype(np.float32) - cy_local
    nxs = nx_map[eys, exs]
    nys = ny_map[eys, exs]

    def eval_pose(dx: float, dy: float, ang_deg: float, sc: float, half_tol: int = 2) -> Tuple[float, float, float]:
        rad = np.deg2rad(ang_deg)
        ca, sa = float(np.cos(rad)), float(np.sin(rad))
        rx = cx_local + sc * (px_rel * ca - py_rel * sa) + dx
        ry = cy_local + sc * (px_rel * sa + py_rel * ca) + dy
        rnx = nxs * ca - nys * sa
        rny = nxs * sa + nys * ca

        best_resp = np.zeros(len(rx), dtype=np.float32)
        for t in range(-half_tol, half_tol + 1):
            sx = np.clip(np.round(rx + t * rnx).astype(int), 0, rw - 1)
            sy = np.clip(np.round(ry + t * rny).astype(int), 0, rh - 1)
            proj = np.abs(gx_roi[sy, sx] * rnx + gy_roi[sy, sx] * rny)
            best_resp = np.maximum(best_resp, proj)

        snr = best_resp / max(noise_floor, 1.0)
        cov = float((snr > 3.5).mean())
        cov_sharp = float((snr > 5.5).mean())
        med = float(np.median(snr))
        return cov, cov_sharp, med

    if is_panel:
        cov, _, med = eval_pose(0.0, 0.0, 0.0, 1.0)
        best_cov, best_med, best_off, best_ang, best_sc = cov, med, (0, 0), 0.0, 1.0
    else:
        step = max(2, max_shift_px // 6)
        best_cov, best_med, best_obj, best_off, best_ang, best_sc = -1.0, 0.0, -1.0, (0, 0), 0.0, 1.0
        for dy in range(-max_shift_px, max_shift_px + 1, step):
            for dx in range(-max_shift_px, max_shift_px + 1, step):
                cov, cov_s, med = eval_pose(float(dx), float(dy), 0.0, 1.0)
                obj = 0.55 * cov + 0.30 * cov_s + 0.15 * min(med / 18.0, 1.0) - 0.0015 * float(np.hypot(dx, dy))
                if obj > best_obj:
                    best_obj = obj
                    best_cov, best_med, best_off = cov, med, (dx, dy)

        # Step 2: Perspective-scale & rotation polish for PS1 within strict nominal bounds (0.92..1.08)
        if search_scale_rot:
            bx, by = best_off
            best_score_sr = best_obj
            ang_sc_cands = []
            for ang in (-15.0, -7.5, 0.0, 7.5, 15.0):
                for sc in (0.92, 1.0, 1.08):
                    cov, cov_s, med = eval_pose(float(bx), float(by), ang, sc, half_tol=2)
                    tie_pen = 0.015 * abs(sc - 1.0) + 0.001 * float(np.hypot(bx, by))
                    score_sr = 0.55 * cov + 0.30 * cov_s + 0.15 * min(med / 18.0, 1.0) - tie_pen
                    ang_sc_cands.append((score_sr, ang, sc))
            ang_sc_cands.sort(key=lambda t: t[0], reverse=True)
            # Snap (dx, dy) sharply onto true gradient crest without origin-pull bias inside search radius
            cands_ref = []
            for _, cand_ang, cand_sc in ang_sc_cands[:2]:
                for dy in range(max(-max_shift_px, by - 10), min(max_shift_px, by + 10) + 1, 2):
                    for dx in range(max(-max_shift_px, bx - 10), min(max_shift_px, bx + 10) + 1, 2):
                        cov2, cov2_s, med2 = eval_pose(float(dx), float(dy), cand_ang, cand_sc, half_tol=2)
                        _, c5_0, med0 = eval_pose(float(dx), float(dy), cand_ang, cand_sc, half_tol=0)
                        cands_ref.append((cov2, cov2_s, med2, c5_0, med0, dx, dy, cand_ang, cand_sc))
            if cands_ref:
                max_med0 = max((c[4] for c in cands_ref), default=1.0)
                best_sr_peak = -1.0
                for cov2, cov2_s, med2, c5_0, med0, dx, dy, cand_ang, cand_sc in cands_ref:
                    peak_rel = med0 / max(max_med0, 1.0)
                    tie_pen = 0.015 * abs(cand_sc - 1.0) + 0.00015 * float(np.hypot(dx, dy))
                    val = 0.45 * cov2 + 0.25 * c5_0 + 0.30 * peak_rel - tie_pen
                    if val > best_sr_peak and (cov2 >= best_cov - 0.04 or c5_0 >= 0.70):
                        best_sr_peak = val
                        best_cov, best_med, best_off, best_ang, best_sc = (
                            cov2,
                            med2,
                            (dx, dy),
                            cand_ang,
                            cand_sc,
                        )

            # Step 3: Sharp PS2 size check using both sharp coverage (snr > 5.5) and peak gradient ratio.
            # Requires clear gradient-peak + sharp-coverage improvement over [0.92, 1.0, 1.08] so 3D chamfers
            # inside intact hex nuts never trigger false WRONG_SIZE alarms.
            anchors = [best_off] if best_off == (0, 0) else [best_off, (0, 0)]
            tol_stats = [
                eval_pose(float(best_off[0]), float(best_off[1]), best_ang, sc_t, half_tol=0)
                for sc_t in (0.92, 1.0, 1.08)
            ]
            tol_max_c5 = max(t[1] for t in tol_stats)
            tol_max_med = max(t[2] for t in tol_stats)
            c5_nom = tol_stats[1][1]  # sc=1.0
            best_sz_score = 0.0
            best_ps2_sc = best_sc
            for ax, ay in anchors:
                for sc in (0.72, 0.78, 0.85, 1.16, 1.25):
                    _, c5, med1 = eval_pose(float(ax), float(ay), best_ang, sc, half_tol=0)
                    strong_cov_win = c5 >= tol_max_c5 + 0.18 and med1 >= tol_max_med * 1.5
                    strong_peak_win = med1 >= max(tol_max_med * 2.5, 10.0) and c5 >= c5_nom + 0.25
                    if c5 >= 0.85 and (strong_cov_win or strong_peak_win):
                        sz_val = c5 + 0.2 * min(med1 / max(tol_max_med, 1.0), 6.0)
                        if sz_val > best_sz_score:
                            best_sz_score = sz_val
                            best_ps2_sc = sc
            best_sc = best_ps2_sc

    # Measure interior texture energy at the refined local shift
    m_sh = cv2.warpAffine(
        m_roi.astype(np.uint8),
        np.float32([[1.0, 0.0, best_off[0]], [0.0, 1.0, best_off[1]]]),
        (rw, rh),
        flags=cv2.INTER_NEAREST,
    )
    erode_k = max(3, int(round(0.08 * diameter)) | 1)
    inner = cv2.erode(m_sh, np.ones((erode_k, erode_k), np.uint8)) > 0
    if int(inner.sum()) < 30:
        inner = m_sh > 0

    in_vals = gmag_roi[inner]
    detail_snr = float(in_vals.mean() / max(noise_floor, 1.0)) if in_vals.size > 0 else 0.0
    flat_frac = float((in_vals < 2.2 * noise_floor).mean()) if in_vals.size > 0 else 1.0

    return GeometryCue(
        edge_support=round(best_cov, 4),
        boundary_snr=round(best_med, 3),
        detail_snr=round(detail_snr, 3),
        flat_paint_frac=round(flat_frac, 4),
        local_offset_xy=best_off,
        local_rot_deg=round(best_ang, 2),
        local_scale=round(best_sc, 3),
    )
