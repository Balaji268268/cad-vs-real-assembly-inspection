"""CAD-to-Real frame alignment using oriented edge Chamfer distance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class AlignmentInfo:
    """Registration parameters and quality metrics in working resolution."""

    method: str
    matrix_2x3: np.ndarray
    identity_score: float
    aligned_score: float
    scale: float
    rotation_deg: float
    translation_xy: Tuple[float, float]


def _build_edge_field(
    cad_work: np.ndarray,
    real_work: np.ndarray,
    stencil_work: np.ndarray,
    scale: float = 0.5,
) -> Dict[str, np.ndarray]:
    """Compute oriented CAD contour points and Real edge distance transform."""
    wh, ww = real_work.shape[:2]
    sw, sh = max(int(round(ww * scale)), 64), max(int(round(wh * scale)), 64)

    fg_g = cv2.cvtColor(cv2.resize(cad_work, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_g = cv2.cvtColor(cv2.resize(real_work, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    bg_clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(bg_g).astype(np.float32)
    fg_m = cv2.resize((stencil_work > 0).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)

    fg_blur = cv2.GaussianBlur(fg_g, (3, 3), 0.8)
    fg_gx = cv2.Sobel(fg_blur, cv2.CV_32F, 1, 0, ksize=3)
    fg_gy = cv2.Sobel(fg_blur, cv2.CV_32F, 0, 1, ksize=3)
    fg_mag = np.hypot(fg_gx, fg_gy) * cv2.dilate(fg_m, np.ones((5, 5), np.uint8))

    active = fg_mag[fg_m > 0]
    thresh = float(np.percentile(active, 80)) if active.size > 0 else 10.0
    ys, xs = np.where(fg_mag > thresh)
    if len(xs) > 3500:
        idx = np.linspace(0, len(xs) - 1, 3500, dtype=int)
        xs, ys = xs[idx], ys[idx]

    fg_ux = fg_gx[ys, xs] / (fg_mag[ys, xs] + 1e-6)
    fg_uy = fg_gy[ys, xs] / (fg_mag[ys, xs] + 1e-6)

    bg_blur = cv2.GaussianBlur(bg_clahe, (3, 3), 0.8)
    bg_gx = cv2.Sobel(bg_blur, cv2.CV_32F, 1, 0, ksize=3)
    bg_gy = cv2.Sobel(bg_blur, cv2.CV_32F, 0, 1, ksize=3)
    bg_mag = np.hypot(bg_gx, bg_gy)

    bg_edges = cv2.Canny(bg_clahe.astype(np.uint8), 40, 120)
    dist_bg = cv2.distanceTransform(255 - bg_edges, cv2.DIST_L2, 3)

    b_ux = cv2.GaussianBlur((bg_gx / (bg_mag + 1e-6)) * (bg_mag > 15), (5, 5), 1.2)
    b_uy = cv2.GaussianBlur((bg_gy / (bg_mag + 1e-6)) * (bg_mag > 15), (5, 5), 1.2)
    bn = np.hypot(b_ux, b_uy) + 1e-6
    b_ux /= bn
    b_uy /= bn

    return {
        "scale": scale,
        "sw": sw,
        "sh": sh,
        "xs": xs,
        "ys": ys,
        "fg_ux": fg_ux,
        "fg_uy": fg_uy,
        "dist_bg": dist_bg,
        "b_ux": b_ux,
        "b_uy": b_uy,
    }


def _score_chamfer(ctx: Dict[str, np.ndarray], M_work: np.ndarray, sigma: float = 2.0) -> float:
    xs, ys = ctx["xs"], ctx["ys"]
    if len(xs) == 0:
        return 0.0
    s = float(ctx["scale"])
    M = M_work.copy()
    M[:, 2] *= s

    pts = np.stack([xs, ys, np.ones_like(xs)], axis=1).astype(np.float64)
    wp = (M @ pts.T).T
    wx = np.round(wp[:, 0]).astype(int)
    wy = np.round(wp[:, 1]).astype(int)

    sw, sh = int(ctx["sw"]), int(ctx["sh"])
    valid = (wx >= 0) & (wx < sw) & (wy >= 0) & (wy < sh)
    if valid.sum() < 0.60 * len(xs):
        return 0.0

    dirs = np.stack([ctx["fg_ux"][valid], ctx["fg_uy"][valid]], axis=1)
    wdirs = (M[:2, :2] @ dirs.T).T
    wdirs /= np.linalg.norm(wdirs, axis=1, keepdims=True) + 1e-6

    d = ctx["dist_bg"][wy[valid], wx[valid]]
    dot = np.abs(
        wdirs[:, 0] * ctx["b_ux"][wy[valid], wx[valid]]
        + wdirs[:, 1] * ctx["b_uy"][wy[valid], wx[valid]]
    )
    return float(np.mean(np.exp(-(d**2) / (2.0 * sigma**2)) * (0.30 + 0.70 * dot)))


def _coarse_edge_template_shift(
    cad_work: np.ndarray, real_work: np.ndarray, stencil_work: np.ndarray
) -> Optional[np.ndarray]:
    """Multi-scale edge correlation fallback when CAD and photo have a large shift/scale offset."""
    wh, ww = real_work.shape[:2]
    target_w = 320.0
    s = target_w / float(ww)
    sw, sh = int(round(ww * s)), int(round(wh * s))

    fg_g = cv2.cvtColor(cv2.resize(cad_work, (sw, sh)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_g = cv2.createCLAHE(2.5, (8, 8)).apply(
        cv2.cvtColor(cv2.resize(real_work, (sw, sh)), cv2.COLOR_BGR2GRAY)
    ).astype(np.float32)
    m_s = cv2.resize((stencil_work > 0).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)

    ys, xs = np.where(m_s > 0)
    if len(xs) < 20:
        return None
    x1, y1, x2, y2 = max(0, int(xs.min()) - 4), max(0, int(ys.min()) - 4), min(sw, int(xs.max()) + 4), min(sh, int(ys.max()) + 4)

    fg_e = np.hypot(cv2.Sobel(fg_g, cv2.CV_32F, 1, 0), cv2.Sobel(fg_g, cv2.CV_32F, 0, 1))
    fg_e *= cv2.dilate(m_s, np.ones((3, 3), np.uint8)).astype(np.float32)
    tpl0 = cv2.GaussianBlur(fg_e[y1:y2, x1:x2], (3, 3), 0.8)

    bg_e = np.hypot(cv2.Sobel(bg_g, cv2.CV_32F, 1, 0), cv2.Sobel(bg_g, cv2.CV_32F, 0, 1))
    bg_e = cv2.GaussianBlur(bg_e, (3, 3), 0.8)

    th0, tw0 = tpl0.shape
    src_cx, src_cy = (x1 + x2) / (2.0 * s), (y1 + y2) / (2.0 * s)
    best_corr = -1.0
    best_cfg = None

    for sc in (0.75, 0.88, 1.0, 1.12, 1.25):
        for ang in (-15.0, -7.5, 0.0, 7.5, 15.0):
            tw, th = max(int(tw0 * sc), 12), max(int(th0 * sc), 12)
            if tw >= sw - 4 or th >= sh - 4:
                continue
            R = cv2.getRotationMatrix2D((tw0 / 2.0, th0 / 2.0), ang, sc)
            R[0, 2] += (tw - tw0) / 2.0
            R[1, 2] += (th - th0) / 2.0
            tpl = cv2.warpAffine(tpl0, R, (tw, th), flags=cv2.INTER_LINEAR)
            if tpl.std() < 1e-4:
                continue
            res = cv2.matchTemplate(bg_e, tpl, cv2.TM_CCOEFF_NORMED)
            _, val, _, loc = cv2.minMaxLoc(res)
            if val > best_corr:
                best_corr = float(val)
                best_cfg = (sc, ang, (loc[0] + tw / 2.0) / s, (loc[1] + th / 2.0) / s)

    if best_cfg is None:
        return None
    sc, ang, dst_cx, dst_cy = best_cfg
    M = cv2.getRotationMatrix2D((src_cx, src_cy), ang, sc)
    M[0, 2] += dst_cx - src_cx
    M[1, 2] += dst_cy - src_cy
    return M.astype(np.float64)


def align_cad_to_real(
    cad_work: np.ndarray,
    real_work: np.ndarray,
    stencil_work: np.ndarray,
    enable: bool = True,
) -> AlignmentInfo:
    """Register CAD assembly onto the Real photograph via coarse-to-fine Chamfer optimization."""
    wh, ww = real_work.shape[:2]
    M_id = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    if not enable:
        return AlignmentInfo("disabled", M_id, 0.0, 0.0, 1.0, 0.0, (0.0, 0.0))

    ctx = _build_edge_field(cad_work, real_work, stencil_work, scale=0.5)
    id_score = _score_chamfer(ctx, M_id, sigma=2.0)
    M = M_id.copy()
    method = "identity"

    if id_score < 0.35:
        M_coarse = _coarse_edge_template_shift(cad_work, real_work, stencil_work)
        if M_coarse is not None:
            c_score = _score_chamfer(ctx, M_coarse, sigma=2.5)
            if c_score > id_score + 0.04:
                M = M_coarse
                method = "edge_template"

    cx, cy = ww / 2.0, wh / 2.0
    for sigma, st, ss, sr in [(3.0, 12.0, 0.015, 0.8), (2.0, 5.0, 0.006, 0.4), (1.2, 2.0, 0.003, 0.2)]:
        cur = _score_chamfer(ctx, M, sigma=sigma)
        for _ in range(6):
            improved = False
            for dx, dy, ds, dr in [
                (st, 0, 0, 0), (-st, 0, 0, 0), (0, st, 0, 0), (0, -st, 0, 0),
                (0, 0, ss, 0), (0, 0, -ss, 0), (0, 0, 0, sr), (0, 0, 0, -sr),
            ]:
                R = cv2.getRotationMatrix2D((cx, cy), dr, 1.0 + ds)
                R[:, 2] += [dx, dy]
                cand = (np.vstack([R, [0, 0, 1]]) @ np.vstack([M, [0, 0, 1]]))[:2]
                sc = _score_chamfer(ctx, cand, sigma=sigma)
                if sc > cur + 2e-4:
                    cur = sc
                    M = cand
                    improved = True
            if not improved:
                break

    aligned_score = _score_chamfer(ctx, M, sigma=2.0)
    if method == "identity" and (aligned_score - id_score) < 0.012:
        M = M_id
        aligned_score = id_score
        method = "identity_prealigned"
    else:
        method = f"{method}+chamfer"

    det = max(float(np.linalg.det(M[:2, :2])), 1e-8)
    scale = float(np.sqrt(det))
    rot_deg = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    return AlignmentInfo(
        method=method,
        matrix_2x3=M,
        identity_score=round(id_score, 4),
        aligned_score=round(aligned_score, 4),
        scale=round(scale, 4),
        rotation_deg=round(rot_deg, 3),
        translation_xy=(round(float(M[0, 2]), 2), round(float(M[1, 2]), 2)),
    )
