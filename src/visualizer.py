"""Builds side-by-side CAD and photo inspection figures with TrueType typography."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import ABSENT, PRESENT, PS2_MISPLACED, PS2_WRONG_SIZE, InspectionReport, PartInspectionResult
from .mask_processor import PartRegion


GREEN_BGR = (58, 138, 46)
RED_BGR = (44, 48, 198)
AMBER_BGR = (24, 128, 212)
VIOLET_BGR = (158, 56, 138)
SLATE_BGR = (88, 96, 108)

HEX_INK = "#0F172A"
HEX_MUTED = "#475569"
HEX_RULE = "#CBD5E1"
HEX_DARK_RULE = "#1E293B"
HEX_GREEN = "#166534"
HEX_GREEN_BG = "#F0FDF4"
HEX_RED = "#991B1B"
HEX_RED_BG = "#FEF2F2"
HEX_AMBER = "#92400E"
HEX_AMBER_BG = "#FFFBEB"
HEX_VIOLET = "#6B21A8"


def _ttf(size: int, kind: str = "sans"):
    table = {
        "serif_b": ["C:/Windows/Fonts/georgiab.ttf", "C:/Windows/Fonts/timesbd.ttf"],
        "serif": ["C:/Windows/Fonts/georgia.ttf", "C:/Windows/Fonts/times.ttf"],
        "sans_b": ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"],
        "sans": ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"],
        "mono": ["C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/cour.ttf"],
        "mono_b": ["C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/courbd.ttf"],
    }
    for cand in table.get(kind, table["sans"]):
        if Path(cand).exists():
            return ImageFont.truetype(cand, size)
    return ImageFont.load_default()


def _text_w(draw: ImageDraw.ImageDraw, txt: str, font) -> int:
    box = draw.textbbox((0, 0), txt, font=font)
    return int(box[2] - box[0])


def _draw_dashed_contours(img: np.ndarray, contours, color, thickness: int = 3, dash: int = 12) -> None:
    for cnt in contours:
        pts = cnt.reshape(-1, 2)
        if len(pts) < 2:
            continue
        acc = 0.0
        draw = True
        for i in range(len(pts)):
            p1 = pts[i]
            p2 = pts[(i + 1) % len(pts)]
            seg_len = float(np.hypot(*(p2 - p1)))
            if draw:
                cv2.line(img, tuple(p1), tuple(p2), color, thickness, cv2.LINE_AA)
            acc += seg_len
            if acc >= dash:
                draw = not draw
                acc = 0.0


def _draw_hatched_fill(img: np.ndarray, mask: np.ndarray, color, alpha: float = 0.28, step: int = 10) -> None:
    h, w = img.shape[:2]
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return
    overlay = img.copy()
    hatch = np.zeros((h, w), dtype=np.uint8)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    for d in range(x1 - (y2 - y1), x2 + (y2 - y1), step):
        cv2.line(hatch, (d, y1), (d + (y2 - y1), y2), 1, 2)
    sel = (mask > 0) & (hatch > 0)
    overlay[sel] = color
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0, dst=img)


def _resolve_tag_box(
    h: int,
    w: int,
    text: str,
    anchor_xy: Tuple[int, int],
    occupied: List[Tuple[int, int, int, int]],
    font_scale: float = 0.50,
) -> Tuple[int, int, int, int]:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, 2)
    bw, bh = tw + 12, th + 10
    pad = 4

    ax, ay = anchor_xy
    candidates: List[Tuple[int, int]] = []
    for dist in (22, 42, 64, 88, 112):
        candidates.extend([
            (ax - bw // 2, ay - bh - dist // 2),
            (ax - bw // 2, ay + dist // 2),
            (ax + dist, ay - bh // 2),
            (ax - bw - dist, ay - bh // 2),
            (ax + dist, ay - bh - dist // 2),
            (ax - bw - dist, ay - bh - dist // 2),
            (ax + dist, ay + dist // 2),
            (ax - bw - dist, ay + dist // 2),
        ])

    chosen = None
    for cx, cy in candidates:
        cx = max(6, min(w - bw - 6, int(cx)))
        cy = max(6, min(h - bh - 6, int(cy)))
        box = (cx - pad, cy - pad, cx + bw + pad, cy + bh + pad)
        if not any(
            not (box[2] <= ob[0] or box[0] >= ob[2] or box[3] <= ob[1] or box[1] >= ob[3])
            for ob in occupied
        ):
            chosen = (cx, cy, cx + bw, cy + bh)
            break
    if chosen is None:
        cx = max(6, min(w - bw - 6, ax - bw // 2))
        cy = max(6, min(h - bh - 6, ay - bh - 24))
        chosen = (cx, cy, cx + bw, cy + bh)

    occupied.append((chosen[0] - pad, chosen[1] - pad, chosen[2] + pad, chosen[3] + pad))
    return chosen


def _crop_to_assembly(
    img: np.ndarray,
    assembly_mask: np.ndarray,
    pad_frac: float = 0.14,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    h, w = img.shape[:2]
    ys, xs = np.where(assembly_mask > 0)
    if len(xs) == 0:
        return img.copy(), (0, 0, w, h)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    px = max(int((x2 - x1) * pad_frac), 30)
    py = max(int((y2 - y1) * pad_frac), 30)
    cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
    cx2, cy2 = min(w, x2 + px), min(h, y2 + py)
    return img[cy1:cy2, cx1:cx2].copy(), (cx1, cy1, cx2, cy2)


def _annotate_view(
    base_bgr: np.ndarray,
    regions: Dict[int, PartRegion],
    results: List[PartInspectionResult],
    offsets: Dict[int, Tuple[int, int]],
    show_present: bool,
    show_absent: bool,
    crop_box: Tuple[int, int, int, int],
    is_real_view: bool,
    unlisted_anomalies: Optional[List[dict]] = None,
) -> np.ndarray:
    cx1, cy1, cx2, cy2 = crop_box
    canvas = base_bgr[cy1:cy2, cx1:cx2].copy()
    ch, cw = canvas.shape[:2]
    occupied: List[Tuple[int, int, int, int]] = []
    pending_tags: List[Tuple[int, str, Tuple[int, int], Tuple[int, int, int]]] = []

    ordered = sorted(
        [r for r in results if r.visible_in_cad and r.stencil_value in regions],
        key=lambda r: (0 if r.category == "structural_panel" else 1, r.stencil_value),
    )

    for r in ordered:
        reg = regions[r.stencil_value]
        if reg.mask is None:
            continue
        if r.status == PRESENT and not show_present:
            continue
        if r.status == ABSENT and not show_absent:
            continue

        m_crop = reg.mask[cy1:cy2, cx1:cx2].copy()
        dx, dy = offsets.get(r.stencil_value, (0, 0)) if is_real_view else (0, 0)
        if dx != 0 or dy != 0:
            m_crop = cv2.warpAffine(m_crop, np.float32([[1, 0, dx], [0, 1, dy]]), (cw, ch), flags=cv2.INTER_NEAREST)

        cnts, _ = cv2.findContours(m_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue

        if r.status == ABSENT:
            _draw_hatched_fill(canvas, m_crop, RED_BGR, alpha=0.30, step=9)
            _draw_dashed_contours(canvas, cnts, RED_BGR, thickness=3, dash=10)
            tag_color = RED_BGR
            label = f"ID {r.stencil_value} MISSING"
            priority = 0
        else:
            thick = 2 if r.category == "structural_panel" else 3
            color = GREEN_BGR
            priority = 2
            label = f"ID {r.stencil_value}"
            if is_real_view and r.ps2_status in (PS2_MISPLACED, PS2_WRONG_SIZE):
                color = AMBER_BGR
                label = f"ID {r.stencil_value} {r.ps2_status}"
                priority = 1
            if r.category != "structural_panel":
                ov = canvas.copy()
                ov[m_crop > 0] = color
                cv2.addWeighted(ov, 0.14, canvas, 0.86, 0.0, dst=canvas)
            cv2.drawContours(canvas, cnts, -1, color, thick, cv2.LINE_AA)
            tag_color = color

        if r.category != "structural_panel" or r.status == ABSENT:
            if r.confidence_band == "low" and not label.endswith("?"):
                label = f"{label} ?"
            ys, xs = np.where(m_crop > 0)
            if len(xs) > 0:
                ax, ay = int(xs.mean()), int(ys.mean())
                pending_tags.append((priority, label, (ax, ay), tag_color))

    if is_real_view and show_present and unlisted_anomalies:
        for idx_u, anom in enumerate(unlisted_anomalies, start=1):
            bx1, by1, bx2, by2 = anom.get("bbox_work", [0, 0, 0, 0])
            rx1, ry1, rx2, ry2 = bx1 - cx1, by1 - cy1, bx2 - cx1, by2 - cy1
            if rx2 <= 0 or ry2 <= 0 or rx1 >= cw or ry1 >= ch:
                continue
            pts = np.array([[[rx1, ry1]], [[rx2, ry1]], [[rx2, ry2]], [[rx1, ry2]]], dtype=np.int32)
            _draw_dashed_contours(canvas, [pts], VIOLET_BGR, thickness=3, dash=9)
            pending_tags.append((1, f"UNLISTED #{idx_u} ?", ((rx1 + rx2) // 2, (ry1 + ry2) // 2), VIOLET_BGR))

    # Pass 2: compute tag boxes first, draw all leader lines in 2A, then draw badges/text in 2B
    resolved_tags: List[Tuple[Tuple[int, int, int, int], str, Tuple[int, int], Tuple[int, int, int]]] = []
    for _, label, anchor_xy, tag_color in sorted(pending_tags, key=lambda item: item[0]):
        chosen = _resolve_tag_box(ch, cw, label, anchor_xy, occupied, font_scale=0.50)
        resolved_tags.append((chosen, label, anchor_xy, tag_color))

    for chosen, _, anchor_xy, tag_color in resolved_tags:
        x1, y1, x2, y2 = chosen
        ax, ay = anchor_xy
        tcx, tcy = (x1 + x2) // 2, (y1 + y2) // 2
        if np.hypot(tcx - ax, tcy - ay) > 18:
            cv2.line(canvas, (ax, ay), (tcx, tcy), (20, 20, 20), 4, cv2.LINE_AA)
            cv2.line(canvas, (ax, ay), (tcx, tcy), tag_color, 2, cv2.LINE_AA)
            cv2.circle(canvas, (ax, ay), 3, tag_color, -1, cv2.LINE_AA)

    for chosen, label, _, tag_color in resolved_tags:
        x1, y1, x2, y2 = chosen
        cv2.rectangle(canvas, (x1, y1), (x2, y2), tag_color, -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (245, 247, 250), 1)
        cv2.putText(canvas, label, (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)

    return canvas


def _resize_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    tw = max(1, int(round(w * (target_h / float(h)))))
    return cv2.resize(img, (tw, target_h), interpolation=cv2.INTER_AREA)


def _bgr_to_pil(img_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def render_submission_visuals(
    out_dir: str | Path,
    report: InspectionReport,
    cad_work: np.ndarray,
    real_work: np.ndarray,
    stencil_aligned: np.ndarray,
    regions: Dict[int, PartRegion],
    offsets: Dict[int, Tuple[int, int]],
    unlisted_anomalies: Optional[List[dict]] = None,
) -> Dict[str, str]:
    """Render side-by-side CAD/photo inspection plates and evidence crops with crisp paper styling."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = report.sample_id

    _, crop_box = _crop_to_assembly(real_work, (stencil_aligned > 0).astype(np.uint8), pad_frac=0.12)

    cad_both = _annotate_view(cad_work, regions, report.parts, offsets, True, True, crop_box, is_real_view=False)
    real_both = _annotate_view(
        real_work,
        regions,
        report.parts,
        offsets,
        True,
        True,
        crop_box,
        is_real_view=True,
        unlisted_anomalies=unlisted_anomalies,
    )
    real_absent = _annotate_view(real_work, regions, report.parts, offsets, False, True, crop_box, is_real_view=True)
    cad_absent = _annotate_view(cad_work, regions, report.parts, offsets, False, True, crop_box, is_real_view=False)

    p_cad = out / f"{stem}_cad_annotated.jpg"
    p_real = out / f"{stem}_real_annotated.jpg"
    p_abs = out / f"{stem}_absent_only.jpg"
    cv2.imwrite(str(p_cad), cad_both, [cv2.IMWRITE_JPEG_QUALITY, 94])
    cv2.imwrite(str(p_real), real_both, [cv2.IMWRITE_JPEG_QUALITY, 94])

    abs_parts = [r for r in report.parts if r.visible_in_cad and r.status == ABSENT]
    h_std = 620
    abs_pair = np.hstack([_resize_to_height(cad_absent, h_std), np.full((h_std, 12, 3), 255, np.uint8), _resize_to_height(real_absent, h_std)])
    cv2.imwrite(str(p_abs), abs_pair, [cv2.IMWRITE_JPEG_QUALITY, 94])

    # Build pure white publication figure plate using TrueType typography
    panel_h = 650
    cad_r = _resize_to_height(cad_both, panel_h)
    real_r = _resize_to_height(real_both, panel_h)
    img_w = cad_r.shape[1] + 18 + real_r.shape[1]
    pad_x = 24
    W = img_w + 2 * pad_x

    n_abs = report.summary.get("absent", 0)
    n_pres = report.summary.get("present", 0)
    n_occ = report.summary.get("not_visible", 0)
    n_unl = len(unlisted_anomalies) if unlisted_anomalies else 0
    n_ps2_issue = report.ps2_summary.get(PS2_MISPLACED, 0) + report.ps2_summary.get(PS2_WRONG_SIZE, 0)
    ps2_ok = report.ps2_summary.get("OK", 0)

    ps2_issues = [
        r for r in report.parts
        if r.visible_in_cad and r.status == PRESENT and r.ps2_status in (PS2_MISPLACED, PS2_WRONG_SIZE)
    ]
    evidence_items = [(r, HEX_RED, "ABSENT") for r in abs_parts] + [(r, HEX_AMBER, r.ps2_status or "MISPLACED") for r in ps2_issues]

    vis_parts = sorted(
        [r for r in report.parts if r.visible_in_cad],
        key=lambda r: (0 if r.status == ABSENT else (1 if r.ps2_status in (PS2_MISPLACED, PS2_WRONG_SIZE) else 2), r.stencil_value),
    )
    rows_per_col = (len(vis_parts) + 1) // 2

    hdr_h = 104
    sub_h = 34
    ev_h = 196 if evidence_items else 0
    row_h = 26
    inv_top = 44
    unl_h = 26 if unlisted_anomalies else 0
    inv_bot = 36 + unl_h
    inv_h = max(120, inv_top + rows_per_col * row_h + inv_bot)
    total_h = 16 + hdr_h + sub_h + panel_h + 12 + ev_h + inv_h + 16

    canvas = Image.new("RGB", (W, total_h), "#FFFFFF")
    draw = ImageDraw.Draw(canvas)

    f_title = _ttf(24, "sans_b")
    f_meta = _ttf(15, "sans")
    f_leg = _ttf(13, "sans")
    f_sub = _ttf(15, "sans_b")
    f_badge = _ttf(15, "sans_b")
    f_mono = _ttf(14, "mono")
    f_mono_sm = _ttf(13, "mono")
    f_note = _ttf(13, "sans")

    y = 18
    # Booktabs header rule
    draw.line([(pad_x, y), (W - pad_x, y)], fill=HEX_DARK_RULE, width=2)
    y += 12

    if n_abs > 0:
        v_txt, v_fg, v_bg = f"FAIL : {n_abs} PART(S) ABSENT", HEX_RED, HEX_RED_BG
    elif n_ps2_issue > 0:
        v_txt, v_fg, v_bg = f"PS1 PASS  |  {n_ps2_issue} PS2 MISPLACED", HEX_AMBER, HEX_AMBER_BG
    else:
        v_txt, v_fg, v_bg = "PASS : ALL VISIBLE PRESENT", HEX_GREEN, HEX_GREEN_BG

    vw = _text_w(draw, v_txt, f_badge)
    vx1 = W - pad_x - vw - 28
    draw.rectangle([vx1, y, W - pad_x, y + 34], fill=v_bg, outline=v_fg, width=2)
    draw.text((vx1 + 14, y + 7), v_txt, fill=v_fg, font=f_badge)

    draw.text((pad_x, y + 2), f"Inspection Plate  |  {report.sample_id}", fill=HEX_INK, font=f_title)

    ps2_str = f"PS2: {n_ps2_issue} displaced" if n_ps2_issue > 0 else (f"PS2: {ps2_ok} ok" if ps2_ok > 0 else "PS2: unpaired")
    unl_str = f"  |  Unlisted: {n_unl}" if n_unl > 0 else ""
    meta_str = f"Visible: {n_pres + n_abs}   Present: {n_pres}   Absent: {n_abs}   Occluded: {n_occ}   |   {ps2_str}{unl_str}"
    draw.text((pad_x, y + 36), meta_str, fill=HEX_MUTED, font=f_meta)

    # Compact inline legend bar
    leg_items = [
        ("#3A8A2E", "Present"),
        ("#C6302C", "Absent"),
        ("#D48018", "PS2 Displaced / Size"),
        ("#8A389E", "UNLISTED = Hardware absent in CAD"),
        (None, "[?] = Borderline uncertainty"),
    ]
    lx = pad_x
    ly = y + 66
    for sw_col, lbl in leg_items:
        if sw_col:
            draw.ellipse([lx, ly + 3, lx + 10, ly + 13], fill=sw_col)
            draw.text((lx + 15, ly), lbl, fill=HEX_MUTED, font=f_leg)
            lx += 28 + _text_w(draw, lbl, f_leg)
        else:
            draw.text((lx, ly), lbl, fill=HEX_MUTED, font=f_leg)
            lx += 16 + _text_w(draw, lbl, f_leg)

    y = 18 + hdr_h
    draw.line([(pad_x, y), (W - pad_x, y)], fill=HEX_RULE, width=1)
    y += 8

    # Sub-figure panel titles (a) / (b)
    right_x = pad_x + cad_r.shape[1] + 18
    draw.text((pad_x, y), "(a) Registered CAD Model & Stencil Contours", fill=HEX_INK, font=f_sub)
    draw.text((right_x, y), "(b) Physical Assembly Check (Aligned Coordinate Frame)", fill=HEX_INK, font=f_sub)
    y += sub_h - 8

    # Paste high-res inspection views with crisp 1px borders
    canvas.paste(_bgr_to_pil(cad_r), (pad_x, y))
    draw.rectangle([pad_x, y, pad_x + cad_r.shape[1], y + panel_h], outline=HEX_RULE, width=1)
    canvas.paste(_bgr_to_pil(real_r), (right_x, y))
    draw.rectangle([right_x, y, right_x + real_r.shape[1], y + panel_h], outline=HEX_RULE, width=1)
    y += panel_h + 14

    # (c) Evidence close-up strip
    if evidence_items:
        draw.line([(pad_x, y), (W - pad_x, y)], fill=HEX_RULE, width=1)
        y += 8
        if abs_parts and ps2_issues:
            ev_hdr, ev_col = "(c) Defect & Pose Evidence Close-Ups (Absent & PS2 Anomalies: CAD vs. Real)", HEX_RED
        elif abs_parts:
            ev_hdr, ev_col = "(c) Missing Component Verification Close-Ups (CAD vs. Real)", HEX_RED
        else:
            ev_hdr, ev_col = "(c) PS2 Pose & Location Deviation Close-Ups (CAD vs. Real)", HEX_AMBER
        draw.text((pad_x, y), ev_hdr, fill=ev_col, font=f_sub)
        x_cur = pad_x
        ch_crop, cw_crop = cad_work.shape[:2]
        tile_y = y + 28
        for r, frame_hex, tag_lbl in evidence_items[:4]:
            reg = regions[r.stencil_value]
            if reg.bbox_xyxy is None:
                continue
            bx1, by1, bx2, by2 = reg.bbox_xyxy
            dx, dy = offsets.get(r.stencil_value, (0, 0))
            side = max(int(max(bx2 - bx1, by2 - by1) * 1.7), 90)
            cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
            x0, y0 = max(0, min(cw_crop - side, cx - side // 2)), max(0, min(ch_crop - side, cy - side // 2))
            x1, y1 = min(cw_crop, x0 + side), min(ch_crop, y0 + side)
            rx0, ry0 = max(0, min(cw_crop - (x1 - x0), x0 + dx)), max(0, min(ch_crop - (y1 - y0), y0 + dy))

            c_tile = cv2.resize(cad_work[y0:y1, x0:x1], (128, 128))
            r_tile = cv2.resize(real_work[ry0:ry0 + (y1 - y0), rx0:rx0 + (x1 - x0)], (128, 128))
            pair_w = 128 + 6 + 128
            if x_cur + max(pair_w, 320) + pad_x > W:
                break
            canvas.paste(_bgr_to_pil(c_tile), (x_cur, tile_y))
            draw.rectangle([x_cur, tile_y, x_cur + 128, tile_y + 128], outline=HEX_RULE, width=1)
            canvas.paste(_bgr_to_pil(r_tile), (x_cur + 134, tile_y))
            draw.rectangle([x_cur + 134, tile_y, x_cur + 262, tile_y + 128], outline=frame_hex, width=2)
            short_name = r.name if len(r.name) <= 22 else r.name[:11] + ".." + r.name[-9:]
            draw.text((x_cur, tile_y + 135), f"ID {r.stencil_value} {short_name} [{tag_lbl}]", fill=HEX_INK, font=f_mono_sm)
            x_cur += max(pair_w, 320) + 30
        y += ev_h - 8

    # (d) Booktabs Visible Component Inventory
    draw.line([(pad_x, y), (W - pad_x, y)], fill=HEX_DARK_RULE, width=2)
    y += 10
    draw.text((pad_x, y), "Visible Component Inventory (Defects First)", fill=HEX_INK, font=f_sub)
    y += 28
    draw.line([(pad_x, y), (W - pad_x, y)], fill=HEX_RULE, width=1)
    y += 8

    col_w = (W - 2 * pad_x) // 2
    for idx, r in enumerate(vis_parts):
        col = idx // rows_per_col
        row = idx % rows_per_col
        tx = pad_x + col * col_w
        ty = y + row * row_h
        if r.status == ABSENT:
            dot_col, st_txt = HEX_RED, f"ABSENT  ({r.confidence:.2f})"
        elif r.ps2_status in (PS2_MISPLACED, PS2_WRONG_SIZE):
            dot_col, st_txt = HEX_AMBER, f"PRESENT ({r.confidence:.2f}) | PS2:{r.ps2_status}"
        else:
            ps2_t = f" | PS2:{r.ps2_status}" if r.ps2_status and r.ps2_status != "CANNOT_JUDGE" else ""
            dot_col, st_txt = HEX_GREEN, f"PRESENT ({r.confidence:.2f}){ps2_t}"
        draw.ellipse([tx, ty + 5, tx + 8, ty + 13], fill=dot_col)
        sname = r.name if len(r.name) <= 28 else r.name[:14] + "..." + r.name[-11:]
        draw.text((tx + 16, ty), f"#{r.stencil_value:02d} {sname:<29s} {st_txt}", fill=HEX_INK, font=f_mono)

    y += rows_per_col * row_h + 6
    if unlisted_anomalies:
        a0 = unlisted_anomalies[0]
        bx1, by1, bx2, by2 = a0.get("bbox_xyxy", [0, 0, 0, 0])
        snr = float(a0.get("detail_snr", 0.0))
        dz = float(a0.get("depth_jump", 0.0))
        draw.ellipse([pad_x, y + 5, pad_x + 8, y + 13], fill=HEX_VIOLET)
        unl_msg = (
            f"UNLISTED #1 ? at [{bx1}, {by1}, {bx2}, {by2}]: "
            f"Physical inner-wall hardware absent from CAD/mask ({snr:.1f}x noise, |dz|={dz:.2f}; flagged for BOM check)"
        )
        draw.text((pad_x + 16, y), unl_msg, fill=HEX_VIOLET, font=f_note)
        y += 24

    occ_names = [f"#{r.stencil_value} {r.name}" for r in report.parts if not r.visible_in_cad]
    base_occ = f"Occluded behind front plates ({len(occ_names)} parts): "
    shown_tokens: List[str] = []
    for tok in occ_names[:6]:
        cand = base_occ + ", ".join(shown_tokens + [tok]) + f", ... (+{len(occ_names) - len(shown_tokens) - 1} more)"
        if _text_w(draw, cand, f_note) > W - 2 * pad_x:
            break
        shown_tokens.append(tok)
    rem = len(occ_names) - len(shown_tokens)
    occ_line = base_occ + (", ".join(shown_tokens) if shown_tokens else "")
    if rem > 0:
        occ_line += (", " if shown_tokens else "") + f"... (+{rem} more)"
    draw.text((pad_x, y), occ_line, fill=HEX_MUTED, font=f_note)
    y += 24
    draw.line([(pad_x, y), (W - pad_x, y)], fill=HEX_DARK_RULE, width=2)

    p_panel = out / f"{stem}_submission_panel.png"
    canvas.save(p_panel, "PNG", compress_level=6)

    return {
        "submission_panel": str(p_panel),
        "cad_annotated": str(p_cad),
        "real_annotated": str(p_real),
        "absent_only": str(p_abs),
    }
