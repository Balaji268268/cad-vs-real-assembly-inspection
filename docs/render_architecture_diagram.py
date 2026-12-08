"""Generates a publication-style system schematic for Problem Statement 2."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps


NAVY = "#1B365D"
INK = "#111827"
BODY_INK = "#334155"
MUTED = "#64748B"
RULE = "#CBD5E1"
SLATE_BORDER = "#334155"
HEADER_TINT = "#F1F5F9"
GROUP_BG = "#F8FAFC"


def _font(size: int, style: str = "sans"):
    paths = {
        "serif_b": ["C:/Windows/Fonts/georgiab.ttf", "C:/Windows/Fonts/timesbd.ttf"],
        "serif": ["C:/Windows/Fonts/georgia.ttf", "C:/Windows/Fonts/times.ttf"],
        "sans_b": ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"],
        "sans": ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"],
        "mono": ["C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/cour.ttf"],
    }.get(style, ["C:/Windows/Fonts/segoeui.ttf"])
    for p in paths:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _dashed_rect(draw: ImageDraw.ImageDraw, xy, color="#94A3B8", dash=8, gap=6, width=1):
    x1, y1, x2, y2 = xy
    for (sx, sy), (ex, ey) in [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]:
        dx, dy = ex - sx, ey - sy
        dist = max(1.0, (dx * dx + dy * dy) ** 0.5)
        ux, uy = dx / dist, dy / dist
        cur = 0.0
        while cur < dist:
            nxt = min(dist, cur + dash)
            draw.line([(sx + ux * cur, sy + uy * cur), (sx + ux * nxt, sy + uy * nxt)], fill=color, width=width)
            cur += dash + gap


def _module(
    draw: ImageDraw.ImageDraw,
    xy,
    tag: str,
    title: str,
    lines: list[str],
    accent: str = NAVY,
):
    x1, y1, x2, y2 = xy
    # Crisp academic white module with top header band and left accent stripe
    draw.rectangle([x1, y1, x2, y2], fill="#FFFFFF", outline=SLATE_BORDER, width=2)
    draw.rectangle([x1 + 1, y1 + 1, x2 - 1, y1 + 34], fill=HEADER_TINT)
    draw.line([(x1, y1 + 34), (x2, y1 + 34)], fill=RULE, width=1)
    draw.rectangle([x1, y1, x1 + 5, y2], fill=accent)

    draw.text((x1 + 14, y1 + 9), f"{tag}  {title}", fill=INK, font=_font(15, "sans_b"))
    cy = y1 + 46
    f_body = _font(13, "sans")
    for ln in lines:
        draw.text((x1 + 14, cy), ln, fill=BODY_INK, font=f_body)
        cy += 21


def _connector(draw: ImageDraw.ImageDraw, points: list[tuple[int, int]], color=SLATE_BORDER, width=2):
    for i in range(len(points) - 1):
        draw.line([points[i], points[i + 1]], fill=color, width=width)
    x1, y1 = points[-2]
    x2, y2 = points[-1]
    if abs(x2 - x1) >= abs(y2 - y1):
        s = 8 if x2 > x1 else -8
        draw.polygon([(x2, y2), (x2 - s, y2 - 5), (x2 - s, y2 + 5)], fill=color)
    else:
        s = 8 if y2 > y1 else -8
        draw.polygon([(x2, y2), (x2 - 5, y2 - s), (x2 + 5, y2 - s)], fill=color)


def main() -> None:
    W, H = 1520, 660
    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    # Subtle stage enclosures replacing colored boxes
    draw.rectangle([28, 16, 368, 392], fill=GROUP_BG)
    _dashed_rect(draw, (28, 16, 368, 392), color="#94A3B8", width=1)
    draw.text((40, 24), "STAGE I : SENSING & CAD NOMINALS", fill=MUTED, font=_font(11, "sans_b"))

    draw.rectangle([396, 16, 1136, 392], fill=GROUP_BG)
    _dashed_rect(draw, (396, 16, 1136, 392), color="#94A3B8", width=1)
    draw.text((408, 24), "STAGE II : 6-DOF REGISTRATION, RE-PROJECTION & INSTANCE FIT", fill=MUTED, font=_font(11, "sans_b"))

    draw.rectangle([1164, 16, 1492, 392], fill=GROUP_BG)
    _dashed_rect(draw, (1164, 16, 1492, 392), color="#94A3B8", width=1)
    draw.text((1176, 24), "STAGE IV : QA OUTPUTS", fill=MUTED, font=_font(11, "sans_b"))

    # Modules cleanly aligned to an architectural grid
    _module(
        draw, (44, 52, 352, 200), "1A.", "Master 3D CAD & PMI",
        [
            "STEP / GLB assembly hierarchy",
            "Nominal datum & GD&T limits (mm)",
            "Fastener dimensions & pitch spec",
        ],
        accent="#475569",
    )
    _module(
        draw, (44, 224, 352, 372), "1B.", "Calibrated Sensor Capture",
        [
            "RGB-D / calibrated multi-view (K, D)",
            "ChArUco metric scale calibration",
            "Pre-check: directional blur & exposure",
        ],
        accent="#475569",
    )

    _module(
        draw, (414, 52, 744, 200), "2.", "Cross-Domain 6-DoF Pose",
        [
            "LightGlue / Efficient LoFTR keypoints",
            "FoundationPose + PnP/RANSAC + ICP",
            "Pose T_cam<-cad & residual covariance",
        ],
        accent=NAVY,
    )
    _module(
        draw, (414, 224, 744, 372), "3.", "Viewpoint Re-Projection",
        [
            "Render sub-part masks & Z at pose T",
            "Project hole bores & hex vertices",
            "Tag self-occluded parts CANNOT_JUDGE",
        ],
        accent=NAVY,
    )

    _module(
        draw, (782, 52, 1118, 200), "4A.", "PS1 Presence Verification",
        [
            "DINOv2 ViT-S/14 masked patch match",
            "Depth Anything V2 relief (+dz vs -dz)",
            "Absent parts short-circuit as MISSING",
        ],
        accent="#1E40AF",
    )
    _module(
        draw, (782, 224, 1118, 372), "4B.", "Prompted Instance Fit",
        [
            "SAM 2 / FastSAM prompted in 1.2x ROI",
            "Sub-pixel circle, hex flat & OBB fit",
            "Local offset (du, dv) & size ratio",
        ],
        accent="#1E40AF",
    )

    _module(
        draw, (1180, 52, 1476, 372), "6.", "Traceability & Audit",
        [
            "AR / CAD deviation inspection view",
            "Structured metrics (dx, dy, dz, OD)",
            "",
            "MES / QA JSON + CSV part logs",
            "Human review queue for",
            "CANNOT_JUDGE / low-SNR parts",
            "",
            "Hard-negative active learning loop",
        ],
        accent="#334155",
    )

    # Bottom wide Stage III: Metrology & Uncertainty Guard
    draw.rectangle([28, 424, 1492, 636], fill="#FFFFFF", outline=SLATE_BORDER, width=2)
    draw.rectangle([29, 425, 1491, 462], fill=HEADER_TINT)
    draw.line([(28, 462), (1492, 462)], fill=RULE, width=1)
    draw.rectangle([28, 424, 34, 636], fill=NAVY)
    draw.text(
        (46, 434),
        "5.  STAGE III : METRIC METROLOGY, JCGM 106 UNCERTAINTY BUDGET & CONFORMITY VERDICTS (CAD DATUM FRAME)",
        fill=INK,
        font=_font(15, "sans_b"),
    )

    f_lbl = _font(14, "sans_b")
    f_txt = _font(13, "sans")
    f_mono = _font(13, "mono")
    rows = [
        ("Location Check:", "Transform fitted part centroid and surface normal into CAD datum frame to measure positional drift (dx, dy, dz) in mm and yaw error dTheta."),
        ("Dimension Check:", "Back-project segmentation boundary onto datum plane to verify washer OD/ID, hex across-flats width (M8 vs M10), and slot spans."),
        ("Uncertainty Guard:", "Propagate pose covariance + depth noise into guard band w = k * u; return CANNOT_JUDGE when measured margin is narrower than w."),
        ("Decision States:", "[OK] Within tol - w   |   [MISSING] Failed PS1   |   [MISPLACED] Drift > tol   |   [WRONG_SIZE] Scale/dia > tol   |   [CANNOT_JUDGE] Occluded/noisy"),
    ]
    ry = 478
    for idx, (lbl, txt) in enumerate(rows):
        draw.text((48, ry), lbl, fill=NAVY, font=f_lbl)
        draw.text((205, ry), txt, fill=INK if idx == 3 else BODY_INK, font=f_mono if idx == 3 else f_txt)
        ry += 38

    # Clean orthogonal connectors
    _connector(draw, [(352, 126), (414, 126)])
    _connector(draw, [(352, 298), (382, 298), (382, 150), (414, 150)])
    _connector(draw, [(579, 200), (579, 224)])
    _connector(draw, [(744, 298), (762, 298), (762, 126), (782, 126)])
    _connector(draw, [(950, 200), (950, 224)])
    _connector(draw, [(579, 372), (579, 424)])
    _connector(draw, [(950, 372), (950, 424)])
    _connector(draw, [(1328, 424), (1328, 372)])

    img = ImageOps.expand(img, border=(12, 10, 12, 10), fill="#FFFFFF")
    out = Path("docs/ps2_architecture_diagram.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
